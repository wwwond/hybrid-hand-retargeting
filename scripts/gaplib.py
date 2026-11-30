"""갭 복원 실험 공용 함수 — gap_delta.py / train_final.py 와 같은 모델·학습 설정."""
import numpy as np, torch, torch.nn as nn


def windows(seg, k, H, shift=0):
    """shift=0: 목표가 마지막 입력 프레임 i 부터 i+H-1 (기존 코드와 동일, Δ0=0)
       shift=1: 목표가 i+1 부터 i+H (가려진 첫 프레임부터)"""
    xi, yi, si = [], [], []
    for s in np.unique(seg):
        m = np.where(seg == s)[0]
        if len(m) < k + H + shift:
            continue
        for i in range(k - 1, len(m) - H - shift + 1):
            xi.append(m[i - k + 1:i + 1])
            yi.append(m[i + shift:i + shift + H])
            si.append(s)
    return np.array(xi), np.array(yi), np.array(si)


def make_model(K, H):
    return nn.Sequential(nn.Linear(63 * K, 512), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(512, 6 * H))


def split_val(si, mode, rng):
    """random: 기존 방식(창 단위 무작위) / segment: 세그먼트 통째로 검증에 뺌"""
    n = len(si)
    if mode == "random":
        perm = rng.permutation(n); nv = n // 10
        return perm[:nv], perm[nv:]
    segs = np.unique(si); rng.shuffle(segs)
    vs, cnt = [], 0
    for s in segs:
        vs.append(s); cnt += int((si == s).sum())
        if cnt >= n // 10:
            break
    vm = np.isin(si, vs)
    return np.where(vm)[0], np.where(~vm)[0]


def train(Xn, Y, seg, K=16, H=40, shift=0, val="random", seed=0,
          max_ep=400, patience=35):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    xi, yi, si = windows(seg, K, H, shift)
    Dl = Y[yi] - Y[xi[:, -1]][:, None, :]          # 마지막 관측값 기준 변화량
    dsd = Dl.reshape(-1, 6).std(0) + 1e-6
    vi, tri = split_val(si, val, rng)
    Xw = torch.tensor(Xn[xi].reshape(len(xi), -1))
    Yw = torch.tensor((Dl / dsd).reshape(len(yi), -1).astype(np.float32))
    model = make_model(K, H)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, bst, pat = 1e9, None, 0
    for ep in range(max_ep):
        model.train()
        p = rng.permutation(tri)
        for i in range(0, len(p), 256):
            b = p[i:i + 256]; opt.zero_grad()
            nn.functional.huber_loss(model(Xw[b]), Yw[b], delta=0.5).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.huber_loss(model(Xw[vi]), Yw[vi], delta=0.5).item()
        if v < best - 1e-6:
            best, bst, pat = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= patience:
                break
    model.load_state_dict(bst); model.eval()
    return dict(model=model, dsd=dsd, K=K, H=H, shift=shift, val=val, seed=seed,
                epochs=ep + 1, best=best, n_train=len(tri), n_val=len(vi))


def predict(res, Xwin):
    """반환 dl[:, j] = 가려진 j+1번째 프레임에 더할 변화량"""
    x = torch.tensor(Xwin.reshape(len(Xwin), -1).astype(np.float32))
    with torch.no_grad():
        dl = res["model"](x).numpy().reshape(len(Xwin), res["H"], 6) * res["dsd"]
    if res["shift"] == 0:
        dl = dl - dl[:, :1]          # 기존 방식: Δ0=0 강제 → 첫 가림 프레임 = 마지막 값
    return dl


def gap_samples(seg, K, n, step=37):
    """gap_delta.py 와 같은 합성 마스킹 표본: (세그먼트, 입력창 인덱스, 정답 인덱스)"""
    S, W, T = [], [], []
    for s in np.unique(seg):
        m = np.where(seg == s)[0]
        if len(m) < K + n + 5:
            continue
        for start in range(K, len(m) - n, step):
            t0 = start - 1
            S.append(s); W.append(m[t0 - K + 1:t0 + 1]); T.append(m[start:start + n])
    return np.array(S), np.array(W), np.array(T)


def kalman_gains(qn, r, W):
    """등속 모델 칼만 이득. 데이터와 무관하므로 한 번만 계산"""
    F = np.array([[1., 1.], [0., 1.]])
    Q = qn * np.array([[.25, .5], [.5, 1.]])
    P = np.diag([r, 1e-2])
    gains = []
    for _ in range(1, W):
        P = F @ P @ F.T + Q
        Kg = P[:, 0] / (P[0, 0] + r)
        P = P - np.outer(Kg, P[0, :])
        gains.append(Kg)
    return gains


def kalman_forecast(hist, n, alpha, gains):
    """hist (N, W, 6) 관측 이력으로 위치·속도 추정 후 n 프레임 예측.
       속도는 매 프레임 alpha 배로 감쇠 (alpha=1 등속, alpha=0 정지)"""
    q = hist[:, 0].astype(np.float64).copy(); v = np.zeros_like(q)
    for t, Kg in enumerate(gains, start=1):
        qp = q + v
        innov = hist[:, t] - qp
        q = qp + Kg[0] * innov
        v = v + Kg[1] * innov
    steps = np.arange(1, n + 1)
    c = steps.astype(float) if alpha == 1.0 else alpha * (1 - alpha ** steps) / (1 - alpha)
    return q[:, None, :] + c[None, :, None] * v[:, None, :]


def boot_impr(e_base, e_new, groups, B, rng):
    """그룹(세그먼트) 단위 블록 부트스트랩: 개선율 % 의 95% 구간, 개선<=0 비율"""
    _, inv = np.unique(groups, return_inverse=True)
    sb = np.bincount(inv, e_base); sn = np.bincount(inv, e_new); c = np.bincount(inv)
    idx = rng.randint(0, len(c), size=(B, len(c)))
    mb = sb[idx].sum(1) / c[idx].sum(1); mn = sn[idx].sum(1) / c[idx].sum(1)
    imp = (mb - mn) / mb * 100
    return np.percentile(imp, [2.5, 97.5]), float((imp <= 0).mean())


# ---------------------------------------------------------------- 입력을 바꿔 끼우는 버전
def train_inputs(Xin, Dl, si, H, val="segment", seed=0, max_ep=400, patience=35, hidden=512):
    """Xin (N, D): 미리 만든 입력 / Dl (N, H, 6): 마지막 관측값 기준 변화량 목표"""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dsd = Dl.reshape(-1, 6).std(0) + 1e-6
    vi, tri = split_val(si, val, rng)
    Xw = torch.tensor(Xin.astype(np.float32))
    Yw = torch.tensor((Dl / dsd).reshape(len(Dl), -1).astype(np.float32))
    model = nn.Sequential(nn.Linear(Xin.shape[1], hidden), nn.ReLU(), nn.Dropout(0.1),
                          nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
                          nn.Linear(hidden, 6 * H))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, bst, pat = 1e9, None, 0
    for ep in range(max_ep):
        model.train()
        p = rng.permutation(tri)
        for i in range(0, len(p), 256):
            b = p[i:i + 256]; opt.zero_grad()
            nn.functional.huber_loss(model(Xw[b]), Yw[b], delta=0.5).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.huber_loss(model(Xw[vi]), Yw[vi], delta=0.5).item()
        if v < best - 1e-6:
            best, bst, pat = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= patience:
                break
    model.load_state_dict(bst); model.eval()
    return dict(model=model, dsd=dsd, H=H, epochs=ep + 1, best=best)


def predict_inputs(res, Xin):
    with torch.no_grad():
        out = res["model"](torch.tensor(Xin.astype(np.float32))).numpy()
    return out.reshape(len(Xin), res["H"], 6) * res["dsd"]


# ---------------------------------------------------------------- 모델 종류를 바꿔 끼우는 버전
class SeqNet(nn.Module):
    """입력 = [최근 K프레임 각도 변화 (K*6), 현재 각도 (6)] 를 펼친 벡터"""
    def __init__(self, K, H, kind, hid=128):
        super().__init__()
        self.K, self.kind = K, kind
        if kind == "gru":
            self.enc = nn.GRU(6, hid, batch_first=True); feat = hid
        else:  # cnn
            self.enc = nn.Sequential(nn.Conv1d(6, 64, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(64, 64, 5, padding=2), nn.ReLU()); feat = 128
        self.head = nn.Sequential(nn.Linear(feat + 6, 256), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(256, 6 * H))

    def forward(self, x):
        seq = x[:, :self.K * 6].reshape(-1, self.K, 6); cur = x[:, self.K * 6:]
        if self.kind == "gru":
            _, h = self.enc(seq); f = h[-1]
        else:
            z = self.enc(seq.transpose(1, 2)); f = torch.cat([z.mean(-1), z[..., -1]], 1)
        return self.head(torch.cat([f, cur], 1))


def train_with(model_fn, Xin, Dl, si, H, val="segment", seed=0, max_ep=400, patience=35):
    """model_fn(): nn.Module 을 새로 만드는 함수. 학습 규칙은 train_inputs 와 동일"""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dsd = Dl.reshape(-1, 6).std(0) + 1e-6
    vi, tri = split_val(si, val, rng)
    Xw = torch.tensor(Xin.astype(np.float32))
    Yw = torch.tensor((Dl / dsd).reshape(len(Dl), -1).astype(np.float32))
    model = model_fn()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, bst, pat = 1e9, None, 0
    for ep in range(max_ep):
        model.train()
        p = rng.permutation(tri)
        for i in range(0, len(p), 256):
            b = p[i:i + 256]; opt.zero_grad()
            nn.functional.huber_loss(model(Xw[b]), Yw[b], delta=0.5).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.huber_loss(model(Xw[vi]), Yw[vi], delta=0.5).item()
        if v < best - 1e-6:
            best, bst, pat = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= patience:
                break
    model.load_state_dict(bst); model.eval()
    return dict(model=model, dsd=dsd, H=H, epochs=ep + 1, best=best,
                n_params=sum(p.numel() for p in model.parameters()))
