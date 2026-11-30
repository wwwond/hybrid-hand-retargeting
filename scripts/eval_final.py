"""③ 최종 평가 — 새 녹화(holdout) 3개, 사전에 정한 비교만 수행
   최종 모델: 각도만 / K=32 / MLP, 기존 녹화 4개 전부로 학습, 시드 0~2
   주 비교: vs 마지막 자세 유지 / 보조 비교: vs 원래 모델(손좌표, K=16, 시점 수정)
   보고: 합산 + 손별(왼손 holdout_2,3 / 오른손 holdout_1)"""
import json, time
from pathlib import Path
import numpy as np, torch
import gaplib as G

SEEDS, B = [0, 1, 2], 2000
KQ, KL, H, GAPS = 32, 16, 40, [1, 5, 10, 20, 40]
HOLD = {"holdout_1": "오른손", "holdout_2": "왼손", "holdout_3": "왼손"}
CROSS = "task_left_1790439514"
OUT = Path("results/final"); OUT.mkdir(parents=True, exist_ok=True)

# ---------- build_dataset.py 와 동일한 특징 생성 (파일을 import 하면 dataset.npz 를 덮어써서 복사)
OP2MANO_R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


def hand_frame(kp):
    pts = kp[[0, 5, 9], :]
    xv = pts[0] - pts[2]
    pts = pts - pts.mean(0, keepdims=True)
    _, _, v = np.linalg.svd(pts)
    n = v[2, :]
    x = xv - np.dot(xv, n) * n
    x /= np.linalg.norm(x)
    z = np.cross(x, n)
    if np.dot(z, pts[1] - pts[2]) < 0:
        n, z = -n, -z
    return np.stack([x, n, z], axis=1)


def load_session(sid):
    d = Path("data/raw") / sid
    recs = [json.loads(l) for l in open(d / "landmarks.jsonl")]
    lab = np.load(d / "labels_nofilter.npz", allow_pickle=True)
    q = lab["qpos_indep"].astype(np.float32)
    assert len(recs) == len(q), f"{sid}: {len(recs)} vs {len(q)}"
    feats, keep = [], []
    for i, r in enumerate(recs):
        if r["phase"] != "hold":
            continue
        wl = np.array(r["world_landmarks"], dtype=np.float32)
        if r.get("handedness") == "Left":
            wl = wl.copy(); wl[:, 0] *= -1.0
        feats.append((wl @ hand_frame(wl) @ OP2MANO_R).ravel())
        keep.append(i)
    keep = np.array(keep)
    fid = lab["frame_id"][keep]; task = lab["task"].astype(str)[keep]; rep = lab["rep"][keep]
    brk = (np.diff(fid) != 1) | (task[1:] != task[:-1]) | (np.diff(rep) != 0)
    seg = np.concatenate([[0], np.cumsum(brk)])
    return np.array(feats, dtype=np.float32), q[keep], seg


# ---------- 학습 데이터: 기존 녹화 4개 전부
D = np.load("data/dataset.npz", allow_pickle=True)
X = np.concatenate([D["X_train"], D["X_test"], D["X_cross"]])
Y = np.concatenate([D["Y_train"], D["Y_test"], D["Y_cross"]])
SEG = np.concatenate([D["seg_train"], D["seg_test"], D["seg_cross"]])
print(f"학습: 기존 녹화 4개, {len(Y)} 프레임, 세그먼트 {len(np.unique(SEG))}개")

# ---------- 시험 데이터: holdout 3개 (세그먼트 id 는 녹화마다 겹치지 않게 이동)
Xh, Yh, Sh, Hh, off = [], [], [], [], 0
for sid, hand in HOLD.items():
    f, q, s = load_session(sid)
    Xh.append(f); Yh.append(q); Sh.append(s + off); Hh.append(np.full(len(q), sid))
    print(f"시험: {sid} ({hand}) {len(q)} 프레임, 세그먼트 {len(np.unique(s))}개")
    off = Sh[-1].max() + 1
Xh, Yh, Sh, Hh = map(np.concatenate, (Xh, Yh, Sh, Hh))

tes = {n: G.gap_samples(Sh, KQ, n) for n in GAPS}                 # 두 모델 공통 표본
sess_of = {n: Hh[tes[n][1][:, -1]] for n in GAPS}
eH = {n: np.abs(Yh[tes[n][1][:, -1]][:, None] - Yh[tes[n][2]]).mean((1, 2)) for n in GAPS}

# ---------- 최종 모델: 각도만, K=32, MLP
xi, yi, si = G.windows(SEG, KQ, H, 1)
Dl = Y[yi] - Y[xi[:, -1]][:, None, :]
rel = Y[xi] - Y[xi[:, -1]][:, None]
st = dict(qmu=Y.mean(0), qsd=Y.std(0) + 1e-6, rsd=rel.reshape(-1, 6).std(0) + 1e-6)


def make_q(Yf, W):
    r = (Yf[W] - Yf[W[:, -1]][:, None]) / st["rsd"]
    c = (Yf[W[:, -1]] - st["qmu"]) / st["qsd"]
    return np.concatenate([r.reshape(len(W), -1), c], 1).astype(np.float32)


Xin = make_q(Y, xi)
runs_f = []
for seed in SEEDS:
    t = time.time()
    res = G.train_inputs(Xin, Dl, si, H, "segment", seed)
    torch.save({"state_dict": res["model"].state_dict(), "K": KQ, "H": H, "input": "q_only",
                "qmu": st["qmu"], "qsd": st["qsd"], "rsd": st["rsd"], "dsd": res["dsd"],
                "arch": [KQ * 6 + 6, 512, 512, 6 * H], "seed": seed}, f"models/final_q32_seed{seed}.pt")
    e = {}
    for n in GAPS:
        _, W_, T_ = tes[n]
        pr = Yh[W_[:, -1]][:, None] + G.predict_inputs(res, make_q(Yh, W_))[:, :n]
        e[n] = np.abs(pr - Yh[T_]).mean((1, 2))
    runs_f.append(e)
    print(f"  최종 모델 seed{seed}: ep{res['epochs']} ({time.time()-t:.0f}s)", flush=True)
eF = {n: np.mean([r[n] for r in runs_f], 0) for n in GAPS}

# ---------- 원래 모델: 손좌표, K=16, 시점 수정
mu, sd = X.mean(0), X.std(0) + 1e-6
Xn, Xh_n = (X - mu) / sd, (Xh - mu) / sd
runs_o = []
for seed in SEEDS:
    t = time.time()
    res = G.train(Xn, Y, SEG, KL, H, shift=1, val="segment", seed=seed)
    e = {}
    for n in GAPS:
        _, W_, T_ = tes[n]
        Wl = W_[:, -KL:]
        pr = Yh[Wl[:, -1]][:, None] + G.predict(res, Xh_n[Wl])[:, :n]
        e[n] = np.abs(pr - Yh[T_]).mean((1, 2))
    runs_o.append(e)
    print(f"  원래 모델 seed{seed}: ep{res['epochs']} ({time.time()-t:.0f}s)", flush=True)
eO = {n: np.mean([r[n] for r in runs_o], 0) for n in GAPS}

# ---------- 결과
rng = np.random.RandomState(123)
summary = {}
groups = [("합산 (3개)", None), ("왼손 (holdout_2,3)", ["holdout_2", "holdout_3"]),
          ("오른손 (holdout_1)", ["holdout_1"])]
for gname, members in groups:
    print(f"\n=== {gname} — 세그먼트 단위 부트스트랩 {B}회 ===")
    print(f"{'갭':>4s} {'세그':>4s} {'표본':>5s} {'마지막값':>8s} {'원래모델':>8s} {'최종모델':>8s}")
    summary[gname] = {}
    for n in GAPS:
        m = np.ones(len(eH[n]), bool) if members is None else np.isin(sess_of[n], members)
        seg = tes[n][0][m]; h, o, f = eH[n][m], eO[n][m], eF[n][m]
        imp = (h.mean() - f.mean()) / h.mean() * 100
        ci, p = G.boot_impr(h, f, seg, B, rng)
        impo = (o.mean() - f.mean()) / o.mean() * 100
        cio, po = G.boot_impr(o, f, seg, B, rng)
        print(f"{n:>3d}f {len(np.unique(seg)):>4d} {m.sum():>5d} {h.mean():8.4f} {o.mean():8.4f} {f.mean():8.4f}")
        print(f"       최종 vs 마지막값 {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}")
        print(f"       최종 vs 원래모델 {impo:6.1f}%  CI [{cio[0]:6.1f}, {cio[1]:6.1f}]  P(개선<=0)={po:.3f}")
        summary[gname][n] = dict(n_seg=int(len(np.unique(seg))), n=int(m.sum()),
                                 hold=float(h.mean()), original=float(o.mean()), final=float(f.mean()),
                                 impr_vs_hold=float(imp), ci_vs_hold=list(map(float, ci)), p_vs_hold=p,
                                 impr_vs_original=float(impo), ci_vs_original=list(map(float, cio)), p_vs_original=po)
json.dump(summary, open(OUT / "final_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'final_summary.json'}, models/final_q32_seed*.pt")
