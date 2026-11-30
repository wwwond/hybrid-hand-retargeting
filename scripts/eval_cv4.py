"""녹화 4개 교차 검증 + 입력 비교: 손좌표만(lm) / 손좌표+각도(lm+q) / 각도만(q)"""
import argparse, json, time
from pathlib import Path
import numpy as np
import gaplib as G

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()

K, H, GAPS = 16, 40, [1, 5, 10, 20, 40]
MODES = ["lm", "lm+q", "q"]
NAME = {"lm": "손좌표만", "lm+q": "손좌표+각도", "q": "각도만"}
CROSS = "task_left_1790439514"
OUT = Path("results/stage1"); OUT.mkdir(parents=True, exist_ok=True)

D = np.load("data/dataset.npz", allow_pickle=True)
X = np.concatenate([D["X_train"], D["X_test"], D["X_cross"]])
Y = np.concatenate([D["Y_train"], D["Y_test"], D["Y_cross"]])
SEG = np.concatenate([D["seg_train"], D["seg_test"], D["seg_cross"]])
SES = np.concatenate([D["sess_train"], D["sess_test"],
                      np.full(len(D["X_cross"]), CROSS)]).astype(str)
sessions = sorted(np.unique(SES))
ok = all(len(np.unique(SES[SEG == s])) == 1 for s in np.unique(SEG))
print(f"녹화 {len(sessions)}개, 세그먼트 {len(np.unique(SEG))}개, 세그먼트 id 녹화 간 중복 없음: {ok}")
for s in sessions:
    print(f"  {s}: {int((SES == s).sum())} 프레임{'  (왼손→거울반전)' if s == CROSS else ''}")
assert ok


def base_errs(Yf, samp, kind, kp=None):
    out = {}
    for n in GAPS:
        _, W_, T_ = samp[n]
        last = Yf[W_[:, -1]][:, None]
        pr = np.repeat(last, n, 1) if kind == "hold" else \
            G.kalman_forecast(Yf[W_], n, kp["alpha"], kp["gains"])
        out[n] = np.abs(pr - Yf[T_]).mean((1, 2))
    return out


def tune_kalman(Yf, samp):
    best = None
    for qn in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        for r in [1e-5, 1e-4, 1e-3, 1e-2]:
            g = G.kalman_gains(qn, r, K)
            for a in [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]:
                e = base_errs(Yf, samp, "kalman", {"alpha": a, "gains": g})
                m = np.mean([e[n].mean() for n in GAPS])
                if best is None or m < best[0]:
                    best = (m, qn, r, a, g)
    return {"q": best[1], "r": best[2], "alpha": best[3], "gains": best[4]}


def make_input(Xn, Yf, W, mode, st):
    """W (N, K): 입력 프레임 인덱스. 각도 정보는 가려지기 전 관측값만 사용"""
    parts = []
    if mode in ("lm", "lm+q"):
        parts.append(Xn[W].reshape(len(W), -1))
    if mode in ("q", "lm+q"):
        rel = (Yf[W] - Yf[W[:, -1]][:, None]) / st["rsd"]      # 최근 각도 변화 (마지막 프레임 기준)
        parts.append(rel.reshape(len(W), -1))
        parts.append((Yf[W[:, -1]] - st["qmu"]) / st["qsd"])   # 현재 각도
    return np.concatenate(parts, 1).astype(np.float32)


pool = {n: {"seg": [], "fold": [], "hold": [], "kal": [], **{m: [] for m in MODES}} for n in GAPS}
for fi, s in enumerate(sessions):
    t_fold = time.time()
    tr, te = SES != s, SES == s
    Xtr, Ytr, Str = X[tr], Y[tr], SEG[tr]
    Xte, Yte, Ste = X[te], Y[te], SEG[te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6                       # 이 회차 train에서만
    Xtr_n, Xte_n = (Xtr - mu) / sd, (Xte - mu) / sd
    trs = {n: G.gap_samples(Str, K, n) for n in GAPS}
    tes = {n: G.gap_samples(Ste, K, n) for n in GAPS}
    print(f"\n=== 회차 {fi+1}/{len(sessions)}: 테스트 {s} (test 세그먼트 {len(np.unique(Ste))}개) ===")
    kp = tune_kalman(Ytr, trs)
    print(f"  칼만: q={kp['q']:g}, r={kp['r']:g}, alpha={kp['alpha']}")
    eH, eK = base_errs(Yte, tes, "hold"), base_errs(Yte, tes, "kalman", kp)

    xi, yi, si = G.windows(Str, K, H, 1)
    Dl = Ytr[yi] - Ytr[xi[:, -1]][:, None, :]
    rel = Ytr[xi] - Ytr[xi[:, -1]][:, None]
    st = dict(qmu=Ytr.mean(0), qsd=Ytr.std(0) + 1e-6, rsd=rel.reshape(-1, 6).std(0) + 1e-6)

    eM = {}
    for mode in MODES:
        Xin = make_input(Xtr_n, Ytr, xi, mode, st)
        runs = []
        for seed in range(args.seeds):
            res = G.train_inputs(Xin, Dl, si, H, "segment", seed)
            e = {}
            for n in GAPS:
                _, W_, T_ = tes[n]
                pr = Yte[W_[:, -1]][:, None] + G.predict_inputs(res, make_input(Xte_n, Yte, W_, mode, st))[:, :n]
                e[n] = np.abs(pr - Yte[T_]).mean((1, 2))
            runs.append(e)
            print(f"  {NAME[mode]:<7s} seed{seed}: ep{res['epochs']}, val {res['best']:.4f}", flush=True)
        eM[mode] = {n: np.mean([r[n] for r in runs], 0) for n in GAPS}

    print(f"  {'갭':>4s} {'마지막값':>8s} {'칼만':>8s} " + " ".join(f"{NAME[m]:>9s}" for m in MODES))
    for n in GAPS:
        print(f"  {n:>3d}f {eH[n].mean():8.4f} {eK[n].mean():8.4f} " +
              " ".join(f"{eM[m][n].mean():9.4f}" for m in MODES))
        P = pool[n]
        P["seg"].append(tes[n][0]); P["fold"].append(np.full(len(eH[n]), s))
        P["hold"].append(eH[n]); P["kal"].append(eK[n])
        for m in MODES:
            P[m].append(eM[m][n])
    print(f"  (회차 {time.time()-t_fold:.0f}s)")

rng = np.random.RandomState(123)
summary = {}
for label, keep in [("녹화 4개 전체", None), ("오른손 녹화 3개 (CROSS 제외)", CROSS)]:
    print(f"\n=== 합산: {label} (세그먼트 단위 부트스트랩 {args.B}회) ===")
    print(f"{'갭':>4s} {'세그':>4s} {'마지막값':>8s} {'칼만':>8s} " + " ".join(f"{NAME[m]:>9s}" for m in MODES))
    summary[label] = {}
    for n in GAPS:
        P = {k: np.concatenate(v) for k, v in pool[n].items()}
        msk = np.ones(len(P["hold"]), bool) if keep is None else P["fold"] != keep
        P = {k: v[msk] for k, v in P.items()}
        print(f"{n:>3d}f {len(np.unique(P['seg'])):>4d} {P['hold'].mean():8.4f} {P['kal'].mean():8.4f} " +
              " ".join(f"{P[m].mean():9.4f}" for m in MODES))
        row = {"n_seg": int(len(np.unique(P["seg"]))), "hold": float(P["hold"].mean()),
               "kalman": float(P["kal"].mean())}
        for m in MODES:
            imp = (P["hold"].mean() - P[m].mean()) / P["hold"].mean() * 100
            ci, p = G.boot_impr(P["hold"], P[m], P["seg"], args.B, rng)
            row[m] = {"mae": float(P[m].mean()), "impr_vs_hold": float(imp), "ci": list(map(float, ci)), "p_le0": p}
            print(f"       {NAME[m]:<7s} vs 마지막값 {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}")
        imp = (P["lm"].mean() - P["lm+q"].mean()) / P["lm"].mean() * 100
        ci, p = G.boot_impr(P["lm"], P["lm+q"], P["seg"], args.B, rng)
        row["q_added_vs_lm"] = {"impr": float(imp), "ci": list(map(float, ci)), "p_le0": p}
        print(f"       ▶ 각도 추가 효과 (손좌표+각도 vs 손좌표만) {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}")
        summary[label][n] = row
json.dump(summary, open(OUT / "cv4_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'cv4_summary.json'}")
