"""① 입력 프레임 수(K) 비교 — 각도만 입력, 녹화 4개 교차 검증, 모든 K가 같은 표본 사용"""
import argparse, json, time
from pathlib import Path
import numpy as np
import gaplib as G

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()

KS = [4, 8, 16, 32]; KMAX = max(KS)
H, GAPS = 40, [1, 5, 10, 20, 40]
CROSS = "task_left_1790439514"
OUT = Path("results/stage2"); OUT.mkdir(parents=True, exist_ok=True)

D = np.load("data/dataset.npz", allow_pickle=True)
Y = np.concatenate([D["Y_train"], D["Y_test"], D["Y_cross"]])
SEG = np.concatenate([D["seg_train"], D["seg_test"], D["seg_cross"]])
SES = np.concatenate([D["sess_train"], D["sess_test"],
                      np.full(len(D["Y_cross"]), CROSS)]).astype(str)
sessions = sorted(np.unique(SES))
print(f"녹화 {len(sessions)}개, K 후보 {KS}, 표본은 K={KMAX} 기준으로 고정")


def make_q(Yf, W, st):
    rel = (Yf[W] - Yf[W[:, -1]][:, None]) / st["rsd"]          # 최근 각도 변화
    cur = (Yf[W[:, -1]] - st["qmu"]) / st["qsd"]               # 현재 각도
    return np.concatenate([rel.reshape(len(W), -1), cur], 1).astype(np.float32)


pool = {n: {"seg": [], "fold": [], "hold": [], **{k: [] for k in KS}} for n in GAPS}
for fi, s in enumerate(sessions):
    t0 = time.time()
    tr, te = SES != s, SES == s
    Ytr, Str, Yte, Ste = Y[tr], SEG[tr], Y[te], SEG[te]
    tes = {n: G.gap_samples(Ste, KMAX, n) for n in GAPS}
    xi, yi, si = G.windows(Str, KMAX, H, 1)
    Dl = Ytr[yi] - Ytr[xi[:, -1]][:, None, :]
    print(f"\n=== 회차 {fi+1}/{len(sessions)}: 테스트 {s} "
          f"(학습창 {len(xi)}, 10f 표본 {len(tes[10][0])}) ===")
    eH = {}
    for n in GAPS:
        _, W_, T_ = tes[n]
        eH[n] = np.abs(Yte[W_[:, -1]][:, None] - Yte[T_]).mean((1, 2))
    eK = {}
    for K in KS:
        W = xi[:, -K:]
        rel = Ytr[W] - Ytr[W[:, -1]][:, None]
        st = dict(qmu=Ytr.mean(0), qsd=Ytr.std(0) + 1e-6, rsd=rel.reshape(-1, 6).std(0) + 1e-6)
        Xin = make_q(Ytr, W, st)
        runs = []
        for seed in range(args.seeds):
            res = G.train_inputs(Xin, Dl, si, H, "segment", seed)
            e = {}
            for n in GAPS:
                _, W_, T_ = tes[n]
                Wk = W_[:, -K:]
                pr = Yte[Wk[:, -1]][:, None] + G.predict_inputs(res, make_q(Yte, Wk, st))[:, :n]
                e[n] = np.abs(pr - Yte[T_]).mean((1, 2))
            runs.append(e)
        eK[K] = {n: np.mean([r[n] for r in runs], 0) for n in GAPS}
        print(f"  K={K:>2d} 완료 (에폭 {res['epochs']})", flush=True)
    print(f"  {'갭':>4s} {'마지막값':>8s} " + " ".join(f"{'K='+str(k):>8s}" for k in KS))
    for n in GAPS:
        print(f"  {n:>3d}f {eH[n].mean():8.4f} " + " ".join(f"{eK[k][n].mean():8.4f}" for k in KS))
        P = pool[n]
        P["seg"].append(tes[n][0]); P["fold"].append(np.full(len(eH[n]), s)); P["hold"].append(eH[n])
        for k in KS:
            P[k].append(eK[k][n])
    print(f"  (회차 {time.time()-t0:.0f}s)")

rng = np.random.RandomState(123)
summary = {}
print(f"\n=== 합산: 녹화 4개 (세그먼트 단위 부트스트랩 {args.B}회) ===")
print(f"{'갭':>4s} {'세그':>4s} {'마지막값':>8s} " + " ".join(f"{'K='+str(k):>8s}" for k in KS))
for n in GAPS:
    P = {k: np.concatenate(v) for k, v in pool[n].items()}
    print(f"{n:>3d}f {len(np.unique(P['seg'])):>4d} {P['hold'].mean():8.4f} " +
          " ".join(f"{P[k].mean():8.4f}" for k in KS))
    row = {"n_seg": int(len(np.unique(P["seg"]))), "hold": float(P["hold"].mean())}
    for k in KS:
        imp = (P["hold"].mean() - P[k].mean()) / P["hold"].mean() * 100
        ci, p = G.boot_impr(P["hold"], P[k], P["seg"], args.B, rng)
        line = f"       K={k:>2d} vs 마지막값 {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}"
        r = {"mae": float(P[k].mean()), "impr_vs_hold": float(imp), "ci": list(map(float, ci)), "p_le0": p}
        if k != 16:
            imp16 = (P[16].mean() - P[k].mean()) / P[16].mean() * 100
            ci16, p16 = G.boot_impr(P[16], P[k], P["seg"], args.B, rng)
            line += f"   | vs K=16 {imp16:5.1f}% CI [{ci16[0]:5.1f}, {ci16[1]:5.1f}]"
            r.update(impr_vs_k16=float(imp16), ci_vs_k16=list(map(float, ci16)), p_vs_k16=p16)
        print(line)
        row[f"K{k}"] = r
    summary[n] = row
json.dump(summary, open(OUT / "k_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'k_summary.json'}")
