"""세션 교차 검증 — 세션 3개를 돌아가며 테스트로 써서 평가 구간을 늘림"""
import argparse, json, time
from pathlib import Path
import numpy as np
import gaplib as G

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()

K, H, GAPS = 16, 40, [1, 5, 10, 20, 40]
OUT = Path("results/stage1"); OUT.mkdir(parents=True, exist_ok=True)

D = np.load("data/dataset.npz", allow_pickle=True)
X = np.concatenate([D["X_train"], D["X_test"]])
Y = np.concatenate([D["Y_train"], D["Y_test"]])
SEG = np.concatenate([D["seg_train"], D["seg_test"]])
SES = np.concatenate([D["sess_train"], D["sess_test"]]).astype(str)
sessions = sorted(np.unique(SES))
print(f"세션 {len(sessions)}개, 세그먼트 {len(np.unique(SEG))}개 (세그먼트 id 세션 간 중복 없음: "
      f"{all(len(np.unique(SES[SEG == s])) == 1 for s in np.unique(SEG))})")


def base_errs(Yf, samp, kind, kp=None):
    out = {}
    for n in GAPS:
        _, W_, T_ = samp[n]
        last = Yf[W_[:, -1]][:, None]
        if kind == "hold":
            pr = np.repeat(last, n, 1)
        else:
            pr = G.kalman_forecast(Yf[W_], n, kp["alpha"], kp["gains"])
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


pool = {n: {"seg": [], "hold": [], "kal": [], "B": [], "fold": []} for n in GAPS}
for fi, s in enumerate(sessions):
    tr, te = SES != s, SES == s
    Xtr, Ytr, Str = X[tr], Y[tr], SEG[tr]
    Xte, Yte, Ste = X[te], Y[te], SEG[te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6                     # 이 회차 train에서만
    Xtr_n, Xte_n = (Xtr - mu) / sd, (Xte - mu) / sd
    trs = {n: G.gap_samples(Str, K, n) for n in GAPS}
    tes = {n: G.gap_samples(Ste, K, n) for n in GAPS}
    print(f"\n=== 회차 {fi+1}: 테스트 {s} (train {tr.sum()} 프레임 / test {te.sum()} 프레임, "
          f"test 세그먼트 {len(np.unique(Ste))}개) ===")
    kp = tune_kalman(Ytr, trs)
    print(f"  칼만: q={kp['q']:g}, r={kp['r']:g}, alpha={kp['alpha']}")
    eH, eK = base_errs(Yte, tes, "hold"), base_errs(Yte, tes, "kalman", kp)
    eBs = []
    for seed in range(args.seeds):
        t = time.time()
        res = G.train(Xtr_n, Ytr, Str, K, H, shift=1, val="segment", seed=seed)
        e = {}
        for n in GAPS:
            _, W_, T_ = tes[n]
            pr = Yte[W_[:, -1]][:, None] + G.predict(res, Xte_n[W_])[:, :n]
            e[n] = np.abs(pr - Yte[T_]).mean((1, 2))
        eBs.append(e)
        print(f"  B seed{seed}: ep{res['epochs']}, val {res['best']:.5f} ({time.time()-t:.0f}s)", flush=True)
    for n in GAPS:
        eb = np.mean([e[n] for e in eBs], 0)
        imp = (eH[n].mean() - eb.mean()) / eH[n].mean() * 100
        print(f"  {n:>2d}f  마지막값 {eH[n].mean():.4f}  칼만 {eK[n].mean():.4f}  B {eb.mean():.4f}  "
              f"개선 {imp:6.1f}%  (표본 {len(eb)})")
        P = pool[n]
        P["seg"].append(tes[n][0]); P["hold"].append(eH[n]); P["kal"].append(eK[n])
        P["B"].append(eb); P["fold"].append(np.full(len(eb), fi))

print(f"\n=== 3회차 합산 (세그먼트 단위 부트스트랩 {args.B}회) ===")
rng = np.random.RandomState(123)
summary = {}
for n in GAPS:
    seg = np.concatenate(pool[n]["seg"]); eh = np.concatenate(pool[n]["hold"])
    ek = np.concatenate(pool[n]["kal"]); eb = np.concatenate(pool[n]["B"])
    imp = (eh.mean() - eb.mean()) / eh.mean() * 100
    ci, p = G.boot_impr(eh, eb, seg, args.B, rng)
    impk = (ek.mean() - eb.mean()) / ek.mean() * 100
    cik, pk = G.boot_impr(ek, eb, seg, args.B, rng)
    print(f"{n:>3d}f  표본 {len(eb)} / 세그먼트 {len(np.unique(seg))}")
    print(f"      vs 마지막값 {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}")
    print(f"      vs 칼만     {impk:6.1f}%  CI [{cik[0]:6.1f}, {cik[1]:6.1f}]  P(개선<=0)={pk:.3f}")
    summary[n] = dict(n_samples=int(len(eb)), n_segments=int(len(np.unique(seg))),
                      hold=float(eh.mean()), kalman=float(ek.mean()), B=float(eb.mean()),
                      impr_vs_hold=float(imp), ci=list(map(float, ci)), p_le0=p,
                      impr_vs_kalman=float(impk), ci_kalman=list(map(float, cik)))
json.dump(summary, open(OUT / "cv_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'cv_summary.json'}")
