"""② 모델 종류 비교 — 각도만 입력, K=32, 녹화 4개 교차 검증 (eval_k.py 와 같은 표본)"""
import argparse, json, time
from pathlib import Path
import numpy as np
import gaplib as G

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()

K = KMAX = 32
H, GAPS = 40, [1, 5, 10, 20, 40]
MODELS = ["mlp", "gru", "cnn"]
CROSS = "task_left_1790439514"
OUT = Path("results/stage2"); OUT.mkdir(parents=True, exist_ok=True)

D = np.load("data/dataset.npz", allow_pickle=True)
Y = np.concatenate([D["Y_train"], D["Y_test"], D["Y_cross"]])
SEG = np.concatenate([D["seg_train"], D["seg_test"], D["seg_cross"]])
SES = np.concatenate([D["sess_train"], D["sess_test"],
                      np.full(len(D["Y_cross"]), CROSS)]).astype(str)
sessions = sorted(np.unique(SES))


def make_q(Yf, W, st):
    rel = (Yf[W] - Yf[W[:, -1]][:, None]) / st["rsd"]
    cur = (Yf[W[:, -1]] - st["qmu"]) / st["qsd"]
    return np.concatenate([rel.reshape(len(W), -1), cur], 1).astype(np.float32)


def fit(kind, Xin, Dl, si, seed):
    if kind == "mlp":
        return G.train_inputs(Xin, Dl, si, H, "segment", seed)      # ① 의 K=32 와 동일
    return G.train_with(lambda: G.SeqNet(K, H, kind), Xin, Dl, si, H, "segment", seed)


pool = {n: {"seg": [], "hold": [], **{m: [] for m in MODELS}} for n in GAPS}
for fi, s in enumerate(sessions):
    t0 = time.time()
    tr, te = SES != s, SES == s
    Ytr, Str, Yte, Ste = Y[tr], SEG[tr], Y[te], SEG[te]
    tes = {n: G.gap_samples(Ste, KMAX, n) for n in GAPS}
    xi, yi, si = G.windows(Str, KMAX, H, 1)
    Dl = Ytr[yi] - Ytr[xi[:, -1]][:, None, :]
    rel = Ytr[xi] - Ytr[xi[:, -1]][:, None]
    st = dict(qmu=Ytr.mean(0), qsd=Ytr.std(0) + 1e-6, rsd=rel.reshape(-1, 6).std(0) + 1e-6)
    Xin = make_q(Ytr, xi, st)
    print(f"\n=== 회차 {fi+1}/{len(sessions)}: 테스트 {s} ===")
    eH = {n: np.abs(Yte[tes[n][1][:, -1]][:, None] - Yte[tes[n][2]]).mean((1, 2)) for n in GAPS}
    eM = {}
    for kind in MODELS:
        runs = []
        for seed in range(args.seeds):
            t1 = time.time()
            res = fit(kind, Xin, Dl, si, seed)
            e = {}
            for n in GAPS:
                _, W_, T_ = tes[n]
                pr = Yte[W_[:, -1]][:, None] + G.predict_inputs(res, make_q(Yte, W_, st))[:, :n]
                e[n] = np.abs(pr - Yte[T_]).mean((1, 2))
            runs.append(e)
            npar = res.get("n_params", sum(p.numel() for p in res["model"].parameters()))
            print(f"  {kind} seed{seed}: ep{res['epochs']}, 파라미터 {npar:,}개 ({time.time()-t1:.0f}s)", flush=True)
        eM[kind] = {n: np.mean([r[n] for r in runs], 0) for n in GAPS}
    print(f"  {'갭':>4s} {'마지막값':>8s} " + " ".join(f"{m:>8s}" for m in MODELS))
    for n in GAPS:
        print(f"  {n:>3d}f {eH[n].mean():8.4f} " + " ".join(f"{eM[m][n].mean():8.4f}" for m in MODELS))
        pool[n]["seg"].append(tes[n][0]); pool[n]["hold"].append(eH[n])
        for m in MODELS:
            pool[n][m].append(eM[m][n])
    print(f"  (회차 {time.time()-t0:.0f}s)")

rng = np.random.RandomState(123)
summary = {}
print(f"\n=== 합산: 녹화 4개 (세그먼트 단위 부트스트랩 {args.B}회) ===")
print(f"{'갭':>4s} {'세그':>4s} {'마지막값':>8s} " + " ".join(f"{m:>8s}" for m in MODELS))
for n in GAPS:
    P = {k: np.concatenate(v) for k, v in pool[n].items()}
    print(f"{n:>3d}f {len(np.unique(P['seg'])):>4d} {P['hold'].mean():8.4f} " +
          " ".join(f"{P[m].mean():8.4f}" for m in MODELS))
    row = {"hold": float(P["hold"].mean())}
    for m in MODELS:
        imp = (P["hold"].mean() - P[m].mean()) / P["hold"].mean() * 100
        ci, p = G.boot_impr(P["hold"], P[m], P["seg"], args.B, rng)
        line = f"       {m} vs 마지막값 {imp:6.1f}%  CI [{ci[0]:6.1f}, {ci[1]:6.1f}]  P(개선<=0)={p:.3f}"
        r = {"mae": float(P[m].mean()), "impr_vs_hold": float(imp), "ci": list(map(float, ci)), "p_le0": p}
        if m != "mlp":
            im = (P["mlp"].mean() - P[m].mean()) / P["mlp"].mean() * 100
            cm, pm = G.boot_impr(P["mlp"], P[m], P["seg"], args.B, rng)
            line += f"   | vs mlp {im:5.1f}% CI [{cm[0]:5.1f}, {cm[1]:5.1f}]"
            r.update(impr_vs_mlp=float(im), ci_vs_mlp=list(map(float, cm)), p_vs_mlp=pm)
        print(line)
        row[m] = r
    summary[n] = row
json.dump(summary, open(OUT / "model_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'model_summary.json'}")
