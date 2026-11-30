"""1단계: 갭 복원 평가 바로잡기 — 누수 점검, 칼만 기준 모델, 시점 수정, 블록 부트스트랩 신뢰구간"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import gaplib as G

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--B", type=int, default=2000)
args = ap.parse_args()

K, H, GAPS = 16, 40, [1, 5, 10, 20, 40]
REF = {1: (0.0244, 0.0244), 5: (0.0737, 0.0627), 10: (0.1417, 0.1178),
       20: (0.1916, 0.1737), 40: (0.2522, 0.2325)}      # 인수인계 문서 7.4절
OUT = Path("results/stage1"); OUT.mkdir(parents=True, exist_ok=True)

D = np.load("data/dataset.npz", allow_pickle=True)
Xtr, Ytr, Str = D["X_train"], D["Y_train"], D["seg_train"]
Xte, Yte, Ste = D["X_test"], D["Y_test"], D["seg_test"]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6                 # train에서만
Xtr_n, Xte_n = (Xtr - mu) / sd, (Xte - mu) / sd

# ---------------------------------------------------------------- [1] 누수 점검
print("=== [1] 누수 점검 ===")
s_tr, s_te = set(np.unique(D["sess_train"])), set(np.unique(D["sess_test"]))
print(f"  train 세션: {sorted(s_tr)}")
print(f"  test  세션: {sorted(s_te)}")
print(f"  세션 겹침: {sorted(s_tr & s_te) if s_tr & s_te else '없음'}")
print(f"  세그먼트 id 겹침: {len(set(np.unique(Str)) & set(np.unique(Ste)))}개")
print("  정규화 평균·표준편차, 차분 표준편차: train에서만 계산")
xi, yi, si = G.windows(Str, K, H, 0)
perm = np.random.RandomState(0).permutation(len(xi)); nv = len(xi) // 10
isval = np.zeros(len(xi), bool); isval[perm[:nv]] = True
same = si[1:] == si[:-1]
nb = np.zeros(len(xi), bool)
nb[1:] |= (~isval[:-1]) & same
nb[:-1] |= (~isval[1:]) & same
print(f"  기존 무작위 검증 분할: 검증 창의 {nb[isval].mean()*100:.1f}%가 "
      f"바로 옆 창(입력 15/16 공유)이 학습에 있음")

te = {n: G.gap_samples(Ste, K, n) for n in GAPS}
tr = {n: G.gap_samples(Str, K, n) for n in GAPS}
for n in GAPS:
    print(f"  갭 {n:>2d}f: test 표본 {len(te[n][0]):>3d}개 / 세그먼트 {len(np.unique(te[n][0]))}개")


# ---------------------------------------------------------------- [2] 기준 모델
def base_errs(Y, samp, kind, kp=None):
    out = {}
    for n in GAPS:
        _, W_, T_ = samp[n]
        last = Y[W_[:, -1]][:, None]
        steps = np.arange(1, n + 1)[None, :, None]
        if kind == "hold":
            pr = np.repeat(last, n, 1)
        elif kind == "linear":
            pr = last + (Y[W_[:, -1]] - Y[W_[:, -2]])[:, None] * steps
        else:
            pr = G.kalman_forecast(Y[W_], n, kp["alpha"], kp["gains"])
        out[n] = np.abs(pr - Y[T_]).mean((1, 2))
    return out


print("\n=== [2] 칼만 필터 설정값 탐색 (train 표본만 사용) ===")
best = None
for qn in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
    for r in [1e-5, 1e-4, 1e-3, 1e-2]:
        g = G.kalman_gains(qn, r, K)
        for a in [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]:
            e = base_errs(Ytr, tr, "kalman", {"alpha": a, "gains": g})
            m = np.mean([e[n].mean() for n in GAPS])
            if best is None or m < best[0]:
                best = (m, qn, r, a)
_, qn, r, a = best
KP = {"alpha": a, "gains": G.kalman_gains(qn, r, K)}
print(f"  선택: 과정잡음 q={qn:g}, 관측잡음 r={r:g}, 속도감쇠 alpha={a}  (train MAE 평균 {best[0]:.4f})")

eH = base_errs(Yte, te, "hold"); eL = base_errs(Yte, te, "linear"); eK = base_errs(Yte, te, "kalman", KP)


# ---------------------------------------------------------------- [3] 모델 학습
def model_errs(res):
    out = {}
    for n in GAPS:
        _, W_, T_ = te[n]
        dl = G.predict(res, Xte_n[W_])
        pr = Yte[W_[:, -1]][:, None] + dl[:, :n]
        out[n] = np.abs(pr - Yte[T_]).mean((1, 2))
    return out


def fit(tag, shift, val, seed):
    t = time.time()
    res = G.train(Xtr_n, Ytr, Str, K, H, shift, val, seed)
    print(f"  {tag} seed{seed}: ep{res['epochs']}, val {res['best']:.5f}, "
          f"학습창 {res['n_train']} / 검증창 {res['n_val']} ({time.time()-t:.0f}s)", flush=True)
    return res


print("\n=== [3] 학습 ===")
A = fit("A  (기존 재현)   ", 0, "random", 0); eA = model_errs(A)
print("  ↳ A 재현 확인 (기존 문서 값과 비교)")
for n in GAPS:
    print(f"     {n:>2d}f  마지막값 {eH[n].mean():.4f} (문서 {REF[n][0]:.4f})   "
          f"모델 {eA[n].mean():.4f} (문서 {REF[n][1]:.4f})")
A2 = fit("A' (시점 수정)   ", 1, "random", 0); eA2 = model_errs(A2)
RB = [fit("B  (시점+검증 수정)", 1, "segment", s) for s in range(args.seeds)]
eB = [model_errs(rb) for rb in RB]
for rb in RB:
    torch.save({"state_dict": rb["model"].state_dict(), "K": K, "H": H, "shift": 1,
                "xmu": mu, "xsd": sd, "dsd": rb["dsd"], "seed": rb["seed"],
                "arch": [63 * K, 512, 512, 6 * H]}, f"models/stage1_B_seed{rb['seed']}.pt")

# ---------------------------------------------------------------- [4] 결과
print("\n=== [4] 갭 복원 MAE (rad, 낮을수록 좋음) ===")
print(f"{'갭':>4s} {'마지막값':>8s} {'선형':>8s} {'칼만':>8s} {'A기존':>8s} {'A시점':>8s} {'B평균':>8s}")
for n in GAPS:
    b = np.mean([e[n].mean() for e in eB])
    print(f"{n:>3d}f {eH[n].mean():8.4f} {eL[n].mean():8.4f} {eK[n].mean():8.4f} "
          f"{eA[n].mean():8.4f} {eA2[n].mean():8.4f} {b:8.4f}")

print(f"\n=== [5] B 개선율과 95% 신뢰구간 (부트스트랩 {args.B}회) ===")
rng = np.random.RandomState(123)
summary = {"kalman": {"q": qn, "r": r, "alpha": a}, "gaps": {}}
for n in GAPS:
    segs = te[n][0]
    eb = np.mean([e[n] for e in eB], 0)                       # 시드 평균 오차
    imp = (eH[n].mean() - eb.mean()) / eH[n].mean() * 100
    ci_b, p_b = G.boot_impr(eH[n], eb, segs, args.B, rng)
    ci_s, _ = G.boot_impr(eH[n], eb, np.arange(len(eb)), args.B, rng)
    impk = (eK[n].mean() - eb.mean()) / eK[n].mean() * 100
    ci_k, p_k = G.boot_impr(eK[n], eb, segs, args.B, rng)
    ps = [(eH[n].mean() - e[n].mean()) / eH[n].mean() * 100 for e in eB]
    print(f"{n:>3d}f vs 마지막값 {imp:6.1f}%  세그먼트CI [{ci_b[0]:6.1f}, {ci_b[1]:6.1f}]  "
          f"표본CI(참고) [{ci_s[0]:6.1f}, {ci_s[1]:6.1f}]  P(개선<=0)={p_b:.3f}")
    print(f"     vs 칼만     {impk:6.1f}%  세그먼트CI [{ci_k[0]:6.1f}, {ci_k[1]:6.1f}]  P(개선<=0)={p_k:.3f}")
    print(f"     시드별 개선(vs 마지막값) {np.min(ps):.1f} ~ {np.max(ps):.1f}%")
    summary["gaps"][n] = dict(
        n_samples=int(len(eb)), n_segments=int(len(np.unique(segs))),
        hold=float(eH[n].mean()), linear=float(eL[n].mean()), kalman=float(eK[n].mean()),
        A=float(eA[n].mean()), A_shift=float(eA2[n].mean()), B=float(eb.mean()),
        impr_vs_hold=float(imp), ci_seg=list(map(float, ci_b)), ci_sample=list(map(float, ci_s)),
        p_le0=p_b, impr_vs_kalman=float(impk), ci_kalman=list(map(float, ci_k)),
        seed_range=[float(min(ps)), float(max(ps))])
json.dump(summary, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=2)
print(f"\nsaved -> {OUT/'summary.json'}, models/stage1_B_seed*.pt")
