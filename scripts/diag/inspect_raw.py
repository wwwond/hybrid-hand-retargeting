"""data/raw 폴더별 내용 점검 (읽기 전용)"""
import json
from collections import Counter
from pathlib import Path
import numpy as np

USED = {"task_left_1790439137", "task_left_1790489302", "task_left_1790418447", "task_left_1790439514"}
print(f"{'세션':<34s}{'사용':>4s}{'프레임':>7s}{'world':>7s}{'hold':>7s}{'라벨':>6s}  손(handedness)          동작")
for d in sorted(Path("data/raw").iterdir()):
    if not d.is_dir():
        continue
    lm, lab = d / "landmarks.jsonl", d / "labels_nofilter.npz"
    if not lm.exists():
        print(f"{d.name:<34s}{'*' if d.name in USED else '':>4s}  landmarks.jsonl 없음: {[p.name for p in d.iterdir()][:6]}")
        continue
    n = nw = 0; ph, hd, tk = Counter(), Counter(), Counter()
    keys = None
    with open(lm) as f:
        for line in f:
            r = json.loads(line); n += 1
            keys = keys or sorted(r.keys())
            if r.get("world_landmarks"):
                nw += 1
            ph[r.get("phase", "-")] += 1
            hd[str(r.get("handedness", "-"))] += 1
            tk[str(r.get("task", "-"))] += 1
    labinfo = "-"
    if lab.exists():
        L = np.load(lab, allow_pickle=True)
        labinfo = "OK" if "qpos_indep" in L and len(L["qpos_indep"]) == n else "불일치"
    hds = ", ".join(f"{k}:{v}" for k, v in hd.most_common(3))
    tks = ", ".join(k for k, _ in tk.most_common(6))
    print(f"{d.name:<34s}{'*' if d.name in USED else '':>4s}{n:>7d}{nw:>7d}{ph.get('hold', 0):>7d}{labinfo:>6s}  {hds:<22s}  {tks}")
print("\n첫 세션 레코드 키 예시:", keys)
