# 웹캠 기반 로봇 손 실시간 리타게팅

노트북 웹캠으로 사람 손을 인식해, 시뮬레이터 속 로봇 손(Inspire Hand)이 실시간으로 따라 움직이게 하는 ROS2 시스템입니다. GPU 없이 노트북 CPU만 사용합니다.

![demo](docs/media/demo.gif)

> 왼쪽: 손 인식 화면 · 오른쪽: PyBullet 로봇 손

**MediaPipe · dex-retargeting · ROS2 Jazzy · PyBullet · PyTorch**

---

## 동작 방식

```
웹캠 ─▶ MediaPipe (손 관절 21점, 3D)
          │
          ├─ 인식됨 ─▶ 손 좌표계 정규화 ─▶ 로봇 관절 각도 계산 ─┐
          │                                                   ├─▶ 범위 보정 ─▶ ROS2 ─▶ PyBullet
          └─ 끊김 ───▶ 직전 값 유지 (옵션: 학습 모델) ───────┘
```

| 노드 | 역할 | 토픽 |
|---|---|---|
| `hand_tracker` | 손 인식, 관절 각도 계산, 끊긴 구간 처리 | `/hand_joint_states`, `/hand_pose` |
| `robot_hand` | PyBullet 로봇 손 제어 | 위 두 토픽 구독 |

---

## 핵심 결과

| 항목 | 결과 |
|---|---|
| 처리량 | 23–29 Hz (시뮬레이터 동시 실행 29.4 Hz / 트래커 단독 23.4 Hz) |
| 병목 | 손 인식 24 ms가 대부분, 관절 각도 계산은 2.1 ms |
| 인식 실패 원인 | 조명은 영향 없음 (97.6–98.6 %), 손가락이 서로 가릴 때 떨어짐 (91.6 %) |
| 끊긴 구간 복원 | 학습 모델이 직전 값 유지보다 정확하지 않음 (아래) |

---

## 인식이 끊긴 구간에 학습 모델이 필요할까

**왜** — 손가락이 서로 가리면 인식이 끊겨 로봇이 멈춥니다. 직전 움직임으로 이 구간을 채울 수 있는지 확인했습니다.

**어떻게**
- 정상 인식 구간을 일부러 가리고, 예측을 실제 계산값과 비교했습니다. (실제로 가려진 구간은 정답이 없습니다.)
- 평가 코드에서 예측 시점이 1프레임 밀린 오류와, 검증 데이터의 99 %가 학습 데이터와 겹치는 문제를 찾아 고쳤습니다.
- 입력(손 좌표 / 관절 각도), 입력 길이(4–32프레임), 모델(MLP / GRU / 1D-CNN)을 비교해 **관절 각도 32프레임 + MLP**를 골랐습니다. GRU·CNN과 성능 차이가 없어 가장 단순한 쪽을 택했습니다.
- 마지막으로, 학습과 모델 선택에 전혀 쓰지 않은 **새 녹화 3세션**으로 평가했습니다.

**결과** — 오차 (rad, 낮을수록 좋음)

| 끊긴 길이 | 직전 값 유지 | 학습 모델 |
|---|---|---|
| 1프레임 | **0.025** | 0.029 |
| 10프레임 | **0.094** | 0.110 |
| 20프레임 | **0.162** | 0.181 |
| 40프레임 | 0.259 | 0.263 |

- 1–20프레임에서 **직전 값 유지가 더 정확**했습니다 (95 % 신뢰구간 기준 유의). 손이 천천히 움직일 때 모델이 불필요한 움직임을 예측하는 것으로 보입니다.
- 처음 만든 모델(손 좌표 16프레임)보다는 오차가 6–14 % 작았지만, 단순한 방법을 넘지는 못했습니다.
- 세부 수치와 실험 코드: `results/`, `scripts/eval_*.py`

---

## 설계에서 내린 판단

- **학습 모델의 역할을 측정으로 정함** — 관절 각도 계산은 2.1 ms로 프레임 예산의 6 %였고, 출력 떨림은 지연 없는 필터(EMA)로 충분히 줄었습니다. 그래서 학습 모델은 계산이 불가능한 구간, 즉 인식이 끊긴 구간에만 쓰도록 했습니다.
- **절대 각도 대신 변화량 예측** — 모델이 이어받는 순간 로봇이 튀지 않도록, 마지막 관측값에 예측한 변화량을 더합니다.
- **관절 범위 보정** — 손을 활짝 펴도 로봇 손가락이 26–44° 굽어 있었습니다. 시작할 때 3초간 편 손을 측정해 그 값을 0으로 맞추고, 출력 직전 한 곳에서만 적용합니다.

$$q' = \frac{q - q^{open}}{q^{max} - q^{open}} \cdot q^{max}$$

- **손목 회전** — 사람 손과 로봇 손에서 같은 의미의 축(손끝 방향, 손바닥 방향)을 실측해 회전을 옮겼습니다. 한 프레임에 45° 넘게 튀는 값은 버리고, 2프레임 연속이면 실제 움직임으로 봅니다.

---

## 한계

- 카메라 한 대라서, 손을 앞뒤로 기울이는 회전은 부정확합니다.
- 1인 데이터입니다. 다른 사람의 손은 검증하지 않았습니다.
- 위 결과에 따라 끊긴 구간은 기본으로 직전 값을 유지합니다. 학습 모델은 `--policy` 옵션으로 켤 수 있습니다.

---

## 실행

**환경**: Ubuntu 24.04, ROS2 Jazzy, Python 3.12

```bash
cd ~
git clone https://github.com/wwwond/hybrid-hand-retargeting.git hand-retarget && cd hand-retarget
python3 -m venv .venv --system-site-packages     # ROS2 파이썬 패키지 접근에 필요
source .venv/bin/activate
pip install mediapipe dex_retargeting pybullet torch opencv-python trimesh "scipy<1.13"

# 로봇 손 모델 (PyBullet은 .glb를 못 읽어 .obj로 변환)
git clone https://github.com/dexsuite/dex-retargeting dex-retargeting-repo
cd dex-retargeting-repo && git submodule update --init && cd ..
python scripts/convert_glb_to_obj.py

# MediaPipe 손 인식 모델 → models/hand_landmarker.task 에 저장
# https://developers.google.com/mediapipe/solutions/vision/hand_landmarker

# 빌드 — 반드시 venv 파이썬으로
source /opt/ros/jazzy/setup.bash
cd ros2_ws && python -m colcon build --symlink-install && source install/setup.bash
```

```bash
# 터미널 1
ros2 run hand_teleop robot_hand
# 터미널 2 — 시작 후 손을 활짝 펴고 3초 유지 (범위 보정)
ros2 run hand_teleop hand_tracker
# 끊긴 구간에 학습 모델을 쓰려면: ros2 run hand_teleop hand_tracker --policy
```

---

## 디렉토리

```
configs/        리타게팅 설정, 기준 자세·보정값
models/         학습된 모델 (policy.pt)
ros2_ws/        ROS2 패키지 hand_teleop
scripts/        라벨 생성, 데이터셋 구성, 학습, 평가
scripts/diag/   좌표계·라벨 품질 진단
results/        평가 실험 로그와 요약
sim/            PyBullet 로봇 손 검증
src/perception/ 데이터 수집, 손 좌표계 정규화
```
