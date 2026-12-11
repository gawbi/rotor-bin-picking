"""빈 상자를 2줄 x 3 x 6단으로 간섭 없이 쌓으려면: 무는 벽, 핑거가 들어갈 틈, 옮기는 높이를 실제 치수로 그려 previews/16_stack_clear.png에 남긴다.

실행: ~/isaacsim62_env/bin/python tools/stack_clear.py      (그림만 그린다)
치수 출처: 상자 그리퍼는 ~/Downloads/20261204_crate_gripper_assemble.zip의 열림 자세 STL을 잰 값, 상자는 layout.py와 yellow_crate.stl.
가정: 상자 사이 틈 10 mm(layout.py의 배열), 상자는 포개지지 않는다, 그리퍼는 벽 윗테를 위에서 문다(어느 핑거가 바깥에 오는지는 미확인).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import CRATE_SIZE, PALLET_SIZE, ROOT  # noqa: E402

LONG, SHORT, TALL = CRATE_SIZE
GAP, RIM = 0.010, 0.020  # 상자 사이 틈, 벽 윗테의 폭
BLADE = {"패널": (0.0255, 0.0355), "훅": (0.0065, 0.0355)}  # 열린 핑거 날: 툴 축에서 안쪽 면, 바깥 면까지
JAW, FINGER, BODY, TIP = 0.180, 0.068, 0.0835, 0.442  # 핑거 폭, 날 길이(더 넣으면 몸통이 벽에 닿는다), 몸통 반폭, 로봇 플랜지 -> 핑거 끝
LEVELS, INSERT, MARGIN = 6, 0.06, 0.05  # 단 수, 핑거를 넣는 깊이, 옮기는 상자 밑면과 가장 높은 더미 사이
NEAR = 0.665  # 가까운 줄의 바깥 벽이 로봇 J1 축에서 떨어진 거리(tools/stand_spots.py의 배치)

slack = (BLADE["패널"][0] + BLADE["훅"][0] - RIM) / 2  # 윗테를 열린 핑거 한가운데에 넣었을 때 양쪽 여유
need = {name: outer - inner + slack for name, (inner, outer) in BLADE.items()}  # 그 핑거가 바깥에 올 때 상자 바깥 면 너머로 비어 있어야 하는 폭
assert min(need.values()) > GAP, "이웃과 맞닿은 안쪽 벽도 물 수 있다면 아래 규칙(바깥 벽만)이 필요 없다"
assert INSERT < FINGER and JAW < SHORT - 2 * RIM
top = PALLET_SIZE[2] + LEVELS * TALL
carry = top + MARGIN
flange = carry + TALL - INSERT + TIP
print(f"열린 핑거 사이 {(2 * slack + RIM) * 1000:.0f} mm에 윗테 {RIM * 1000:.0f} mm: 놓는 오차 여유 ±{slack * 1000:.0f} mm")
print("바깥에 필요한 빈 틈: " + ", ".join(f"{name}이 바깥이면 {v * 1000:.0f} mm" for name, v in need.items()) + f" (상자 사이 틈 {GAP * 1000:.0f} mm)")
print(f"{LEVELS}단 윗면 {top:.3f} m, 옮기는 상자 밑면 {carry:.3f} m, 그때 로봇 플랜지 {flange:.3f} m")

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
fig, (above, side) = plt.subplots(1, 2, figsize=(17, 8.2), dpi=110, gridspec_kw={"width_ratios": (1, 1.25)})
box = lambda ax, x, y, w, h, **kw: ax.add_patch(plt.Rectangle((x, y), w, h, **kw))  # noqa: E731

# 1) 위에서 본 한 단: 옆(u)으로 셋, 로봇에서 멀어지는 쪽(v)으로 두 줄. 번호는 시계방향
box(above, -PALLET_SIZE[0] / 2, -PALLET_SIZE[1] / 2, *PALLET_SIZE[:2], fc="#eeeeee", ec="#757575", lw=1.5)
centers = {}
for row, numbers in ((1, (1, 2, 3)), (-1, (6, 5, 4))):
    for column, number in zip((-1, 0, 1), numbers):
        u, v = column * (SHORT + GAP), row * (LONG + GAP) / 2
        centers[number] = u, v
        box(above, u - SHORT / 2, v - LONG / 2, SHORT, LONG, fc="#fff8e1", ec="#f9a825", lw=1.2)
        above.text(u, v, str(number), ha="center", va="center", fontsize=22, weight="bold", color="#424242")
        edge = v + row * LONG / 2
        above.plot((u - SHORT / 2, u + SHORT / 2), (edge, edge), color="#d32f2f", lw=5, solid_capstyle="butt")
        low = min(edge - row * (RIM + need["패널"]), edge + row * need["훅"])
        box(above, u - JAW / 2, low, JAW, RIM + sum(need.values()), fc="#1e88e5", alpha=0.45, lw=0)
for a, b in zip(range(1, 6), range(2, 7)):
    above.annotate("", centers[b], centers[a], arrowprops=dict(arrowstyle="->", color="#616161", lw=1.3, shrinkA=22, shrinkB=22))
above.annotate(f"상자 사이 틈 {GAP * 1000:.0f} mm\n핑거({min(need.values()) * 1000:.0f}~{max(need.values()) * 1000:.0f} mm)가 못 들어간다\n→ 안쪽 벽은 못 문다", (0.125, 0), (0.42, 0.0), fontsize=10, color="#b71c1c", va="center", arrowprops=dict(arrowstyle="->", color="#b71c1c"))
above.text(0, 0.47, "빨강 = 무는 벽: 바깥을 향한 짧은 벽    파랑 = 열린 핑거가 차지하는 자리", ha="center", fontsize=10)
above.text(0, -0.50, "↓ 로봇 쪽", ha="center", fontsize=11)
above.set_title("위에서 본 한 단: 시계방향 1 → 6 (먼 줄 먼저), 두 줄이라 모든 상자에 바깥 벽이 있다", fontsize=11)
above.set_xlim(-0.6, 0.92)
above.set_ylim(-0.6, 0.6)
above.set_aspect("equal")
above.set_xlabel("옆 (m)")
above.set_ylabel("로봇에서 멀어지는 쪽 (m)")

# 2) 옆에서 본 모습: 5단까지 쌓고 6단의 먼 줄을 놓은 뒤, 가까운 줄에 놓을 상자를 들고 온 순간
box(side, 0.10, 0, 0.20, 0.41, fc="#cfd8dc", ec="#37474f")
side.text(0.20, 0.20, "로봇\n받침대", ha="center", va="center", fontsize=9)
box(side, NEAR - 0.165, 0, PALLET_SIZE[0], PALLET_SIZE[2], fc="#eeeeee", ec="#757575", lw=1.5)
for k in range(LEVELS):
    for r in (NEAR, NEAR + LONG + GAP):
        placed = k < LEVELS - 1 or r > NEAR
        box(side, r, PALLET_SIZE[2] + k * TALL, LONG, TALL, fc="#fff8e1" if placed else "none", ec="#f9a825", lw=1.2, ls="-" if placed else "--")
box(side, NEAR, carry, LONG, TALL, fc="#ffe082", ec="#f57f17", lw=1.8)
axis, tip = NEAR + RIM / 2 - (BLADE["패널"][0] - BLADE["훅"][0]) / 2, carry + TALL - INSERT  # 훅을 바깥(로봇 쪽)에 둔 그림
box(side, axis - BLADE["훅"][1], tip, BLADE["훅"][1] - BLADE["훅"][0], FINGER, fc="#e64a19", ec="none")
box(side, axis + BLADE["패널"][0], tip, BLADE["패널"][1] - BLADE["패널"][0], FINGER, fc="#1565c0", ec="none")
box(side, axis - BODY, tip + FINGER, 2 * BODY, 0.082, fc="#8d6e63", ec="none")
box(side, axis - 0.054, tip + FINGER + 0.082, 0.108, TIP - FINGER - 0.082, fc="#546e7a", ec="none")
side.text(axis - 0.075, tip + 0.30, "툴체인저\n익스텐션\n(카메라는\n벽과 나란한\n옆쪽)", ha="right", va="center", fontsize=9)
for z, label in ((top, f"{LEVELS}단 윗면 {top:.2f} m"), (carry, f"옮기는 상자 밑면 {carry:.2f} m (더미 + {MARGIN * 100:.0f} cm)"), (tip + TIP, f"그때 로봇 플랜지 {tip + TIP:.2f} m")):
    side.axhline(z, color="#9e9e9e", lw=0.8, ls=":")
    side.text(1.60, z + 0.012, label, ha="right", fontsize=9.5)
side.annotate(f"바깥 핑거는 벽 밖으로 {min(need.values()) * 1000:.0f}~{max(need.values()) * 1000:.0f} mm\n(받침대·펜스·거치대에서 그만큼 띄운다)", (axis - BLADE["훅"][1], tip + 0.03), (0.02, 0.62), fontsize=9.5, color="#b71c1c", arrowprops=dict(arrowstyle="->", color="#b71c1c"))
side.annotate(f"줄 사이 틈 {GAP * 1000:.0f} mm: 놓는 오차 ±{GAP * 500:.0f} mm 안", (NEAR + LONG + GAP / 2, 0.40), (1.12, 1.05), fontsize=9.5, color="#b71c1c", arrowprops=dict(arrowstyle="->", color="#b71c1c"))
side.text(NEAR + LONG / 2, carry + TALL / 2, "④ 들고 온 빈 상자", ha="center", va="center", fontsize=9.5)
side.text(NEAR + LONG * 1.5 + GAP + 0.03, top - 2.5 * TALL, "먼 줄 ①②③\n먼저 놓음", ha="center", va="center", fontsize=9)
side.set_title("옆에서 본 모습: 단 단위로 쌓으면 이웃은 늘 같은 높이거나 낮다 (기둥 하나씩 쌓으면 옆 더미가 툴·카메라보다 높아진다)", fontsize=11)
side.set_xlim(0, 1.65)
side.set_ylim(0, 1.36)
side.set_aspect("equal")
side.set_xlabel("로봇 J1 축에서의 거리 (m)")
side.set_ylabel("바닥에서의 높이 (m)")
fig.tight_layout()
fig.savefig(ROOT / "previews/16_stack_clear.png")
print("previews/16_stack_clear.png")
