"""모서리 로터를 집을 때 그리퍼가 벽에 걸리는 모양: 위에서 본 그림을 previews/11_corner_jaw.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/corner_jaw.py

2층의 모서리 로터(격자 그대로의 자리: 짧은 벽에서 21.5mm, 긴 벽에서 29.2mm)에 조를 여러 방향으로 대 본다.
사각형은 상자 테두리 아래로 내려가는 그리퍼 단면이다(layout.ENVELOPE). 벽과의 여유 2mm를 넘으면 빨강.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, ENVELOPE, GRASP, INSERT, PITCH, ROOT, ROTOR_R, ROTOR_T, jaw_clear  # noqa: E402

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
half = np.array(CRATE_INNER) / 2
spot, top = np.array((-4 * PITCH, -2.5 * PITCH * np.sqrt(0.75))), CRATE_FLOOR + 2 * ROTOR_T
cases = [(0, 0, "조를 긴 벽과 나란히"), (45, 0, "조를 대각선으로"), (135, 0, "조를 반대 대각선으로"), (90, 0, "조를 짧은 벽과 나란히"), (90, 6, "+ 툴을 6도 기울임"), (90, 12, "+ 툴을 12도 기울임")]
fig, axes = plt.subplots(1, len(cases), figsize=(21, 4.6), dpi=120)
for ax, (angle, lean, name) in zip(axes, cases):
    a, tilt = np.radians(angle), np.radians(lean)
    ax.add_patch(plt.Rectangle(-half * 1000, *(2000 * half), fill=False, lw=3))
    ax.add_patch(plt.Circle(spot * 1000, ROTOR_R * 1000, color="#b0bec5"))
    ax.add_patch(plt.Circle(spot * 1000, 6.2, color="white"))
    for (height, along, across), label in zip(ENVELOPE, ("손끝 몸통", "조", "본체")):
        along += GRASP
        if top - INSERT + height - along * abs(np.sin(tilt)) >= CRATE_SIZE[2]:
            continue  # 이 단면은 상자 테두리 위에 있다
        center = spot + (height - INSERT / 2) * np.sin(tilt) * np.array((np.cos(a), np.sin(a)))
        reach = np.array((along * abs(np.cos(a)) + across * abs(np.sin(a)), along * abs(np.sin(a)) + across * abs(np.cos(a))))
        hit = np.any(np.abs(center) + reach > half - 0.002)
        corners = np.array(((-along, -across), (along, -across), (along, across), (-along, across))) @ np.array(((np.cos(a), np.sin(a)), (-np.sin(a), np.cos(a)))) + center
        ax.add_patch(plt.Polygon(corners * 1000, fill=False, ec="#e53935" if hit else "#2e7d32", lw=2.5))
        ax.annotate(label, corners[2] * 1000, fontsize=8, color="#e53935" if hit else "#2e7d32")
    ok = jaw_clear(spot, a, top, lean=tilt)
    ax.set_title(f"{name}\n{'들어간다' if ok else '벽에 걸린다'}", fontsize=12, color="#2e7d32" if ok else "#e53935")
    ax.set_xlim(-half[0] * 1000 - 12, -half[0] * 1000 + 85)
    ax.set_ylim(-half[1] * 1000 - 12, -half[1] * 1000 + 85)
    ax.set_aspect("equal")
    ax.axis("off")
fig.suptitle("모서리 로터(2층)에 조를 대 본 모양, 위에서 본 그림. 회색 = 로터, 검은 선 = 상자 안쪽 벽, 사각형 = 상자 안으로 내려가는 그리퍼 단면(초록 = 여유 있음, 빨강 = 벽에 걸림)", fontsize=12)
fig.savefig(ROOT / "previews/11_corner_jaw.png", bbox_inches="tight")
print("previews/11_corner_jaw.png")
