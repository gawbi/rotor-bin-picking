"""상자 벽 때문에 집을 수 없는 자리의 지도: 층마다 로터 51개 자리를 색으로 칠해 previews/10_wall_map.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/wall_map.py

초록 = 조를 어느 방향으로 돌려도 들어간다.  노랑 = 벽과 나란한 쪽으로 돌려야만 들어간다.
파랑 = 똑바로는 어느 방향으로도 벽에 걸리지만 툴을 6~18도 기울이면 들어간다.  빨강 = 기울여도 벽에 걸린다.
규칙은 sim.py의 choose()가 집을 때 쓰는 layout.jaw_clear()와 LEANS 그대로다(그리퍼 단면 3단과 상자 안쪽 치수).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import CRATE_FLOOR, CRATE_INNER, LEANS, PITCH, ROOT, ROTOR_R, ROTOR_T, jaw_clear  # noqa: E402

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
grid = [((i - (8 - j % 2) / 2) * PITCH, (j - 2.5) * PITCH * np.sqrt(0.75)) for j in range(6) for i in range(9 - j % 2)]  # layout.nest()의 격자(밀지 않은 것)
angles = np.radians(np.arange(0, 180, 5))
fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), dpi=120)
for layer, ax in enumerate(axes.ravel(), start=1):
    top = CRATE_FLOOR + layer * ROTOR_T
    count = {"#4caf50": 0, "#fbc02d": 0, "#1e88e5": 0, "#e53935": 0}
    for x, y in grid:
        clear = [jaw_clear((x, y), a, top) for a in angles]
        leaning = any(jaw_clear((x, y), a, top, lean=lean) for lean in LEANS for a in np.radians((0, 90, 180, 270)))
        color = "#4caf50" if all(clear) else "#fbc02d" if any(clear) else "#1e88e5" if leaning else "#e53935"
        count[color] += 1
        ax.add_patch(plt.Circle((x * 1000, y * 1000), ROTOR_R * 1000, color=color, ec="white"))
    half = np.array(CRATE_INNER) * 500
    ax.add_patch(plt.Rectangle(-half, *(2 * half), fill=False, lw=2))
    ax.set_xlim(-half[0] - 8, half[0] + 8)
    ax.set_ylim(-half[1] - 8, half[1] + 8)
    ax.set_aspect("equal")
    ax.axis("off")
    free, turned, leaned, blocked = count.values()
    ax.set_title(f"{layer}층 (윗면 높이 {top * 1000:.1f} mm)\n자유 {free}   벽과 나란히만 {turned}   기울여서 {leaned}   불가 {blocked}", fontsize=11)
fig.suptitle("상자 벽 때문에 집을 수 없는 자리 (로터 그리퍼 v25, 삽입 10 mm, 벽과의 여유 2 mm)\n초록 = 어느 방향이나   노랑 = 조를 벽과 나란히 돌려야   파랑 = 툴을 6~18도 기울여야   빨강 = 기울여도 벽에 걸림", fontsize=13)
fig.savefig(ROOT / "previews/10_wall_map.png", bbox_inches="tight")
print("previews/10_wall_map.png")
