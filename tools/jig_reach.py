"""툴 거치대(지그)를 셀의 어디에 두면 닿는가: 결합면 높이별로 바닥 위 자리마다 팔 신장률을 칠해 previews/13_jig_reach.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/jig_reach.py      (Isaac Sim 없이 역기구학만 푼다. 1분쯤)

자리마다 "툴을 아래로 향하고 결합면을 그 높이에 맞춘 자세"와 "거기서 LIFT만큼 곧게 올린 자세" 사이를 직선으로 오갈 수 있는지 본다.
거치·체결 때 로봇 플랜지는 어느 툴을 달았든 결합면 위 SPLIT에 있으므로 이 지도는 로터 그리퍼, 빈 MS, 상자 그리퍼에 똑같이 맞는다.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import BASE, CRATE_SIZE, CRATES, DROP, FENCE_X, FENCE_Y, PALLET, PALLET_SIZE, ROOT, TCP, back, chain, frame, solve  # noqa: E402

SPLIT = 0.263  # 로봇 플랜지에서 MS|TP 결합면까지(브라켓 5 + 익스텐션 200 + MS 58)
LIFT = 0.22  # 가정: 위에서 내려놓는 지그. 매달린 툴(결합면 아래 182mm)이 지그 위로 다 빠질 때까지 곧게 올린다
HEIGHTS = (0.40, 0.60, 0.80)  # 결합면의 바닥에서의 높이
STEP = 0.075

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
arm, to_base = chain(), np.linalg.inv(BASE)
shoulder, wrist = arm.upto("J2_link"), arm.upto("J5_link")
stretch = lambda q: np.linalg.norm(wrist.fk(q)[:3, 3] - shoulder.fk(q)[:3, 3]) / (0.84 + np.hypot(0.215, 0.89))  # noqa: E731  layout.py 자체 검사와 같은 식
xs = np.arange(FENCE_X[0] + 0.1, FENCE_X[1] - 0.05, STEP)
ys = np.arange(-FENCE_Y + 0.1, FENCE_Y - 0.05, STEP)

fig, axes = plt.subplots(1, len(HEIGHTS), figsize=(19, 7.2), dpi=110)
for ax, height in zip(axes, HEIGHTS):
    grid = np.full((len(ys), len(xs)), np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            seated = to_base @ frame((0, 0, -1), (0, 1, 0), (x, y, height - (TCP - SPLIT)))  # 핀 끝 기준으로 적은 같은 자세
            q = solve(arm, back(seated, LIFT))
            path = arm.line(q, seated) if q is not None else None
            if path is not None:
                grid[i, j] = max(stretch(p) for p in path)
    good = grid < 0.9
    reach = np.hypot(*np.meshgrid(xs, ys))[good]
    print(f"결합면 높이 {height:.2f} m: 닿는 칸 {np.isfinite(grid).sum()}개, 신장률 90% 미만 {good.sum()}개, J1 축에서 {reach.min():.2f}~{reach.max():.2f} m")
    shown = ax.imshow(grid, origin="lower", extent=(xs[0] - STEP / 2, xs[-1] + STEP / 2, ys[0] - STEP / 2, ys[-1] + STEP / 2), cmap="RdYlGn_r", vmin=0.5, vmax=1.0)
    ax.contour(xs, ys, np.nan_to_num(grid, nan=2.0), levels=[0.9], colors="black", linewidths=1.2)
    for name, (cx, cy), (sx, sy), color in [("로봇", (0, 0), (0.6, 0.6), "#37474f"), ("팔레트", PALLET, PALLET_SIZE[:2], "#1565c0"), ("놓는 상자", DROP[:2, 3], CRATE_SIZE[:2], "#f9a825")]:
        ax.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False, ec=color, lw=2))
        ax.text(cx, cy, name, ha="center", va="center", fontsize=9, color=color, weight="bold")
    for crate in CRATES:
        ax.add_patch(plt.Rectangle(crate[:2, 3] - np.array(CRATE_SIZE[:2]) / 2, *CRATE_SIZE[:2], fill=False, ec="#f9a825", lw=0.8))
    ax.add_patch(plt.Rectangle((FENCE_X[0], -FENCE_Y), FENCE_X[1] - FENCE_X[0], 2 * FENCE_Y, fill=False, ec="black", lw=2.5))
    ax.text(FENCE_X[1] - 0.03, 0, "도어", rotation=90, ha="right", va="center", fontsize=9)
    ax.set_title(f"결합면 높이 {height:.2f} m (로봇 플랜지 {height + SPLIT:.2f} → {height + SPLIT + LIFT:.2f} m)", fontsize=11)
    ax.set_xlabel("x (m)")
    ax.set_aspect("equal")
axes[0].set_ylabel("y (m)")
fig.colorbar(shown, ax=axes, shrink=0.75, label="팔 신장률 (검은 선 = 90%, 흰 곳 = 닿지 못하거나 곧게 오르내릴 수 없음)")
fig.suptitle(f"툴 거치대를 둘 수 있는 자리: 툴을 아래로 향해 결합면을 맞추고 {LIFT * 1000:.0f} mm 곧게 올릴 수 있는 곳 (M-20iD/25, 로봇 받침대 윗면 0.41 m)", fontsize=13)
fig.savefig(ROOT / "previews/13_jig_reach.png", bbox_inches="tight")
print("previews/13_jig_reach.png")
