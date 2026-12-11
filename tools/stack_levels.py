"""쌓기 시뮬레이션(stack.py)의 결과를 단 수별로 견준다: 상자마다 팔을 얼마나 뻗었고 몇 초 걸렸는지를 previews/17_stack_levels.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/stack_levels.py 7 9 10      (logs/stack<단 수>.csv를 읽는다)
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
fig, (reach, pace) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
for levels, color in zip(map(int, sys.argv[1:]), ("#2e7d32", "#f9a825", "#c62828", "#1565c0")):
    with open(ROOT / f"logs/stack{levels}.csv") as file:
        rows = list(csv.DictReader(file))
    assert rows, f"logs/stack{levels}.csv가 비어 있다"
    get = lambda key: np.array([float(row[key]) for row in rows])  # noqa: E731
    order, level, stretch, cycle = np.arange(1, len(rows) + 1), get("from_level"), get("stretch_max"), get("cycle_s")
    fallen = int(((get("off_xy_mm") > 15) | (np.abs(get("off_z_mm")) > 15) | (get("tilt_deg") > 3)).sum())
    done = f"{len(rows)}/{levels * 6}개"
    label = f"{levels}단: {done}, 신장률 최대 {stretch.max():.0%}, 팔레트 하나 {cycle.sum() / 60:.1f}분, 막힘 {int(get('blocked').sum())}번, 무너짐 {fallen}개"
    reach.plot(order, stretch * 100, color=color, lw=1.8, label=label)
    pace.plot(order, cycle, color=color, lw=1.8, label=f"{levels}단: 평균 {cycle.mean():.1f}s, 가장 느린 상자 {cycle.max():.1f}s")
    print(label)
    for top in sorted(set(level), reverse=True):  # 단마다 한 줄
        mine = level == top
        print(f"    {int(top):2d}단을 내릴 때: 신장률 최대 {stretch[mine].max():.0%}, 상자 하나에 {cycle[mine].mean():.1f}s, 놓인 자리 오차 최대 {get('off_xy_mm')[mine].max():.1f} mm")
reach.axhline(90, color="black", ls="--", lw=1, label="90%: layout.py가 지키는 상한")
reach.set_ylim(top=120)  # 범례가 선을 가리지 않게 위를 비운다
reach.set_ylabel("상자 하나를 옮기는 동안의 팔 신장률 최댓값 (%)")
pace.set_ylabel("상자 하나를 옮기는 데 걸린 시간 (s)")
for ax in (reach, pace):
    ax.set_xlabel("옮긴 순서 (맨 위 단의 1번부터. 여섯 개마다 한 단씩 내려간다)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper center")
fig.suptitle("빈 상자를 한 단씩 옮겨 쌓기: 단 수에 따라 팔을 얼마나 뻗고 얼마나 느려지는가 (M-20iD/25, 상자 그리퍼, 놓는 오차 ±3 mm 가정)", fontsize=12)
fig.tight_layout()
fig.savefig(ROOT / "previews/17_stack_levels.png")
print("previews/17_stack_levels.png")
