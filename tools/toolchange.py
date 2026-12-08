"""툴 교체에서 어디가 떨어지고 무엇이 로봇에 남는지: 로봇 플랜지에서 툴 끝까지의 적층을 previews/12_toolchange.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/toolchange.py
치수 출처: ~/Downloads/01_rotor_gripper/README.md(로터), 20261204_crate_gripper_assemble.zip의 README.md(상자). 단위 mm.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
STAYS = [("", 5, "#90a4ae"), ("카메라 브라켓 5 (왼쪽 끝) + 익스텐션 200", 200, "#b0bec5"), ("JTCRA-40 MS 58", 58, "#546e7a")]  # 로봇에 남는 쪽
TOOLS = {
    "로터 그리퍼 체결\n(지금 시뮬의 상태)": [("TP 20", 20, "#ffb74d"), ("플랜지\n12", 12, "#ffe0b2"), ("AF316L-20 90", 90, "#a5d6a7"), ("육각 핀 60", 60, "#66bb6a")],
    "빈 MS\n(거치와 체결 사이)": [],
    "상자 그리퍼 체결": [("TP 20", 20, "#ffb74d"), ("플랜지\n12", 12, "#ffe0b2"), ("AF30A-50 + 훅/패널 147", 147, "#90caf9")],
}
fig, ax = plt.subplots(figsize=(14, 4.6), dpi=120)
for row, (name, tool) in enumerate(TOOLS.items()):
    at = 0
    for label, length, color in STAYS + tool:
        ax.barh(row, length, left=at, color=color, edgecolor="white", height=0.62)
        ax.text(at + length / 2, row, label, ha="center", va="center", fontsize=8.5, rotation=90 if length < 15 else 0)
        at += length
    ax.text(at + 6, row, f"툴 끝까지 {at} mm", va="center", fontsize=10, weight="bold")
split = sum(length for _, length, _ in STAYS)
ax.axvline(split, color="#e53935", ls="--", lw=2)
ax.text(split, 2.62, f"분리면: MS | TP 결합면 (플랜지에서 {split} mm)", color="#e53935", ha="center", fontsize=10)
ax.set_yticks(range(len(TOOLS)), TOOLS.keys())
ax.set_xlim(0, 520)
ax.set_ylim(2.9, -0.5)
ax.set_xlabel("로봇 플랜지에서의 거리 (mm)")
ax.set_title("툴 교체: 회색은 로봇에 남고(카메라 포함), 결합면 오른쪽만 바뀐다. 프로그램이 알아야 할 툴 끝은 세 가지다", fontsize=12)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
out = Path(__file__).resolve().parent.parent / "previews/12_toolchange.png"
fig.savefig(out, bbox_inches="tight")
print(out.relative_to(out.parent.parent))
