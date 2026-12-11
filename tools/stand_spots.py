"""셀 배치안: 빈 상자 팔레트와 툴 거치대를 어디에 둘까. 후보마다 팔 자세와 이동량을 재고 동선에 겹쳐 previews/15_stand_spots.png에 그린다.

실행: ~/isaacsim62_env/bin/python tools/stand_spots.py      (Isaac Sim 없이 역기구학만 푼다. 10초쯤)
흐름(2026-12-08 사용자): 로터가 든 상자가 팔레트에 여러 단으로 쌓여 온다. 비운 상자는 상자 그리퍼로 바꿔 쥐고 따로 있는 빈 상자 팔레트에 옮겨 쌓는다.
한 단은 2 x 3 = 6개, 6단. 빈 상자 팔레트는 같은 배열을 90도 돌린 3 x 2이고 계산식은 하나다(팔레트 좌표로 풀고 팔레트의 변환만 바꾼다).
빈 상자는 놓는 상자 쪽(-y)에 쌓는다(2026-12-08 사용자). 그래서 로터를 놓는 상자는 반대쪽(+y)으로 옮겼다(가정).
가정: 거치대는 슬롯 두 개를 로봇에서 같은 거리에 PITCH 간격으로 두고 위에서 LIFT만큼 곧게 내려 꽂는다.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch, Wedge  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import BASE, CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, FENCE_X, FENCE_Y, HOME, PALLET, PALLET_SIZE, PANEL, ROOT, TCP, back, chain, frame, pose, scan, solve  # noqa: E402
from layout import STACK as CRATES  # noqa: E402
from layout import TO_EMPTY as TURN  # noqa: E402

SPLIT, LIFT, HEIGHT, PITCH = 0.263, 0.22, 0.60, 0.30  # 플랜지->결합면, 곧게 오르내리는 거리, 결합면 높이, 슬롯 간격(상자 그리퍼 폭 0.18 + 여유)
SWING = 0.125  # 가장 큰 툴(상자 그리퍼 180 x 167 mm)이 차지하는 반지름
LEVELS, INSERT, CARRY = 6, 0.06, 0.15  # 쌓인 단 수, 상자 그리퍼 핑거가 벽 위에서 들어가는 깊이(날 길이 68 mm 안쪽), 상자를 이웃 위로 빼 올리는 높이(상자 높이 0.105 + 여유)
DROP = pose((0.0, 0.85, PALLET_SIZE[2]))  # 가정: 로터를 놓는 상자. layout.py의 DROP을 y로 뒤집은 자리
# 거치대 후보: 이름 -> (설명, 두 슬롯의 가운데, 그림에서 글자를 둘 곳)
# A, B, D는 예전 그림과 같은 자리다. E는 B를 y로 뒤집은 자리(예전 C는 E와 겹쳐서 뺐다)
SPOTS = {"A": ("들어오는 팔레트와 놓는 상자 사이", (0.85, 0.85), (1.3, 1.3)), "B": ("빈 상자 팔레트 자리(예전 권장)", (-0.62, -0.75), (-0.72, -0.22)), "D": ("두 팔레트 사이", (0.85, -0.85), (1.3, -1.3)), "E": ("놓는 상자 뒤", (-0.62, 0.75), (-0.62, 1.28))}

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
arm, to_base = chain(), np.linalg.inv(BASE)
shoulder, wrist = arm.upto("J2_link"), arm.upto("J5_link")
stretch = lambda q: np.linalg.norm(wrist.fk(q)[:3, 3] - shoulder.fk(q)[:3, 3]) / (0.84 + np.hypot(0.215, 0.89))  # noqa: E731  layout.py 자체 검사와 같은 식
down = lambda xyz: to_base @ frame((0, 0, -1), (0, 1, 0), xyz)  # noqa: E731  툴을 아래로 향한 자세
home = solve(arm, to_base @ HOME)
half = np.array(CRATE_SIZE[:2]) / 2
empties = [TURN @ crate for crate in CRATES]
gone = (TURN @ pose((*PALLET, 0)))[:2, 3]
assert (np.abs(gone - PALLET) >= PALLET_SIZE[:2]).any(), "두 팔레트가 겹친다"


def corners(crates, size=half):
    return np.array([(c @ pose((sx * size[0], sy * size[1], 0)))[:2, 3] for c in crates for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])  # 둘레를 따라 도는 순서


def sector(points):
    """점들을 지날 때 J1이 도는 범위(도). 로봇 뒤쪽을 넘지 않는 배치만 다룬다."""
    angles = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    return angles.min(), angles.max()


# 1) 몇 단까지 닿는가: 단마다 스캔, 로터 집기(귀퉁이 넷과 가운데, 바닥에 남은 마지막 층), 빈 상자의 벽을 물어 빼 올리기, 빈 상자 팔레트에 놓기
def reach(level):
    """level단째(0부터)의 상자 여섯 개에서 모든 자세가 닿으면 신장률의 최댓값, 하나라도 못 닿으면 None."""
    up, most = pose((0, 0, level * CRATE_SIZE[2])), 0.0
    for crate, empty in zip(CRATES, empties):
        crate, empty = up @ crate, up @ empty
        inner = [(sx * (CRATE_INNER[0] / 2 - 0.02), sy * (CRATE_INNER[1] / 2 - 0.02)) for sx, sy in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))]
        targets = [to_base @ scan(crate)[0]] + [down((crate @ pose((x, y, CRATE_FLOOR + 0.004)))[:3, 3]) for x, y in inner]
        for c, center in ((crate, PALLET), (empty, gone)):
            out = np.sign((c[:2, 3] - center) @ c[:2, 0])  # 상자 그리퍼는 바깥을 향한 짧은 벽을 문다(tools/stack_clear.py). 먼 줄은 상자 가운데보다 0.18 m 멀다
            wall = (c @ pose((out * (CRATE_SIZE[0] / 2 - 0.01), 0, CRATE_SIZE[2])))[:3, 3]
            # shortcut: 핑거 끝을 로터 그리퍼의 핀 끝(0.445)으로 푼다. 상자 그리퍼는 0.442라 3 mm 다르다, 툴을 장면에 넣을 때 바꾼다
            targets += [down(wall + (0, 0, lift)) for lift in (-INSERT, CARRY - INSERT)]
        for target in targets:
            q = solve(arm, target)
            if q is None:
                return None
            most = max(most, stretch(q))
    return most


levels = [reach(level) for level in range(12)]
assert all(levels[:LEVELS]), f"{LEVELS}단 안에 닿지 못하는 자세가 있다"
print("단마다 신장률: " + ", ".join(f"{k + 1}단 " + ("못 닿음" if v is None else f"{v:.0%}") for k, v in enumerate(levels)))

# 2) 그림: 동선과 후보
rotors, moving = sector(corners([*CRATES, DROP])), sector(corners([*CRATES, *empties]))
fig, ax = plt.subplots(figsize=(11, 11.5), dpi=110)
ax.add_patch(Wedge((0, 0), 1.62, *moving, color="#a5d6a7", alpha=0.35, lw=0))
ax.add_patch(Wedge((0, 0), 1.62, *rotors, color="#90caf9", alpha=0.35, lw=0))
lane = (PALLET[0] - PALLET_SIZE[0] / 2, -PANEL)
ax.add_patch(plt.Rectangle(lane, FENCE_X[1] - lane[0], 2 * PANEL, color="#ffe082", alpha=0.35, lw=0))
ax.add_patch(Wedge((0, 0), 1.62, 172, 188, color="#bdbdbd", alpha=0.6, lw=0))
ax.add_patch(plt.Circle((0, 0), 1.62, fill=False, ec="black", lw=1, ls="--"))
# (이름, 가운데, 크기, 색, 글자를 가운데에서 옮길 만큼): 번호와 겹치지 않게 팔레트 이름은 밖에 적는다
things = [("로봇", (0, 0), (0.6, 0.6), "#37474f", (0, 0)), (f"들어오는 팔레트\n2 x 3, {LEVELS}단", PALLET, PALLET_SIZE[:2], "#1565c0", (0.82, 0)), (f"빈 상자 팔레트: 3 x 2, {LEVELS}단", gone, PALLET_SIZE[:2], "#2e7d32", (0, -0.63)), ("로터 놓는 상자 (가정)", DROP[:2, 3], CRATE_SIZE[:2], "#f9a825", (0, 0.22))]
for name, (cx, cy), (sx, sy), color, (dx, dy) in things:
    ax.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False, ec=color, lw=2))
    ax.text(cx + dx, cy + dy, name, ha="center", va="center", fontsize=10, color=color, weight="bold")
for crates, color in ((CRATES, "#f9a825"), (empties, "#81c784")):
    for number, crate in enumerate(crates, 1):
        ax.add_patch(plt.Polygon(corners([crate]), fill=False, ec=color, lw=0.8))
        ax.text(crate[0, 3] + (0.13 if crates is CRATES else 0), crate[1, 3], str(number), ha="center", va="center", fontsize=11, weight="bold", color="#424242")
ax.add_patch(plt.Rectangle((FENCE_X[0], -FENCE_Y), FENCE_X[1] - FENCE_X[0], 2 * FENCE_Y, fill=False, ec="black", lw=2.5))
ax.plot(*HOME[:2, 3], "k*", ms=14)

for key, (name, (cx, cy), label) in SPOTS.items():
    side = np.array((-cy, cx)) / np.hypot(cx, cy)  # 로봇에서 볼 때 옆 방향
    q, total, worst, turns, blocked = home, 0.0, 0.0, [], set()
    for k in (-0.5, 0.5):
        x, y = np.array((cx, cy)) + k * PITCH * side
        seated = down((x, y, HEIGHT - (TCP - SPLIT)))  # 핀 끝 기준으로 적은 같은 자세
        above = solve(arm, back(seated, LIFT), q)
        path = arm.line(above, seated) if above is not None else None
        assert path is not None, f"{key}: ({x:.2f}, {y:.2f})에 닿지 못한다"
        worst = max(worst, max(stretch(p) for p in path))
        total += np.abs(above - q).max() + 2 * np.abs(path[-1] - above).max()  # 가서, 내려갔다 올라온다
        turns.append(np.degrees(above[0]))
        q = above
        if any(np.abs(np.array((x, y)) - center).max() < PALLET_SIZE[0] / 2 + SWING for center in (PALLET, gone)):
            blocked.add("팔레트 위")
        if x + SWING > lane[0] and abs(y) - SWING < PANEL:
            blocked.add("팔레트 길")
        ax.add_patch(plt.Circle((x, y), SWING, color="#e53935", alpha=0.6, lw=0))
    total = np.degrees(total + np.abs(home - q).max())
    for what, (low, high) in (("로터 동선", rotors), ("빈 상자 동선", moving)):
        if any(low < turn < high for turn in turns):
            blocked.add(what)
    note = "걸림: " + ", ".join(sorted(blocked)) if blocked else "걸리는 것 없음"
    print(f"{key} {name}: J1 {turns[0]:+.0f}/{turns[1]:+.0f}도, 신장률 최대 {worst:.0%}, 홈->거치->체결->홈 관절 이동 {total:.0f}도, {note}")
    ax.text(*label, f"{key}  신장률 {worst:.0%}\n한 바퀴 {total:.0f}도\n" + note.replace(", ", "\n"), ha="center", va="center", fontsize=10, weight="bold", color="#b71c1c")
ax.legend(
    handles=[Patch(color="#90caf9", alpha=0.5, label="로터를 집고 놓을 때 팔이 지나는 범위"), Patch(color="#a5d6a7", alpha=0.5, label="빈 상자를 옮길 때 지나는 범위"), Patch(color="#ffe082", alpha=0.5, label="팔레트가 드나드는 길(도어 폭)"), Patch(color="#bdbdbd", label="J1 한계"), Patch(color="#e53935", alpha=0.6, label=f"거치대 후보: 슬롯 둘, 간격 {PITCH} m")],
    loc="lower right", fontsize=9, title="점선 = 신장률 90% (결합면 높이 0.6 m), 별 = 홈", title_fontsize=9,
)
ax.set_xlim(FENCE_X[0] - 0.1, FENCE_X[1] + 0.1)
ax.set_ylim(-FENCE_Y - 0.1, FENCE_Y + 0.1)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("셀 배치안: 빈 상자 팔레트와 툴 거치대 후보\n한 바퀴 = 홈 → 로터 그리퍼 거치 → 상자 그리퍼 체결 → 홈에서 가장 많이 도는 관절의 합", fontsize=12)
fig.savefig(ROOT / "previews/15_stand_spots.png", bbox_inches="tight")
print("previews/15_stand_spots.png")
