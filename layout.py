"""치수, 배치, 그리고 시뮬레이터 없이 할 수 있는 계산 (m, rad, kg). `python layout.py`가 자체 검사다.

월드: 로봇 J1 축이 원점이고 바닥이 z=0, +X가 팔레트 쪽.
상자 좌표: 원점은 상자 밑면의 가운데, X가 긴 변, Z가 위.
툴 좌표: 원점은 핀 끝, +X가 핀이 뻗는 방향(접근 방향), ±Y가 조가 벌어지는 방향.
로터의 윗면 좌표: 원점은 보이는 면의 구멍 가운데, +Z가 면 밖, +X가 육각 구멍의 한 변을 향한다(60도마다 같다).
"""

from pathlib import Path

import numpy as np

from kinematics import Chain, frame, pose, rot

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
ROTOR_STL = Path.home() / "my_lite6_lab/binpick_stl/gear_part.stl"  # mm, 원점은 밑면 가운데
CRATE_STL = Path.home() / "lite6_project/assets/yellow_crate.stl"  # mm, 원점은 밑면 가운데
GRIPPER_PARTS = Path.home() / "Downloads/01_rotor_gripper/parts"  # mm, +Z가 핀 방향, 조는 ±X로 벌어진다
ROBOT = "m20_25_18d"  # M-20iD/25
ROBOT_URDF = Path.home() / f"화낙로봇/fanuc_robots_urdf/m20/{ROBOT}/{ROBOT}.urdf"
# 과제 STL(mm, Y가 위): 이름 -> (파일, 과제 표의 크기 mm)
PROPS = {
    "pallet": (ROOT / "pallet.stl", (1100, 1100, 120)),
    "robot_base": (ROOT / "robot_base.stl", (600, 600, 410)),
    "fence": (ROOT / "safety_fence.stl", (75, 1025, 2100)),
    "door": (ROOT / "safety_fance_door.stl", (162.59, 1025, 2150)),
}

# ── 로터 (make_gear_part.py의 실측값) ──
ROTOR_R, ROTOR_T, HEX_FLATS, ROTOR_MASS = 0.019, 0.014, 0.0124, 0.081
PITCH = 0.039  # 한 층에서 이웃한 로터 중심 사이

# ── 상자 (yellow_crate.stl을 잰 값) ──
CRATE_SIZE = (0.380, 0.240, 0.105)
CRATE_INNER = (0.355, 0.2272)  # 안쪽 바닥. 벽이 위로 갈수록 조금 벌어지므로 가장 좁은 곳이다
CRATE_FLOOR = 0.0115  # 바닥 윗면의 높이

# ── 셀 ──
BASE = pose((0, 0, 0.41))  # 로봇 베이스(받침대 윗면)
PALLET, PALLET_SIZE = (1.05, 0.0), (1.1, 1.1, 0.12)
# 집은 로터를 놓는 빈 상자(가정: 실제로 놓는 곳은 미확인). 빈 상자 팔레트가 -y를 차지해서 +y에 둔다(tools/stand_spots.py)
DROP = pose((0.0, 0.85, PALLET_SIZE[2]))
FENCE_X, FENCE_Y, PANEL = (-1.0, 2.075), 2.05, 1.025  # 펜스가 두르는 범위와 패널 한 장의 폭
# 상자(2026-12-08 사용자): 한 단 2 x 3을 여러 단으로 쌓는다. 번호는 위에서 볼 때 시계방향(123 / 654): 로봇에서 볼 때 먼 줄의 왼쪽부터 1 2 3, 가까운 줄로 돌아와 4 5 6
STACK = [pose((x, y, PALLET_SIZE[2])) for x, ys in ((1.245, (0.25, 0.0, -0.25)), (0.855, (-0.25, 0.0, 0.25))) for y in ys]
# 빈 상자 팔레트 = 들어오는 팔레트를 J1 둘레로 오른쪽 90도 돌린 자리(놓는 상자 쪽). 그대로면 두 팔레트(1.1 m)의 모서리가 50 mm 겹쳐서 0.10 뒤(-x)로 민다
TO_EMPTY = pose((-0.10, 0, 0)) @ pose((0, 0, 0), rot((0, 0, 1), -np.pi / 2))
# 툴 거치대: 자리 E(놓는 상자 뒤, 2026-12-11 사용자 동의). 툴을 아래로 매단 슬롯 두 개를 로봇에서 같은 거리에 나란히 두고, 위에서 곧게 내려 건다(방식은 가정)
STAND, STAND_PITCH = (-0.62, 0.75), 0.30  # 두 슬롯의 가운데, 슬롯 간격(상자 그리퍼 폭 0.18 + 여유)
STAND_HEIGHT, STAND_LIFT = 0.60, 0.22  # 결합면의 바닥에서의 높이, 곧게 오르내리는 거리(매달린 툴 182 mm가 거치대 위로 다 빠질 때까지)
SPLIT = 0.263  # 로봇 플랜지에서 MS|TP 결합면까지(브라켓 5 + 익스텐션 200 + MS 58). 툴을 내려놓은 손목은 이 길이의 툴로 계산한다

# ── 엔드이펙터 ──
TCP = 0.445  # 로봇 플랜지 면에서 핀 끝까지
# 그리퍼 CAD 좌표 -> 플랜지 좌표(+X가 툴 방향). 가정: 조가 벌어지는 방향(CAD의 X)이 플랜지의 Y가 되게 달았다
GRIPPER = pose((0.005, 0, 0), ((0, 0, 1), (1, 0, 0), (0, 1, 0)))
STROKE, GRIP_FORCE = 0.006, 20.0  # 가정: AF316L-20의 조 하나당 스트로크와 파지력(미확인)
INSERT = 0.010  # 핀을 윗면 아래로 넣는 깊이. 핀(20mm)이 로터(14mm)보다 길어서 다 넣으면 아래 로터를 찍거나 꿴다
GRASP = HEX_FLATS / 2 - 0.0035  # 조 하나가 이만큼 벌어지면 핀의 변(중심에서 3.5mm)이 구멍의 변에 닿는다
# 핀 끝에서 위로 가며 넓어지는 그리퍼의 단면: (핀 끝에서의 높이, 조 방향 반폭, 그 직각 방향 반폭). 손끝 몸통, 조, 본체
ENVELOPE = ((0.020, 0.024, 0.008), (0.060, 0.0315, 0.006), (0.0795, 0.033, 0.015))
LEANS = np.radians((6, 12, 18))  # 벽에 걸리는 자리에서 툴을 벽 반대쪽으로 기울여 보는 각들(작은 것부터). 조는 핀 끝 위 60mm라 6도에 5.7mm씩 비킨다
HALF_TURN = pose((0, 0, 0), rot((1, 0, 0), np.pi))  # 툴 축 둘레로 반 바퀴. 조 두 개는 대칭이라 돌려 잡아도 같다
HOME = frame((0, 0, -1), (0, 1, 0), (0.75, 0.0, 0.95))
TOOLS = {"rotor": TCP, "crate": 0.442}  # 툴 이름 -> 로봇 플랜지에서 툴 끝까지. 거치대의 슬롯 0이 로터 그리퍼, 1이 상자 그리퍼다
# 상자 그리퍼(AF30A-50 + 훅/패널 핑거, 열림 자세). 로봇에 단 전체 조립체의 CAD 좌표가 로터 그리퍼와 같아서 GRIPPER를 그대로 쓴다
# 툴 좌표로는 +X가 핑거 방향, 두 핑거가 ±Z로 벌어지고(-Z가 훅, +Z가 패널), 카메라 다리가 +Y다
CRATE_TOOL = Path.home() / "Downloads/00_crate_full_assembly_TC_ext200_cam5_v1_open.stl"  # mm
CRATE_TCP = TOOLS["crate"]  # 로봇 플랜지 면에서 핑거 끝까지
BITE = 0.0095  # 열린 두 핑거 사이의 한가운데가 툴 축에서 +Z로 벗어난 거리(안쪽 면이 훅 -6.5, 패널 +25.5 mm)
GRAB = 0.060  # 핑거를 벽 윗면 아래로 넣는 깊이. 날 길이 68 mm보다 깊으면 핑거 몸통이 벽에 닿는다

# ── 카메라: Zivid 2+ M60 (시야 570 x 460 mm @ 600 mm, 2448 x 2048, 권장 거리 0.3~1.1 m). 시뮬에서는 절반 해상도로 찍는다 ──
EYE_SIZE = (1224, 1024)
EYE_F = EYE_SIZE[0] / 2 / (0.285 / 0.600)  # 초점거리(화소)
# 화소 번호는 0부터 세고 화소의 가운데가 그 번호다. 그래서 주점은 (W - 1) / 2다. W / 2로 두면 반 화소(0.65m에서 0.25mm)씩 밀린다
EYE_K = np.array(((EYE_F, 0, (EYE_SIZE[0] - 1) / 2), (0, EYE_F, (EYE_SIZE[1] - 1) / 2), (0, 0, 1.0)))
EYE_BASELINE = 0.11  # 가정: 프로젝터와 카메라 사이(화면 가로 방향). 실물 값으로 바꾼다
SCAN = 0.65  # 스캔할 때 카메라에서 상자 바닥까지
# 카메라 광학 좌표(x 오른쪽, y 아래, z 앞) -> 툴 좌표. 가정: 브라켓 다리 바깥(조 방향으로 0.15)에서 툴 방향을 본다.
# 화면의 좁은 쪽(y)이 툴을 향하게 달아야 길이 445mm인 툴이 화면에 걸리지 않는다(세로 반화각 21도 < 툴 끝까지 24도).
TOOL_TO_EYE = pose((0.105 - TCP, 0.15, 0), np.column_stack(((0, 0, 1), (0, -1, 0), (1, 0, 0))))

# IK가 머무는 관절 범위와 시드(J2~J6). ~/화낙로봇/arm.py에서 검증된 값: 팔꿈치가 아래로 꺾이거나 손목이 뒤집힌 해로 넘어가지 않는다
IK_RANGE = ((-3.0, 3.0), (-1.3, 1.5), (-2.6, 1.3), (-2.2, 2.2), (-2.3, 1.6), (-3.9, 3.9))
IK_SEEDS = ((0.2, -0.5, 0.0, -0.87, 0.0), (-0.2, -0.9, 0.0, 0.7, 0.0))


def chain(tcp=TCP):
    """tcp는 로봇 플랜지 면에서 툴 끝까지: 로터 그리퍼는 TCP, 상자 그리퍼는 CRATE_TCP."""
    out = Chain(ROBOT_URDF, "base_link", "flange", tool=pose((tcp, 0, 0)))
    out.lower, out.upper = np.array(IK_RANGE).T
    return out


def solve(arm, target, near=None):
    """로봇 베이스 기준 target이 되는 관절각. 시드마다 풀어 near(지금 자세)에서 가장 적게 움직이는 해를 고른다. 없으면 None."""
    aim = np.arctan2(target[1, 3], target[0, 3])
    seeds = [(aim, *seed) for seed in IK_SEEDS] + ([] if near is None else [near])
    found = [q for q in (arm.ik(target, seed) for seed in seeds) if q is not None]
    if not found:
        return None
    return found[0] if near is None else min(found, key=lambda q: np.abs(q - near).max())


def back(target, distance):
    """target에서 툴 축을 따라 distance만큼 물러난 자세."""
    return target @ pose((-distance, 0, 0))


def scan(crate):
    """상자를 스캔하는 (툴 자세, 카메라 자세). 카메라가 상자 가운데 위에서 내려다보고, 화면 가로가 상자의 긴 변이다.

    카메라는 툴 축 옆에 달려 있다. 툴이 로봇 정면(y=0)에 가까운 쪽에 오게 화면을 반 바퀴 돌려 잡는다.
    """
    s = 1.0 if crate[1, 3] >= 0 else -1.0
    eye = crate @ pose((0, 0, CRATE_FLOOR + SCAN), np.column_stack(((s, 0, 0), (0, -s, 0), (0, 0, -1))))
    return eye @ np.linalg.inv(TOOL_TO_EYE), eye


def hold(crate, center):
    """상자 그리퍼로 crate(월드 4x4)를 드는 툴 자세(핑거 끝 기준). center는 그 상자가 놓인 팔레트의 가운데 (x, y).

    바깥을 향한 짧은 벽을 위에서 문다. 안쪽 벽은 이웃 상자와의 틈(10 mm)에 핑거가 들어가지 않는다(tools/stack_clear.py).
    가정: 얇은 패널이 벽 바깥에, 훅이 상자 안에 온다(어느 쪽이 바깥인지는 그리퍼 설계 확인 전).
    """
    out = np.sign((crate[:2, 3] - center) @ crate[:2, 0]) * crate[:3, 0]
    wall = crate[:3, 3] + out * (CRATE_SIZE[0] + CRATE_INNER[0]) / 4 + (0, 0, CRATE_SIZE[2] - GRAB)  # 벽 두께의 가운데
    return frame((0, 0, -1), np.cross(out, (0, 0, -1)), wall - BITE * out)


def seat(tool, tcp, center=STAND):
    """거치대에서 tool("rotor" 또는 "crate")의 슬롯에 결합면을 맞춘 자세(월드, 툴 끝 기준). tcp는 지금 손목에 달린 툴의 길이(빈 손목이면 SPLIT), center는 두 슬롯의 가운데."""
    center = np.array(center)
    side = np.array((-center[1], center[0])) / np.linalg.norm(center)  # 로봇에서 볼 때 옆 방향
    x, y = center + (list(TOOLS).index(tool) - 0.5) * STAND_PITCH * side
    return frame((0, 0, -1), (0, 1, 0), (x, y, STAND_HEIGHT - (tcp - SPLIT)))


def grasp(top, angle, lean=0.0):
    """로터의 윗면 좌표 top에서, 조를 윗면 X축에서 angle만큼 돌린 방향으로 벌리는 툴 자세.

    lean을 주면 툴의 윗부분을 조 방향(angle 쪽)으로 그만큼 기울인다. 구멍에 들어간 핀의 가운데를 중심으로 기울여서 핀은 구멍 가운데에 남는다.
    """
    jaw = top[:3, 0] * np.cos(angle) + top[:3, 1] * np.sin(angle)
    middle = pose((-INSERT / 2, 0, 0))
    return frame(-top[:3, 2], jaw, top[:3, 3] - INSERT * top[:3, 2]) @ middle @ pose((0, 0, 0), rot((0, 0, 1), -lean)) @ np.linalg.inv(middle)


def jaw_clear(xy, angle, top, margin=0.002, lean=0.0):
    """상자 좌표 xy에 있고 윗면 높이가 top인 로터를, 조를 상자 X축에서 angle만큼 돌려 집을 때 그리퍼가 벽에 닿지 않는가.

    조 밑면은 핀 끝에서 60mm 위인데 상자 깊이는 93.5mm다. 아래층에서는 조까지 상자 안으로 들어가므로 벽 옆에서는 방향을 가려야 한다.
    lean은 grasp()의 것과 같다: 툴을 기울이면 높은 단면일수록 조 방향으로 많이 비킨다.
    """
    c, s = abs(np.cos(angle)), abs(np.sin(angle))
    for height, along, across in ENVELOPE:
        along += GRASP
        if top - INSERT + height - along * abs(np.sin(lean)) < CRATE_SIZE[2]:  # 이 단면이 상자 테두리 아래로 내려간다(기울이면 한쪽 끝이 처진다)
            reach = np.array((along * c + across * s, along * s + across * c))  # 돌아간 사각형의 x, y 반폭
            aside = (height - INSERT / 2) * np.sin(lean) * np.array((np.cos(angle), np.sin(angle)))
            if np.any(np.abs(xy + aside) + reach > np.array(CRATE_INNER) / 2 - margin):
                return False
    return True


def top_of(rotor):
    """로터 자세(원점은 밑면 가운데) -> 지금 위를 보는 면의 윗면 좌표. 뒤집혀 있으면 밑면이 윗면이다."""
    return rotor @ (pose((0, 0, ROTOR_T)) if rotor[2, 2] >= 0 else HALF_TURN)


def nest(layers, rng):
    """상자 좌표에서 로터들의 (x, y, z, yaw) (N x 4, z는 밑면). 실물 사진처럼 구멍이 위를 보게 층층이 놓는다.

    한 층은 육각 격자 51개(9개, 8개가 번갈아 6줄)다. 층마다 통째로 조금 밀고 하나씩 조금 흩뜨려서 위아래 구멍이 어긋난다.
    """
    grid = np.array([((i - (8 - j % 2) / 2) * PITCH, (j - 2.5) * PITCH * np.sqrt(0.75)) for j in range(6) for i in range(9 - j % 2)])
    slack = np.array(CRATE_INNER) / 2 - np.abs(grid).max(axis=0) - ROTOR_R - 0.0008
    out = []
    for k in range(layers):
        xy = grid + rng.uniform(-slack, slack) + rng.uniform(-0.0004, 0.0004, grid.shape)
        z = CRATE_FLOOR + 0.0005 + k * (ROTOR_T + 0.0005)  # 0.5mm씩 띄워 놓고 물리로 가라앉힌다
        out.append(np.column_stack((xy, np.full(len(grid), z), rng.uniform(0, 2 * np.pi, len(grid)))))
    return np.concatenate(out)


def fence():
    """(종류, x, y, yaw) 14개: 펜스 12장과 도어 2장. 패널은 yaw 0일 때 폭이 Y 방향이다.

    도어 한 장(1025mm)으로는 팔레트(1100mm)가 못 들어와서 +X 면 가운데에 두 장을 나란히 둔다.
    """
    xs = [FENCE_X[0] + PANEL * (i + 0.5) for i in range(3)]
    ys = [-FENCE_Y + PANEL * (j + 0.5) for j in range(4)]
    out = [("fence", x, side * FENCE_Y, np.pi / 2) for x in xs for side in (-1, 1)]
    out += [("fence", FENCE_X[0], y, 0.0) for y in ys]
    return out + [("door" if abs(y) < PANEL else "fence", FENCE_X[1], y, 0.0) for y in ys]


if __name__ == "__main__":
    gaps = [np.abs(a[:2, 3] - b[:2, 3]) - CRATE_SIZE[:2] for i, a in enumerate(STACK) for b in STACK[:i]]
    assert all(gap.max() >= 0 for gap in gaps), "상자가 겹친다"

    empty = (TO_EMPTY @ pose((*PALLET, 0)))[:2, 3]  # 쌓는 배열: 두 팔레트가 겹치지 않고, 상자가 팔레트 안에 있고, 무는 자리가 바깥 짧은 벽 위다
    assert (np.abs(empty - PALLET) >= PALLET_SIZE[:2]).any(), "두 팔레트가 겹친다"
    for crate in STACK:
        assert np.all(np.abs(crate[:2, 3] - PALLET) + np.array(CRATE_SIZE[:2]) / 2 <= np.array(PALLET_SIZE[:2]) / 2), crate[:2, 3]
        for box, center in ((crate, PALLET), (TO_EMPTY @ crate, empty)):
            bite = np.linalg.inv(box) @ hold(box, center) @ (0, 0, BITE, 1)  # 두 핑거 사이의 한가운데(상자 좌표)
            assert CRATE_INNER[0] / 2 < abs(bite[0]) < CRATE_SIZE[0] / 2 and abs(bite[1]) < 1e-9 and np.isclose(bite[2], CRATE_SIZE[2] - GRAB), bite
            assert np.linalg.norm((box @ bite)[:2] - center) > np.linalg.norm(box[:2, 3] - center), "무는 벽이 팔레트 안쪽을 향한다"

    panels = fence()  # 펜스가 빈틈없이 닫혀 있다
    for fixed, lo, hi, yaw in ((-FENCE_Y, *FENCE_X, np.pi / 2), (FENCE_Y, *FENCE_X, np.pi / 2), (FENCE_X[0], -FENCE_Y, FENCE_Y, 0.0), (FENCE_X[1], -FENCE_Y, FENCE_Y, 0.0)):
        along = sorted((x if yaw else y) for _, x, y, a in panels if a == yaw and np.isclose(y if yaw else x, fixed))
        assert np.isclose(along[0] - PANEL / 2, lo) and np.isclose(along[-1] + PANEL / 2, hi) and np.allclose(np.diff(along), PANEL), (fixed, along)
    assert [kind for kind, *_ in panels].count("door") == 2 and 2 * PANEL >= PALLET_SIZE[1]

    rotors = nest(3, np.random.default_rng(0))  # 로터가 상자 안에 있고 같은 층에서 겹치지 않는다
    assert len(rotors) == 153 and np.all(np.abs(rotors[:, :2]) + ROTOR_R < np.array(CRATE_INNER) / 2)
    layer = rotors[:51, :2]
    apart = np.linalg.norm(layer[:, None] - layer[None], axis=2) + np.eye(51)
    assert apart.min() > 2 * ROTOR_R, f"로터가 겹친다: {apart.min() * 1000:.2f} mm"

    floor_top = CRATE_FLOOR + ROTOR_T  # 벽 간섭 규칙: 가운데는 어느 방향이나, 벽 옆은 벽과 나란할 때만, 모서리는 어느 방향도 안 된다
    wall, corner = (0.0, CRATE_INNER[1] / 2 - ROTOR_R), (CRATE_INNER[0] / 2 - ROTOR_R, CRATE_INNER[1] / 2 - ROTOR_R)
    assert all(jaw_clear((0, 0), a, floor_top) for a in np.radians((0, 60, 120)))
    assert jaw_clear(wall, 0.0, floor_top) and not jaw_clear(wall, np.pi / 2, floor_top)
    assert not any(jaw_clear(corner, a, floor_top) for a in np.radians(range(0, 180, 5)))
    assert jaw_clear(corner, 0.0, CRATE_SIZE[2])  # 테두리 높이까지 쌓인 층은 그리퍼가 상자 위에 있다
    # 기울이기: 격자 그대로의 모서리(짧은 벽에서 21.5, 긴 벽에서 29.2mm)는 조를 짧은 벽과 나란히 두고 긴 벽 반대쪽으로 12도 기울이면 들어간다.
    # 6도로는 모자라고, 벽 쪽으로 기울이면 안 된다
    nominal = (4 * PITCH, 2.5 * PITCH * np.sqrt(0.75))
    assert jaw_clear(nominal, -np.pi / 2, floor_top, lean=LEANS[1]) and not jaw_clear(nominal, -np.pi / 2, floor_top, lean=LEANS[0])
    assert not jaw_clear(nominal, np.pi / 2, floor_top, lean=LEANS[1])
    # 두 벽에 다 붙은 모서리는 기울여도 안 된다: 손끝 몸통(핀 끝 위 20mm, 반폭 24mm)이 로터 반지름(19mm)보다 넓다
    assert not any(jaw_clear(corner, a, floor_top, lean=LEANS[-1]) for a in np.radians(range(0, 360, 5)))
    leaned = grasp(pose((0, 0, floor_top)), -np.pi / 2, LEANS[-1])  # 핀 가운데는 구멍 축 위에 남고, 툴 윗부분은 -y 쪽으로 간다
    assert np.allclose((leaned @ (-INSERT / 2, 0, 0, 1))[:3], (0, 0, floor_top - INSERT / 2)) and (leaned @ (-0.06, 0, 0, 1))[1] < -0.015
    assert np.allclose(grasp(pose((0, 0, floor_top)), 0.3), grasp(pose((0, 0, floor_top)), 0.3, 0.0))

    # 스캔, 집기(상자마다 5곳 x 조 방향 3가지, 맨 아래층), 놓기 자세에 전부 닿고, 팔을 90% 넘게 뻗지 않는다
    arm, to_base = chain(), np.linalg.inv(BASE)
    shoulder, wrist = arm.upto("J2_link"), arm.upto("J5_link")
    stretch = lambda q: np.linalg.norm(wrist.fk(q)[:3, 3] - shoulder.fk(q)[:3, 3]) / (0.84 + np.hypot(0.215, 0.89))  # noqa: E731
    spots = [(0, 0)] + [(sx * corner[0], sy * corner[1]) for sx in (-1, 1) for sy in (-1, 1)]
    lift = CRATE_SIZE[2] + 0.05 - (floor_top - INSERT)  # 핀 끝이 테두리 위 50mm로 올라올 때까지
    most, count = 0.0, 0
    for n, crate in enumerate(STACK):
        q = solve(arm, to_base @ scan(crate)[0])
        assert q is not None, f"상자 {n}: 스캔 자세에 닿지 못한다"
        most, count = max(most, stretch(q)), count + 1
        for x, y in spots:
            for angle in np.radians((0, 60, 120)):
                target = to_base @ grasp(crate @ pose((x, y, floor_top)), angle)
                ways = [(q, option) for option in (target, target @ HALF_TURN) if (q := solve(arm, back(option, lift))) is not None]
                paths = [path for q, option in ways if (path := arm.line(q, option)) is not None]
                assert paths, f"상자 {n} ({x:.3f}, {y:.3f}) 방향 {np.degrees(angle):.0f}도: 닿지 못하거나 곧게 내려갈 수 없다"
                most, count = max(most, *(stretch(q) for q in paths[0])), count + 1
    place = frame((0, 0, -1), (0, 1, 0), DROP[:3, 3] + (0, 0, CRATE_SIZE[2] + 0.05))
    for name, target in (("놓는 자리", place), ("대기 자세", HOME)):
        q = solve(arm, to_base @ target)
        assert q is not None, f"{name}에 닿지 못한다"
        most, count = max(most, stretch(q)), count + 1
    for tool in TOOLS:  # 거치대: 어느 툴을 달았든(빈 손목 포함) 슬롯에 곧게 내려 결합면을 맞출 수 있다
        for tcp in (TOOLS[tool], SPLIT):
            fitted = chain(tcp)
            q = solve(fitted, to_base @ back(seat(tool, tcp), STAND_LIFT))
            path = fitted.line(q, to_base @ seat(tool, tcp)) if q is not None else None
            assert path is not None, f"거치대 {tool} 슬롯에 곧게 내려가지 못한다(툴 길이 {tcp})"
            most, count = max(most, *(stretch(q) for q in path)), count + 1
    assert np.abs(seat("rotor", SPLIT)[:2, 3] - (TO_EMPTY @ pose((*PALLET, 0)))[:2, 3]).max() > PALLET_SIZE[0] / 2 + 0.125, "거치대가 빈 상자 팔레트 위다"
    assert most < 0.9, f"팔을 너무 뻗는다: {most:.1%}"
    eye = scan(STACK[0])[1]
    view = 2 * (SCAN - CRATE_SIZE[2] + CRATE_FLOOR) * np.array((EYE_SIZE[0], EYE_SIZE[1])) / 2 / EYE_F  # 상자 테두리 높이에서 보이는 범위
    assert np.all(view > np.array(CRATE_SIZE[:2]) + 0.02), f"상자가 화면에 다 안 들어온다: {view}"
    print(f"layout 통과: 상자 {len(STACK)}개, 펜스 {len(panels)}장, 한 층 51개, 자세 {count}개 모두 도달(팔 신장률 최대 {most:.1%}), 카메라 높이 {eye[2, 3]:.3f} m, 테두리 높이 시야 {view[0] * 1000:.0f} x {view[1] * 1000:.0f} mm")
