"""작업 시간 모델: sim.py의 동작 순서를 arm.py의 시간 식으로 쌓아, 한 팔레트(6단 x 6상자 x 로터 153개)를 비우는 시간을 공정 안마다 센다.

Isaac Sim 없이 돈다(몇 분). sim.py로 다 돌리기 어려운 것을 견준다: 팔레트 전체, 로터를 놓는 상자의 자리, 툴 거치대의 자리.
물리(놓침, 막힘, 이웃 교란)는 없다. 공정 안마다의 성공률은 sim.py의 실험에서 본다.
역기구학은 견본 로터마다 한 번만 풀어 명령 목록으로 적어 두고, 공정 안(속도, 한 번 찍고 몇 개)마다 시간만 다시 센다.
보정: 명령마다 도착 판정(arm.py의 SETTLE)까지 기다리는 시간을 sim.py가 남긴 events.csv의 실측에 맞춘다.
sim.py의 picking(), moving(), change()와 같은 순서를 옮겨 적었다. 그쪽을 바꾸면 여기도 바꾼다.

실행: ~/isaacsim62_env/bin/python tools/worktime.py logs/e1_events.csv logs/e2_base_events.csv
    첫 파일로 이동 시간을 보정하고, 둘째 파일(꽉 찬 상자를 찍은 실행)에서 비전 계산 시간을 가져온다. 찾는 로터가 많을수록 계산이 길다(2개 0.29 s, 51개 1.7 s)
결과: 터미널 표, previews/18_worktime.png
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm import joint_time, line_time  # noqa: E402
from layout import BASE, CRATE_SIZE, DROP, FENCE_X, FENCE_Y, GRAB, HALF_TURN, INSERT, LEANS, PALLET, PALLET_SIZE, ROOT, ROTOR_T, SPLIT, STACK, STAND, STAND_LIFT, TCP, TO_EMPTY, TOOLS, back, chain, frame, grasp, hold, jaw_clear, nest, pose, rot, scan, seat, solve  # noqa: E402

# sim.py와 같은 값
LIFT, CAPTURE, LOCK = 0.10, 0.5, 0.5
MARGIN, GAP, SLOW, SPEED, CREEP = 0.05, 0.003, 0.05, 0.5, 0.1
GRIP, RELEASE = 0.25, 0.2  # 조를 벌려 쥐는 시간, 닫아 놓는 시간(arm.py의 FINGER_SPEED 20 mm/s로 2.6~3.5 mm, 멈춤 판정 6프레임 포함)
LEVELS, LAYERS, SAMPLE = 6, 3, 3  # 한 팔레트 6단, 상자마다 로터 3층, 층마다 견본 로터 수
TALL, TO_BASE = CRATE_SIZE[2], np.linalg.inv(BASE)
RELEASE_AT = DROP[2, 3] + TALL + 0.06  # 로터를 놓는 핀 끝 높이(sim.py와 같다). 놓는 상자 자리 지도의 칸들도 높이는 DROP과 같다
EMPTY = (TO_EMPTY @ pose((*PALLET, 0)))[:2, 3]
CHAINS = {tcp: chain(tcp) for tcp in (TCP, TOOLS["crate"], SPLIT)}
SPOTS = {"A": (0.85, 0.85), "D": (0.85, -0.85), "E": STAND}  # 거치대 후보(tools/stand_spots.py). E가 지금 자리
rng = np.random.default_rng(0)


class Robot:
    """명령만 적어 두는 팔(arm.py의 Arm과 같은 동작). 시간은 공정 안마다 cost()로 센다."""

    def __init__(self, q, tcp=TCP):
        self.q, self.chain, self.holding, self.log = np.array(q, float), CHAINS[tcp], False, []

    def reach(self, target, speed=0.9):
        q = solve(self.chain, TO_BASE @ target, self.q)
        assert q is not None, f"{np.round(target[:3, 3], 3)}에 닿지 못한다"
        self.log.append(("joint", self.chain, np.array((self.q, q)), speed, self.holding))
        self.q = q

    def movel(self, target, speed):
        """speed: m/s, 또는 공정 안이 정하는 이름("approach", "insert", "out")."""
        path = self.chain.line(self.q, TO_BASE @ target)
        assert path is not None, f"{np.round(target[:3, 3], 3)}까지 직선으로 가지 못한다"
        self.log.append(("line", self.chain, path, speed, self.holding))
        self.q = path[-1]

    def wait(self, seconds):
        """seconds: 초, 또는 공정 안이 정하는 이름("capture", "vision")."""
        self.log.append(("wait", None, None, seconds, self.holding))


def cost(log, plan, settle):
    """적어 둔 명령들의 시간(s). plan: 공정 안(carry, approach, insert, out, capture, vision), settle: 이동 명령마다 도착 판정까지 기다리는 시간."""
    total = 0.0
    for kind, fitted, path, value, holding in log:
        value = plan[value] if isinstance(value, str) else value
        if kind == "joint":
            total += joint_time(fitted, path[0], path[1], min(value, plan["carry"]) if holding else value) + settle
        elif kind == "line":
            total += line_time(fitted, path, value) + settle
        else:
            total += value
    return total


def down(xyz):
    return frame((0, 0, -1), (0, 1, 0), xyz)


def drop_spot(crate, drop):
    """놓을 때의 핀 끝(sim.py와 같다): 집는 상자와 놓는 상자 중 높은 테두리보다 60mm 위."""
    return drop[:3, 3] + (0, 0, max(crate[2, 3] - drop[2, 3], 0) + CRATE_SIZE[2] + 0.06)


def aim(robot, top, crate):
    """sim.py의 choose()와 arm.prefer(): 벽에 안 걸리는 첫 조 방향에서, 반 바퀴 돌린 것과 둘 중 덜 움직이는 툴 자세. 집을 수 없으면 (None, 0)."""
    local = np.linalg.inv(crate) @ top
    yaw = np.arctan2(local[1, 0], local[0, 0])
    ways = [(yaw + k * np.pi / 3, 0.0) for k in range(3)] + [(0.0, 0.0), (np.pi / 2, 0.0)] + [(angle, lean) for lean in LEANS for angle in np.radians((0, 90, 180, 270))]
    clearance = LIFT + CRATE_SIZE[2] - (local[2, 3] - INSERT)
    for angle, lean in ways:
        if jaw_clear(local[:2, 3], angle, local[2, 3], lean=lean):
            options = [(np.abs(q - robot.q).max(), k) for k, option in enumerate((grasp(top, angle - yaw, lean), grasp(top, angle - yaw, lean) @ HALF_TURN)) if (q := solve(robot.chain, TO_BASE @ back(option, clearance), robot.q)) is not None]
            if options:
                return grasp(top, angle - yaw, lean) @ (HALF_TURN if min(options)[1] else np.eye(4)), lean
    return None, 0.0


def pick(robot, crate, top, drop_at, scanned, scan_out=False):
    """로터 하나(sim.py의 picking() 한 바퀴): (찍고) 집어 놓는다. 들어 올린 뒤의 관절각을 돌려준다. 집을 방법이 없으면 None.

    scan_out: 들고 나오는 길에 스캔 자세에 서서 다음 것을 찍는다. 비전은 놓으러 가는 동안 계산한다고 보고 넣지 않는다.
    """
    if scanned:
        robot.reach(scan(crate)[0])
        robot.wait("capture")
        robot.wait("vision")
    target, lean = aim(robot, top, crate)
    if target is None:
        return None
    lift = LIFT + CRATE_SIZE[2] - (np.linalg.inv(crate) @ target)[2, 3]
    robot.reach(back(target, lift))
    robot.movel(back(target, 0.03), "approach")
    robot.movel(target, "insert")
    robot.wait(GRIP)
    robot.holding = True
    robot.movel(pose((0, 0, lift)) @ target if lean else back(target, lift), "out")
    lifted = robot.q
    if scan_out:
        robot.reach(scan(crate)[0])
        robot.wait("capture")
    robot.reach(down(drop_at))
    deep = drop_at[2] - RELEASE_AT > 0.01  # sim.py와 같다: 위 단에서 집었으면 놓는 상자 테두리 60mm 위까지 내려가 놓고 다시 올라온다
    if deep:
        robot.reach(down((*drop_at[:2], RELEASE_AT)))
    robot.holding = False
    robot.wait(RELEASE + 0.4)
    if deep:
        robot.reach(down(drop_at))
    return lifted


def lower(robot, target):
    robot.movel(pose((0, 0, SLOW)) @ target, SPEED)
    robot.movel(target, CREEP)


def change(robot, now, to, center, over):
    """sim.py의 change(). over: 들어오는 더미의 꼭대기 높이. 거치대에 드나드는 높이보다 높으면 거치대 위 그 높이를 거쳐 드나든다."""
    rise = over + MARGIN - back(seat(now, TOOLS[now], center), STAND_LIFT)[2, 3]
    if rise > 0:
        robot.reach(pose((0, 0, rise)) @ back(seat(now, TOOLS[now], center), STAND_LIFT))
    for tool, before, after in ((now, TOOLS[now], SPLIT), (to, SPLIT, TOOLS[to])):
        robot.reach(back(seat(tool, before, center), STAND_LIFT))
        lower(robot, seat(tool, before, center))
        robot.wait(LOCK)
        robot.chain = CHAINS[after]
        robot.movel(back(seat(tool, after, center), STAND_LIFT), SPEED)
    if rise > 0:
        robot.movel(pose((0, 0, rise)) @ back(seat(to, TOOLS[to], center), STAND_LIFT), SPEED)


def moving(robot, level, levels):
    """sim.py의 moving(): level단의 빈 상자 여섯 개를 빈 상자 팔레트에 옮겨 쌓는다."""
    high = PALLET_SIZE[2] + max(level + 1, levels - level) * TALL + MARGIN + TALL - GRAB
    for slot in range(len(STACK)):
        take = hold(pose((0, 0, level * TALL)) @ STACK[slot], PALLET)
        put = pose((0, 0, GAP)) @ hold(TO_EMPTY @ pose((0, 0, (levels - 1 - level) * TALL)) @ STACK[slot], EMPTY)
        robot.reach(pose((0, 0, high - take[2, 3])) @ take)
        lower(robot, take)
        robot.wait(0.2)
        robot.holding = True
        robot.movel(pose((0, 0, high - take[2, 3])) @ take, SPEED)
        robot.reach(pose((0, 0, high - put[2, 3])) @ put)
        lower(robot, put)
        robot.holding = False
        robot.wait(0.3)
        robot.movel(pose((0, 0, high - put[2, 3])) @ put, SPEED)


def samples(level, drop, layers=LAYERS, only=None):
    """level단의 상자마다 견본 로터를 층마다 SAMPLE개 골라, 로터마다 세 가지 순서의 명령 기록을 만든다: 찍고 집기, 바로 집기, 나오면서 찍기.

    모두 놓는 자리에서 출발한다(앞의 로터를 놓은 자리). only를 주면 그 층(0부터)만 고른다. 돌려주는 것: [(상자 번호, 기록 셋, 들어 올린 관절각, 스캔 관절각)]
    """
    out = []
    for slot, place in enumerate(STACK):
        crate = pose((0, 0, level * TALL)) @ place
        q_scan = solve(CHAINS[TCP], TO_BASE @ scan(crate)[0])
        assert q_scan is not None, f"{level + 1}단 {slot + 1}번: 스캔 자세에 닿지 못한다"
        start = solve(CHAINS[TCP], TO_BASE @ down(drop_spot(crate, drop)), q_scan)
        spots = nest(layers, rng)
        for layer in range(layers) if only is None else [only]:
            for x, y, z, yaw in spots[layer * 51 : (layer + 1) * 51][rng.choice(51, SAMPLE, replace=False)]:
                top = crate @ pose((x, y, z + ROTOR_T), rot((0, 0, 1), yaw))
                logs, lifted = [], None
                for scanned, scan_out in ((True, False), (False, False), (False, True)):
                    robot = Robot(start)
                    lifted = pick(robot, crate, top, drop_spot(crate, drop), scanned, scan_out)
                    logs.append(robot.log)
                if lifted is not None:
                    out.append((slot, logs, lifted, q_scan))
    return out


def per_pick(found, plan, settle):
    """견본 로터들의 한 개당 평균 시간(s)과 그중 찍는 데 든 몫(s). 찍는 몫 = 찍고 집기(또는 나오면서 찍기) - 바로 집기."""
    direct = np.mean([cost(logs[1], plan, settle) for _, logs, *_ in found])
    scanned = np.mean([cost(logs[2] if plan["scan_out"] else logs[0], plan, settle) for _, logs, *_ in found]) - direct
    scanned /= 1 if plan["scan_out"] else plan["batch"]
    return float(direct + scanned), float(scanned)


def swaps(level, levels, center, drop):
    """level단을 다 집은 뒤: 툴 교체 -> 빈 상자 6개 옮기기 -> 툴 교체 -> 다음 단 첫 상자의 스캔 자리. (교체 기록, 옮기기 기록)."""
    last = pose((0, 0, level * TALL)) @ STACK[-1]
    robot = Robot(solve(CHAINS[TCP], TO_BASE @ down(drop_spot(last, drop)), solve(CHAINS[TCP], TO_BASE @ scan(last)[0])))
    change(robot, "rotor", "crate", center, PALLET_SIZE[2] + (level + 1) * TALL)
    first = len(robot.log)
    moving(robot, level, levels)
    moved = len(robot.log)
    change(robot, "crate", "rotor", center, PALLET_SIZE[2] + level * TALL)
    robot.reach(scan(pose((0, 0, max(level - 1, 0) * TALL)) @ STACK[0])[0])
    return robot.log[:first] + robot.log[moved:], robot.log[first:moved]


def measured(path):
    """events.csv -> 종류마다 걸린 시간 목록, 비전 계산 시간의 평균."""
    rows = list(csv.DictReader(open(path)))
    spent = {kind: [float(r["t1_s"]) - float(r["t0_s"]) for r in rows if r["kind"] == kind and (kind != "pick" or r["note"] == "성공")] for kind in ("scan", "pick", "change", "move")}
    vision = [float(r["vision_s"]) for r in rows if r["kind"] == "scan" and float(r["shoot_s"]) > 0]
    shoot = [float(r["shoot_s"]) for r in rows if r["kind"] == "scan" and float(r["shoot_s"]) > 0]
    return spent, float(np.mean(vision)) if vision else 0.5, float(np.mean(shoot)) if shoot else 0.0


def calibrate(path, plan):
    """이동 명령마다 도착 판정까지 기다리는 시간(s)을 path(지금 공정으로 E1처럼 2단, 상자마다 맨 아래층 로터를 돌린 events.csv)의 실측에 맞춘다.

    찍고 집는 기록 = [놓는 자리 -> 스캔 자세, 촬영, 비전, | 스캔 자세 -> 집기 ... 놓고 기다리기]. 앞의 한 이동이 sim.py의 scan, 나머지가 pick이다.
    돌려주는 것: (도착 대기, 실측의 비전 계산 평균, [(종류, 실측, 모델)]).
    """
    spent, vision, shoot = measured(path)
    trial = [item for level in (1, 0) for item in samples(level, DROP, layers=1, only=0)]
    scan_model = np.mean([cost(logs[0][:1], plan, 0.0) + shoot for _, logs, *_ in trial])
    pick_model = np.mean([cost(logs[0][3:], plan, 0.0) for _, logs, *_ in trial])
    pick_moves = np.mean([sum(kind != "wait" for kind, *_ in logs[0][3:]) for _, logs, *_ in trial])  # 2단에서 집으면 놓을 때 두 번 더 움직인다
    # 스캔 실측에는 툴 교체 뒤나 상자를 바꿀 때의 긴 이동이 섞여 있어 가운데값을 쓴다
    settle = (np.median(spent["scan"]) + np.mean(spent["pick"]) - scan_model - pick_model) / (1 + pick_moves)
    change_log, move_log = swaps(1, 2, STAND, DROP)
    checks = [("scan", np.median(spent["scan"]), scan_model + settle), ("pick", np.mean(spent["pick"]), pick_model + settle * pick_moves),
              ("change", np.mean(spent["change"]), cost(change_log, plan, settle) / 2), ("move", np.mean(spent["move"]), cost(move_log, plan, settle) / len(STACK))]
    return float(settle), vision, checks


def two_moves(found, spot, carry, level):
    """놓는 자리 spot에 따라 바뀌는 두 이동의 평균 시간(s): 들어 올린 자세 -> 놓는 자세(들고), 놓는 자세 -> 다음 스캔 자세. 못 닿으면 None."""
    crate = pose((0, 0, level * TALL)) @ STACK[0]
    q = solve(CHAINS[TCP], TO_BASE @ down(drop_spot(crate, spot)), found[0][2])  # 단마다 놓는 높이가 같아서 한 번만 푼다
    if q is None:
        return None
    return float(np.mean([joint_time(CHAINS[TCP], lifted, q, carry) + joint_time(CHAINS[TCP], q, q_scan, 0.9) for _, _, lifted, q_scan in found]))


if __name__ == "__main__":
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False

    # 1) 보정: E1과 같은 조건(2단, 상자마다 맨 아래층의 로터)으로 모델을 돌려, 이동 명령마다의 도착 대기 시간을 실측에 맞춘다
    base = {"carry": 0.5, "approach": 0.3, "insert": 0.05, "out": 0.2, "capture": CAPTURE, "vision": 0.5, "batch": 1, "scan_out": False}
    settle, calibrated_vision, checks = calibrate(sys.argv[1], base) if len(sys.argv) > 1 else (0.05, 0.5, [])
    vision = measured(sys.argv[2])[1] if len(sys.argv) > 2 else calibrated_vision
    print(f"보정: 이동 명령마다 도착 대기 {settle * 1000:.0f} ms. 비전 계산(실측): 보정에 쓴 실행 {calibrated_vision:.2f} s, 아래 계산 {vision:.2f} s")
    for kind, real, guess in checks:
        print(f"  {kind:6s} 실측 {real:6.2f} s   모델 {guess:6.2f} s")

    # 2) 한 팔레트(6단, 상자마다 3층)를 비우는 시간: 공정 안마다
    base["vision"] = vision
    plans = {
        "지금: 집을 때마다 찍기": {},
        "한 번 찍고 3개": {"batch": 3},
        "한 번 찍고 6개": {"batch": 6},
        "나오면서 찍기": {"scan_out": True},
        "들고 옮길 때 관절 속도 0.9": {"carry": 0.9},
        "곧게 오르내리기 빠르게": {"approach": 0.6, "insert": 0.1, "out": 0.5},
        "빠른 동작 모두(0.9 + 오르내리기)": {"carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5},
        "한 번 찍고 3개 + 빠른 동작 모두": {"batch": 3, "carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5},
        "한 번 찍고 6개 + 빠른 동작 모두": {"batch": 6, "carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5},
    }
    found = {level: samples(level, DROP) for level in range(LEVELS)}
    swapped = {level: swaps(level, LEVELS, STAND, DROP) for level in range(LEVELS)}
    rotors = LEVELS * len(STACK) * LAYERS * 51
    rows = []
    for name, tweak in plans.items():
        plan = {**base, **tweak}
        each = [per_pick(found[level], plan, settle) for level in range(LEVELS)]
        rows.append((name, sum(e - s for e, s in each) * rotors / LEVELS, sum(s for _, s in each) * rotors / LEVELS, sum(cost(swapped[level][0], plan, settle) for level in range(LEVELS)), sum(cost(swapped[level][1], plan, settle) for level in range(LEVELS))))
    total0 = sum(rows[0][1:])
    print(f"\n한 팔레트: {LEVELS}단 x {len(STACK)}상자 x 로터 {LAYERS * 51}개 = {rotors}개. 견본 로터 {sum(map(len, found.values()))}개(못 집는 자리는 뺐다)")
    print(f"{'공정 안':26s} {'합계(h)':>7s} {'개당(s)':>7s} {'집기(h)':>7s} {'찍기(h)':>7s} {'툴교체':>7s} {'상자':>7s} {'바뀜':>6s}")
    for name, *parts in rows:
        print(f"{name:26s} {sum(parts) / 3600:7.2f} {sum(parts) / rotors:7.2f} {parts[0] / 3600:7.2f} {parts[1] / 3600:7.2f} {parts[2] / 60:5.1f}분 {parts[3] / 60:5.1f}분 {sum(parts) / total0 - 1:+6.1%}")

    # 3) 로터를 놓는 상자의 자리(3단째 상자에서 집을 때, 집을 때마다 찍기). 자리에 따라 바뀌는 것은 two_moves()의 두 이동뿐이다
    middle = found[2]
    fixed = np.mean([cost(logs[0], base, settle) for _, logs, *_ in middle])
    here = two_moves(middle, DROP, base["carry"], 2)
    xs, ys = np.arange(-0.8, 1.85, 0.1), np.arange(-1.8, 1.85, 0.1)
    grid = np.full((len(ys), len(xs)), np.nan)
    half = np.array(CRATE_SIZE[:2]) / 2 + 0.05  # 놓는 상자의 반폭 + 여유
    keep_out = [(PALLET, PALLET_SIZE[0] / 2), (EMPTY, PALLET_SIZE[0] / 2), ((0, 0), 0.3)] + [(seat(t, SPLIT)[:2, 3], 0.25) for t in TOOLS]  # (가운데, 반폭): 팔레트 둘, 받침대, 거치대 슬롯
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            if any((np.abs(np.array((x, y)) - c) < half + r).all() for c, r in keep_out) or not (FENCE_X[0] + 0.3 < x < FENCE_X[1] - 0.3 and abs(y) < FENCE_Y - 0.3):
                continue
            there = two_moves(middle, pose((x, y, PALLET_SIZE[2])), base["carry"], 2)
            if there is not None:
                grid[i, j] = fixed + there - here
    best = np.unravel_index(np.nanargmin(grid), grid.shape)
    print(f"\n놓는 상자(3단째에서 집을 때): 지금 자리 (0, 0.85)에서 개당 {fixed:.2f} s, 가장 빠른 자리 ({xs[best[1]]:.1f}, {ys[best[0]]:.1f})에서 {np.nanmin(grid):.2f} s")
    for x in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):  # 들어오는 팔레트 옆(+y) 한 줄
        print(f"  ({x:.1f}, 0.8): {grid[np.abs(ys - 0.8).argmin(), np.abs(xs - x).argmin()]:.2f} s")

    # 4) 툴 거치대의 자리: 한 단마다 교체 두 번(다음 단 첫 스캔 자리까지)
    for name, center in SPOTS.items():
        print(f"거치대 {name} {center}: 한 단마다 툴 교체 {cost(swaps(2, LEVELS, center, DROP)[0], base, settle):.1f} s")

    # 그림: 왼쪽 공정 안마다 한 팔레트 시간, 오른쪽 놓는 상자 자리 지도
    figure, (bars, where) = plt.subplots(1, 2, figsize=(18, 8.2), gridspec_kw={"width_ratios": [1.2, 1]})
    colors = ("#1565c0", "#64b5f6", "#ef6c00", "#8d6e63")
    for k, (name, *parts) in enumerate(rows):
        lefts = np.cumsum((0, *parts)) / 3600
        for left, part, color in zip(lefts, parts, colors):
            bars.barh(k, part / 3600, left=left, color=color)
        bars.text(lefts[-1] + 0.05, k, f"{lefts[-1]:.1f}시간, 개당 {sum(parts) / rotors:.1f} s" + (f" ({sum(parts) / total0 - 1:+.0%})" if k else ""), va="center", fontsize=11)
    bars.set_yticks(range(len(rows)), [name for name, *_ in rows], fontsize=11)
    bars.invert_yaxis()
    bars.set_xlim(0, total0 / 3600 * 1.4)
    bars.set_xlabel(f"한 팔레트({LEVELS}단 x {len(STACK)}상자 x 로터 {LAYERS * 51}개 = {rotors}개)를 비우는 시간 (시간)")
    bars.legend([Rectangle((0, 0), 1, 1, color=c) for c in colors], ["집기: 넣고 쥐고 빼고 옮겨 놓기", f"찍기: 스캔 자세로 가기, 촬영 {CAPTURE} s(가정), 비전 계산 {vision:.2f} s(실측)", "툴 교체(단마다 2번)", "빈 상자 옮기기(단마다 6개)"], loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=10)
    bars.set_title("공정 안마다의 작업 시간 (시간 모델. 물리가 없어 성공률은 시뮬 실험으로 따로 본다)", fontsize=12)
    image = where.pcolormesh(xs, ys, grid, cmap="viridis_r", shading="nearest", vmax=np.nanpercentile(grid, 95))  # 로봇 뒤쪽의 아주 느린 칸 몇 개가 색 범위를 차지하지 않게
    figure.colorbar(image, ax=where, label="로터 한 개당 시간 (s)")
    for (cx, cy), r, color, label in [(PALLET, PALLET_SIZE[0] / 2, "#1565c0", "들어오는 팔레트"), (EMPTY, PALLET_SIZE[0] / 2, "#2e7d32", "빈 상자 팔레트"), ((0, 0), 0.3, "#424242", "로봇")]:
        where.add_patch(Rectangle((cx - r, cy - r), 2 * r, 2 * r, fill=False, lw=2, color=color))
        where.text(cx, cy, label, ha="center", va="center", fontsize=10, color=color, weight="bold")
    for tool in TOOLS:
        where.plot(*seat(tool, SPLIT)[:2, 3], "s", color="#ad1457", ms=9)
    where.text(STAND[0], STAND[1] + 0.25, "툴 거치대 E", ha="center", fontsize=10, color="#ad1457", weight="bold")
    where.add_patch(Rectangle((DROP[0, 3] - CRATE_SIZE[0] / 2, DROP[1, 3] - CRATE_SIZE[1] / 2), CRATE_SIZE[0], CRATE_SIZE[1], fill=False, lw=2.5, color="white"))
    where.text(DROP[0, 3], DROP[1, 3] + 0.2, f"지금 {fixed:.2f} s", ha="center", color="white", fontsize=10, weight="bold")
    where.plot(xs[best[1]], ys[best[0]], "*", color="#ff1744", ms=18)
    where.text(xs[best[1]], ys[best[0]] - 0.22, f"가장 빠름 {np.nanmin(grid):.2f} s", ha="center", color="#ff1744", fontsize=10, weight="bold")
    where.set_aspect("equal")
    where.set_xlim(*FENCE_X)
    where.set_ylim(-FENCE_Y, FENCE_Y)
    where.set_xlabel("x (m, 로봇 J1 축이 원점, +x가 팔레트가 들어오는 쪽)")
    where.set_title("로터를 놓는 상자를 어디에 둘까: 상자 가운데 자리마다 한 개당 시간\n(3단째 상자에서 집을 때, 집을 때마다 찍기. 빈 칸은 팔레트, 받침대, 거치대와 겹치거나 못 닿는 곳)", fontsize=12)
    figure.tight_layout()
    out = ROOT / "previews/18_worktime.png"
    figure.savefig(out, dpi=110)
    print(f"그림: {out}")
