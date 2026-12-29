"""고른 공정(한 번 찍고 6개 + 빠른 동작)에서 남은 시간이 어디서 나가는지, 그리고 더 줄일 수 있는 것을 시간 모델로만 본다.

Isaac Sim 없이 돈다(몇 분). worktime.py의 명령 기록(samples, swaps)과 보정을 그대로 쓰고, 여기서는 명령마다 역할 이름을 붙여 항목별로 센다.
1) 한 개당 시간 쪼개기  2) 개선안(이어 가기, 비전 줄이기, 동작 횟수)  3) 민감도  4) 그림.
개선안은 모두 모델 계산이다. 실제 로봇에서 되는지는 확인하지 않았다(각 개선안의 전제는 아래 주석과 보고에 적었다).

실행: ~/isaacsim62_env/bin/python tools/remaining.py logs/e1b_events.csv logs/e2_base_events.csv
    첫 파일(지금 공정으로 E1을 다시 돌린 것)로 이동 시간을 보정하고, 둘째 파일(꽉 찬 상자를 찍은 실행)에서 비전 계산 시간을 가져온다
결과: 터미널 표, previews/19_remaining.png
"""

import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import worktime as wt  # noqa: E402
from arm import joint_time, line_time  # noqa: E402
from layout import DROP, ROOT, STAND  # noqa: E402

CHOSEN = {"batch": 6, "carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5}  # tools/levels.py의 CHOSEN과 같다
FREE = {("pre", "approach"), ("out", "carry")}  # 이어 가도 되는 접점: 상자 테두리 위 자유 공간만. insert 앞뒤, 쥐기·놓기 앞은 정지해야 해서 뺀다
OVERLAP = 0.05  # shortcut: 겹침 비율은 근거로 고른 값(아래 walk() 주석)이고 실제 컨트롤러로 재 보지 않았다, FANUC에서 CNT를 걸어 실측하면 바꾼다
NOW_PLAN = "지금: 집을 때마다 찍기"


# ── 명령에 역할 이름 붙이기 ────────────────────────────────────────────────────
def roles(log):
    """명령마다의 역할: pre(집을 로터 위로), approach, insert, out, carry(놓는 상자로), descend/rise(위 단에서 집었을 때 놓는 높이로 내려갔다 올라옴), scan, 그리고 대기 capture, vision, grip, release."""
    out, approached = [], False
    for i, (kind, _, _, value, holding) in enumerate(log):
        following = log[i + 1] if i + 1 < len(log) else None
        if kind == "wait":
            out.append(value if isinstance(value, str) else ("grip" if out[-1] == "insert" else "release"))
        elif kind == "line":
            out.append(value)
            approached = True
        elif following and following[0] == "wait" and following[3] == "capture":
            out.append("scan")
        elif holding:
            out.append("descend" if out[-1] == "carry" else "carry")
        else:
            out.append("rise" if approached else "pre")
    return out


def raw_time(kind, fitted, path, speed):
    """arm.py의 joint_time, line_time에서 0.3 s 바닥값만 뺀 시간. shortcut: 식을 옮겨 적었다(아래 assert가 같은지 확인한다), arm.py의 식을 바꾸면 같이 바꾼다."""
    if kind == "joint":
        return 1.875 * np.max(np.abs(np.asarray(path[1]) - path[0]) / (fitted.speed * speed))
    start, end = fitted.fk(path[0]), fitted.fk(path[-1])
    distance = np.linalg.norm(end[:3, 3] - start[:3, 3])
    angle = np.arccos(np.clip((np.trace(start[:3, :3].T @ end[:3, :3]) - 1) / 2, -1, 1))
    joints = np.max(np.abs(np.diff(path, axis=0)) / fitted.speed) * (len(path) - 1)
    return 1.875 * max(distance / speed, angle / 1.5, joints)


CACHE = {}


def entries(log, plan):
    """[(역할, 이동인가, 바닥값 포함 시간, 바닥값 뺀 시간, 대기 시간)]. 속도 묶음마다 한 번만 센다."""
    key = (id(log), plan["carry"], plan["approach"], plan["insert"], plan["out"])
    if key not in CACHE:
        out = []
        for role, (kind, fitted, path, value, holding) in zip(roles(log), log):
            if kind == "wait":
                out.append((role, False, 0.0, 0.0, None if isinstance(value, str) else value))
                continue
            speed = plan[value] if isinstance(value, str) else value
            speed = min(speed, plan["carry"]) if kind == "joint" and holding else speed
            floored = (joint_time(fitted, path[0], path[1], speed) if kind == "joint" else line_time(fitted, path, speed))
            raw = raw_time(kind, fitted, path, speed)
            assert abs(max(raw, 0.3) - floored) < 1e-9
            out.append((role, True, floored, raw, None))
        CACHE[key] = out
    return CACHE[key]


def wait_time(role, fixed, plan):
    return {"capture": plan["capture"], "vision": plan["vision"], "grip": wt.GRIP * plan.get("grip", 1.0)}.get(role, fixed)


def walk(log, plan, settle, mods=None):
    """명령 기록 하나의 시간을 항목별로 센 Counter(s). 항목 합 = 기록의 시간.

    mods: {"blend": 겹침 비율 또는 None, "skip": 빼는 역할들, "next": 다음 로터의 pre로 이어 갈 몫(0..1)}.
    이어 가기(CNT 모델): 접점에서 앞 명령의 settle을 없애고, 둘 중 짧은 쪽(바닥값 뺀 시간 기준)의 0.3 s 바닥값을 없앤다.
    5차 곡선은 끝 25%의 시간에 거리의 10%만 가고 가속도는 60 t(1-t)(1-2t)라서, 앞의 끝과 뒤의 시작을 겹치면 가속도가 더해진다.
    겹침을 짧은 쪽 시간의 5%로 잡으면 더해진 가속도(60 t(1-t)(1-2t)의 합)가 한 명령의 최대 가속도를 넘지 않는다(t=0.056에서 2 x 2.8 < 5.77).
    그래서 로터를 든 접점(out -> carry)에서도 가감속이 안 커진다. 그 이상 겹치는 것은 가속도가 더해지므로 낙관이라 기본에서 뺐다.
    그리고 합친 시간은 어떤 경우에도 긴 쪽 단독 시간(바닥값 포함) 이상이다.
    """
    mods = mods or {}
    skip = set(mods.get("skip", ()))
    ents = [e for e in entries(log, plan) if e[0] not in skip]
    cats = Counter()
    for role, move, floored, raw, fixed in ents:
        if move:
            cats[role] += raw
            cats["floor"] += floored - raw
            cats["settle"] += settle
        else:
            cats[role] += wait_time(role, fixed, plan)

    def join(a, b, weight=1.0):
        short = a if a[3] <= b[3] else b
        cats["settle"] -= settle * weight
        cats["floor"] -= (short[2] - short[3]) * weight
        cats["overlap"] -= mods["blend"] * short[3] * weight

    if mods.get("blend") is not None:
        for a, b in zip(ents, ents[1:]):
            if (a[0], b[0]) in mods.get("free", FREE):
                join(a, b)
        if mods.get("next") and ents[-1][0] == "rise":  # 놓고 올라온 자리 -> 다음 로터 위로 가기(둘 다 놓는 상자 테두리 위)
            join(ents[-1], next(e for e in ents if e[0] == "pre"), mods["next"])
    return cats


def pick_cats(found, plan, settle, mods=None):
    """한 개당 항목별 시간(s): 단마다 견본 평균을 내고 단들을 같은 몫으로 평균(worktime.per_pick과 같은 가중). 찍는 몫은 batch로 나눈다."""
    total = Counter()
    for samples in found.values():
        each = Counter()
        for _, logs, *_ in samples:
            m = {**(mods or {}), "next": (mods or {}).get("next", (1 - 1 / plan["batch"]) if mods and mods.get("blend") is not None else 0)}  # 한 묶음의 마지막 로터는 올라와서 스캔 자세로 가므로 이어 갈 수 없다
            direct = walk(logs[1], plan, settle, m)
            shot = walk(logs[2] if plan["scan_out"] else logs[0], plan, settle, m)
            share = 1 if plan["scan_out"] else plan["batch"]
            for key in set(direct) | set(shot):
                each[key] += direct[key] + (shot[key] - direct[key]) / share
        for key, value in each.items():
            total[key] += value / len(samples) / len(found)
    return total


def palette(found, swapped, plan, settle, mods=None):
    """한 팔레트(6단) 시간(s), 한 개당 항목(s). worktime.py의 합계와 같은 식(집기 + 찍기 + 툴 교체 + 빈 상자)."""
    rotors = wt.LEVELS * len(wt.STACK) * wt.LAYERS * 51
    cats = pick_cats(found, plan, settle, mods)
    swap = sum(wt.cost(swapped[level][0], plan, settle) + wt.cost(swapped[level][1], plan, settle) for level in range(wt.LEVELS))
    return sum(cats.values()) * rotors + swap, cats, swap / rotors


# ── 비전 단계별 실측 ──────────────────────────────────────────────────────────
def synthetic_depth():
    """vision.py의 자체 검사와 같은 방식으로 CAD를 광선으로 쏴 만든, 꽉 찬 한 층(로터 51개)의 깊이 영상(노이즈, 결손 포함)."""
    import cv2
    import trimesh
    import vision
    from kinematics import pose, rot
    from layout import CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, EYE_K, EYE_SIZE, ROTOR_STL, STACK, nest, scan

    rng = np.random.default_rng(1)
    crate = STACK[1]
    eye = scan(crate)[1]
    scene = [pose(spot[:3], rot((0, 0, 1), spot[3])) for spot in nest(1, rng)]
    mesh = trimesh.load(ROTOR_STL, force="mesh")
    mesh.apply_scale(0.001)
    floor = trimesh.Trimesh(np.array(((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))) * 0.3 + (0, 0, CRATE_FLOOR), ((0, 1, 2), (0, 2, 3)))
    world = trimesh.util.concatenate([mesh.copy().apply_transform(crate @ T) for T in scene] + [floor.apply_transform(crate)])
    corners = np.array([(sx * CRATE_INNER[0] / 2, sy * CRATE_INNER[1] / 2, z, 1) for sx in (-1, 1) for sy in (-1, 1) for z in (CRATE_FLOOR, CRATE_SIZE[2])])
    seen = (np.linalg.inv(eye) @ crate @ corners.T)[:3]
    pixel = EYE_K @ (seen / seen[2])
    u0, v0 = np.floor(pixel[:2].min(axis=1)).astype(int)
    u1, v1 = np.ceil(pixel[:2].max(axis=1)).astype(int)
    u, v = (a.ravel() for a in np.meshgrid(np.arange(u0, u1), np.arange(v0, v1)))
    rays = np.column_stack(((u - EYE_K[0, 2]) / EYE_K[0, 0], (v - EYE_K[1, 2]) / EYE_K[1, 1], np.ones(len(u)))) @ eye[:3, :3].T
    depth = np.zeros(EYE_SIZE[::-1])
    for start in range(0, len(u), 40000):
        part = slice(start, start + 40000)
        hit, ray, _ = world.ray.intersects_location(np.tile(eye[:3, 3], (len(u[part]), 1)), rays[part], multiple_hits=False)
        depth[v[part][ray], u[part][ray]] = (hit - eye[:3, 3]) @ eye[:3, 2]
    depth += rng.normal(0, 0.00015, depth.shape) * (depth > 0)
    depth[rng.random(depth.shape) < 0.03] = 0
    for _ in range(20):
        cv2.circle(depth, (int(rng.integers(u0, u1)), int(rng.integers(v0, v1))), 6, 0.0, -1)
    return vision, depth, EYE_K, eye, crate


def time_vision(repeats=5):
    """find()를 단계로 나눠 잰다(s, 중앙값 실행). A = 점군 -> 높이 지도 -> 구멍 후보 찾기(후보 둘레 고리 조회 직전까지),
    C = 후보마다 평면 맞추기와 그 밖의 반복 안 일, M = 후보마다 CAD 겹쳐 맞추기(_match). 돌려주는 것: (A, C, M, 후보 수, 맞춰 본 수, 찾은 수)."""
    vision, depth, K, eye, crate = synthetic_depth()
    runs = []
    for _ in range(repeats):
        mark = {"queries": 0, "match": 0.0, "calls": 0}
        original_match, original_tree = vision._match, vision.cKDTree

        def timed(*args):
            began = time.perf_counter()
            result = original_match(*args)
            mark["match"] += time.perf_counter() - began
            mark["calls"] += 1
            return result

        class Tree(original_tree):
            def __init__(self, *args, **kwargs):
                mark["tree"] = time.perf_counter()
                super().__init__(*args, **kwargs)

            def query_ball_point(self, *args, **kwargs):
                mark["queries"] += 1
                return super().query_ball_point(*args, **kwargs)

        vision._match, vision.cKDTree = timed, Tree
        try:
            began = time.perf_counter()
            found = vision.find(depth, K, eye, crate)
            end = time.perf_counter()
        finally:
            vision._match, vision.cKDTree = original_match, original_tree
        runs.append((end - began, mark["tree"] - began, end - mark["tree"] - mark["match"], mark["match"], mark["queries"], mark["calls"], len(found)))
    total, a, c, m, queries, calls, n_found = sorted(runs)[len(runs) // 2]
    assert calls % 7 == 0, f"_match 호출 {calls}번: 후보마다 7번이라는 가정이 깨졌다(vision.py가 바뀌었나)"
    return a, c, m, queries, calls // 7, n_found


# ── 개선안 ───────────────────────────────────────────────────────────────────
def vision_with(full, split, k):
    """k개만 CAD로 맞출 때의 비전 시간(s). full: 꽉 찬 상자 실측(1.70 s). split: (A, C, M, 후보 수, 맞춰 본 수)의 실측 비율을 full에 곱한다."""
    a, c, m, _, matched = split
    return full * (a + c + m * min(k, matched) / matched) / (a + c + m)


def evaluate(found, swapped, settle, full_vision, split, camera=wt.CAPTURE, grip=1.0):
    """공정 아홉 개의 한 팔레트 시간(s)과, 고른 공정에 개선안을 얹은 시간(s)."""
    base = {"carry": 0.5, "approach": 0.3, "insert": 0.05, "out": 0.2, "capture": camera, "vision": full_vision, "batch": 1, "scan_out": False, "grip": grip}
    # shortcut: worktime.py의 __main__ 안에 있는 공정 목록을 옮겨 적었다, 거기가 바뀌면 같이 바꾼다(고른 공정과 지금 공정의 합계가 노트 값과 같은지 아래 출력으로 본다)
    fast = {"carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5}
    plans = {
        NOW_PLAN: {}, "한 번 찍고 3개": {"batch": 3}, "한 번 찍고 6개": {"batch": 6}, "나오면서 찍기": {"scan_out": True},
        "들고 옮길 때 관절 속도 0.9": {"carry": 0.9}, "곧게 오르내리기 빠르게": {k: fast[k] for k in ("approach", "insert", "out")},
        "빠른 동작 모두(0.9 + 오르내리기)": fast, "한 번 찍고 3개 + 빠른 동작 모두": {"batch": 3, **fast}, "한 번 찍고 6개 + 빠른 동작 모두": CHOSEN,
    }
    plan = {**base, **CHOSEN}
    pipeline = vision_with(full_vision, split, 1)
    ideas = {
        "고른 공정": ({}, None),
        "(a) 이어 가기": ({"blend": OVERLAP}, None),
        "(a') 이어 가기, 겹침 25% (참고, 가속도 낙관)": ({"blend": 0.25}, None),
        "(b1) 상위 8개만 맞추기": ({}, vision_with(full_vision, split, 8)),
        "(b2) 상위 6개만 맞추기 (참고, 여유 0)": ({}, vision_with(full_vision, split, 6)),
        "(b3) 첫 로터만 맞추고 나머지는 이동 중 계산": ({}, pipeline),
        "(c1) 놓는 높이로 내려가기 뺌": ({"skip": ("descend",)}, None),
        "(c2) 놓고 올라오기 뺌": ({"skip": ("rise",)}, None),
        "(c3) 내려가기와 올라오기 모두 뺌": ({"skip": ("descend", "rise")}, None),
        "(a)+(b3)": ({"blend": OVERLAP}, pipeline),
        "(a)+(b3)+(c3)": ({"blend": OVERLAP, "skip": ("descend", "rise")}, pipeline),
    }
    rows = {name: palette(found, swapped, {**base, **tweak}, settle)[0] for name, tweak in plans.items()}
    out = {}
    for name, (mods, vis) in ideas.items():
        out[name] = palette(found, swapped, {**plan, "vision": vis if vis else full_vision}, settle, mods)
    return rows, out, plans


NAMES = {"pre": "관절: 집을 로터 위로 가기", "carry": "관절: 놓는 상자로 가기(든 채)", "descend": "관절: 놓는 높이로 내려가기", "rise": "관절: 놓고 올라오기", "scan": "관절: 스캔 자세로 가기",
         "approach": "직선 approach", "insert": "직선 insert(핀 넣기)", "out": "직선 out(빼 올리기)", "floor": "0.3 s 바닥값 때문에 늘어난 몫", "settle": "settle(도착 판정 대기) 합",
         "grip": "GRIP 대기", "release": "RELEASE 대기(0.2 + 0.4)", "capture": "촬영", "vision": "비전 계산"}
GROUPS = {"관절 이동": ("pre", "carry", "descend", "rise", "scan"), "직선 이동": ("approach", "insert", "out"), "바닥값·settle": ("floor", "settle"), "쥐기·놓기 대기": ("grip", "release"), "촬영·비전": ("capture", "vision")}
COLORS = {"관절 이동": "#1565c0", "직선 이동": "#2e7d32", "바닥값·settle": "#c62828", "쥐기·놓기 대기": "#ef6c00", "촬영·비전": "#64b5f6", "툴 교체·빈 상자": "#8d6e63"}


def main():
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False

    # 1) worktime.py __main__과 같은 순서로 보정하고 견본을 만든다(견본 로터를 뽑는 난수 순서가 같아야 합계가 같다)
    base = {"carry": 0.5, "approach": 0.3, "insert": 0.05, "out": 0.2, "capture": wt.CAPTURE, "vision": 0.5, "batch": 1, "scan_out": False}
    settle, calibrated_vision, checks = wt.calibrate(sys.argv[1], base)
    full_vision = wt.measured(sys.argv[2])[1]
    print(f"보정({sys.argv[1]}): 이동 명령마다 도착 대기 {settle * 1000:.1f} ms. 비전 계산(실측, {sys.argv[2]}): {full_vision:.2f} s (보정 실행의 평균 {calibrated_vision:.2f} s)")
    found = {level: wt.samples(level, DROP) for level in range(wt.LEVELS)}
    swapped = {level: wt.swaps(level, wt.LEVELS, STAND, DROP) for level in range(wt.LEVELS)}
    rotors = wt.LEVELS * len(wt.STACK) * wt.LAYERS * 51

    # 비전 단계별 실측
    a, c, m, queries, matched, n_found = time_vision()
    t = a + c + m
    print(f"\n비전 단계(합성한 꽉 찬 한 층 51개, CPU, 5회 중앙값): 합계 {t:.2f} s = 높이 지도와 구멍 후보 찾기 A {a:.2f} s ({a / t:.0%}) + 후보마다 평면 맞추기 등 C {c:.2f} s ({c / t:.0%}) + 후보마다 CAD 겹쳐 맞추기 M {m:.2f} s ({m / t:.0%})")
    print(f"  구멍 후보 {queries}개, CAD 맞추기까지 간 것 {matched}개(후보당 {m / matched * 1000:.0f} ms), 최종으로 찾은 것 {n_found}개. 모델에는 합계를 실측 {full_vision:.2f} s에 맞춰 같은 비율로 곱해 쓴다")
    split = (a, c, m, queries, matched)

    # 2) 한 개당 쪼개기(고른 공정)
    chosen = {**base, **CHOSEN, "vision": full_vision}
    total, cats, swap = palette(found, swapped, chosen, settle)
    per = sum(cats.values()) + swap
    print(f"\n고른 공정: 한 팔레트 {total / 3600:.2f} h, 개당 {per:.2f} s (집기+찍기 {sum(cats.values()):.2f} + 툴 교체·빈 상자 {swap:.2f})")
    print(f"{'항목':34s} {'개당 s':>7s} {'비율':>6s}")
    for key in NAMES:
        print(f"{NAMES[key]:34s} {cats[key]:7.3f} {cats[key] / per:6.1%}")
    print(f"{'툴 교체 + 빈 상자 옮기기(팔레트 단위 몫)':30s} {swap:7.3f} {swap / per:6.1%}")
    print(f"{'합계':34s} {per:7.3f}")

    # 3) 개선안
    rows, ideas, plans = evaluate(found, swapped, settle, full_vision, split)
    now, pick = rows[NOW_PLAN], rows["한 번 찍고 6개 + 빠른 동작 모두"]
    print(f"\n지금 공정 {now / 3600:.2f} h, 고른 공정 {pick / 3600:.2f} h (노트: 15.7 h, 8.2 h)")
    print(f"{'개선안':46s} {'개당 s':>7s} {'6단 팔레트 h':>12s} {'고른 공정 대비':>12s} {'지금 대비':>9s}")
    for name, (time_s, _, _) in ideas.items():
        print(f"{name:46s} {time_s / rotors:7.2f} {time_s / 3600:12.2f} {time_s / pick - 1:+12.1%} {time_s / now - 1:+9.1%}")
    for name, part in (("pre -> approach", {"free": {("pre", "approach")}, "next": 0}), ("out -> carry", {"free": {("out", "carry")}, "next": 0}), ("rise -> 다음 pre", {"free": set()})):
        print(f"  (a) 접점 {name}: 개당 {(palette(found, swapped, chosen, settle, {'blend': OVERLAP, **part})[0] - pick) / rotors:+.3f} s")
    hidden = vision_with(full_vision, split, 6) - vision_with(full_vision, split, 1)
    longest = min(sum(e[2] + settle for e in entries(logs[1], chosen) if e[1]) for samples in found.values() for _, logs, *_ in samples)
    assert hidden < longest, "(b3): 숨길 계산이 로봇이 한 개 집는 시간보다 길다"
    print(f"  (b3)에서 이동 중에 계산할 몫 {hidden:.2f} s < 로터 한 개를 집고 놓는 이동 시간 최소 {longest:.1f} s")

    # 4) 민감도
    print(f"\n민감도: 공정 아홉 개 순위(빠른 순, 번호는 worktime.py 표의 위에서부터 1~9), 고른 공정(9번)의 지금 대비, (a)+(b3)+(c3)의 고른 공정 대비, (a)+(b3)의 고른 공정 대비")
    configs = [("기본", {}), ("촬영 1.0 s", {"camera": 1.0}), ("비전 x0.5", {"full_vision": full_vision * 0.5}), ("비전 x2", {"full_vision": full_vision * 2}),
               ("settle 70 ms", {"settle": 0.07}), ("settle 200 ms", {"settle": 0.2}), ("GRIP x2", {"grip": 2.0})]
    for label, change in configs:
        args = {"settle": settle, "full_vision": full_vision, **change}
        r, i, _ = evaluate(found, swapped, split=split, **args)
        order = "".join(str(k + 1) for k in np.argsort(list(r.values())))
        r9, r1 = r["한 번 찍고 6개 + 빠른 동작 모두"], r[NOW_PLAN]
        print(f"  {label:14s} 순위 {order}  지금 {r1 / 3600:5.2f} h -> 고른 {r9 / 3600:5.2f} h ({r9 / r1 - 1:+.1%})   (a)+(b3)+(c3) {i['(a)+(b3)+(c3)'][0] / r9 - 1:+.1%}   (a)+(b3) {i['(a)+(b3)'][0] / r9 - 1:+.1%}   (a) {i['(a) 이어 가기'][0] / r9 - 1:+.1%}   (b3) {i['(b3) 첫 로터만 맞추고 나머지는 이동 중 계산'][0] / r9 - 1:+.1%}")

    # 5) 그림
    figure, (left, right) = plt.subplots(1, 2, figsize=(19, 8.4), gridspec_kw={"width_ratios": [1, 1.15]})
    items = [(NAMES[k], cats[k], g) for g, keys in GROUPS.items() for k in keys] + [("툴 교체 + 빈 상자 옮기기(팔레트 단위 몫)", swap, "툴 교체·빈 상자")]
    items.sort(key=lambda item: item[1])
    left.barh([n for n, *_ in items], [v for _, v, _ in items], color=[COLORS[g] for *_, g in items])
    for k, (_, value, _) in enumerate(items):
        left.text(value + 0.02, k, f"{value:.2f} s ({value / per:.0%})", va="center", fontsize=10)
    left.set_xlim(0, max(v for _, v, _ in items) * 1.3)
    left.set_xlabel("로터 한 개당 시간 (s)")
    left.set_title(f"고른 공정: 로터 한 개당 {per:.2f} s가 나가는 곳\n(한 번 찍고 6개 + 빠른 동작, 6단 팔레트 평균. 촬영과 비전은 6개로 나눈 몫)", fontsize=12)
    from matplotlib.patches import Rectangle
    left.legend([Rectangle((0, 0), 1, 1, color=color) for color in COLORS.values()], list(COLORS), loc="lower right", fontsize=10)
    names = list(ideas)
    colors = ["#757575" if n == "고른 공정" else "#1565c0" if n.startswith(("(a)", "(a'")) and "+" not in n else "#64b5f6" if n.startswith("(b") else "#ef6c00" if n.startswith("(c") else "#2e7d32" for n in names]
    right.barh(names, [ideas[n][0] / 3600 for n in names], color=colors)
    for k, n in enumerate(names):
        right.text(ideas[n][0] / 3600 + 0.02, k, f"{ideas[n][0] / 3600:.2f} 시간, 개당 {ideas[n][0] / rotors:.2f} s" + (f" ({ideas[n][0] / pick - 1:+.1%})" if k else ""), va="center", fontsize=10)
    right.invert_yaxis()
    right.set_xlim(0, pick / 3600 * 1.45)
    right.set_xlabel(f"6단 팔레트({rotors}개)를 비우는 시간 (시간)")
    right.set_title("개선안별 한 팔레트 시간 (시간 모델만, 실제 로봇 확인 안 함)\n(a) 이어 가기  (b) 비전 줄이기  (c) 동작 횟수  — 괄호는 고른 공정 대비", fontsize=12)
    right.legend([Rectangle((0, 0), 1, 1, color=c) for c in ("#757575", "#1565c0", "#64b5f6", "#ef6c00", "#2e7d32")], ["고른 공정", "(a) 이어 가기", "(b) 비전 줄이기", "(c) 동작 빼기(착지 높이 미확인)", "합친 것"], loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, fontsize=10)
    figure.tight_layout()
    out = ROOT / "previews/19_remaining.png"
    figure.savefig(out, dpi=110)
    print(f"그림: {out}")

    # 자체 검사: 개선안이 없으면 고른 공정과 같고(worktime.py의 표와 같은 값), 항목 합이 개당 시간과 같다
    assert abs(palette(found, swapped, chosen, settle, {})[0] - pick) < 1e-6 and abs(ideas["고른 공정"][0] - pick) < 1e-6
    assert abs(total / rotors - per) < 1e-9 and abs(pick / 3600 - 8.17) < 0.05 and abs(now / 3600 - 15.65) < 0.05
    print("자체 검사 통과")


if __name__ == "__main__":
    main()
