"""상자 3단, 6단, 9단 비교 (2026-12-11 사용자 요청).

시뮬(sim.py, 고른 공정 = 한 번 찍고 6개 + 빠른 동작, 상자마다 로터 4개): logs/lv{3,6,9}_events.csv와 _picks.csv를 종류와 단마다 나눠 센다.
시간 모델(worktime.py, 상자마다 로터 153개): 지금 공정과 고른 공정으로 3, 6, 9단 팔레트 하나를 비우는 시간.
실행: ~/isaacsim62_env/bin/python tools/levels.py logs/e1b_events.csv logs/e2_base_events.csv
    첫 파일(지금 공정으로 E1을 다시 돌린 것)로 모델을 보정하고, 둘째 파일(꽉 찬 상자를 찍은 실행)에서 비전 계산 시간을 가져온다
결과: 터미널 표, logs/levels_model.csv(영상 끝 장면이 읽는다), previews/20_levels.png
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import worktime as wt  # noqa: E402
from layout import DROP, ROOT, STACK, STAND  # noqa: E402

LEVELS = (3, 6, 9)
KINDS = ("scan", "pick", "change", "move")
NAMES = {"scan": "찍기", "pick": "집기", "change": "툴 교체", "move": "빈 상자 옮기기"}
COLORS = {"scan": "#64b5f6", "pick": "#1565c0", "change": "#ef6c00", "move": "#8d6e63"}  # 18_worktime.png와 같은 색
CHOSEN = {"batch": 6, "carry": 0.9, "approach": 0.6, "insert": 0.1, "out": 0.5}


def simulated(n):
    """logs/lv{n}_*에서 (종류마다 작업 시간 s, 단마다 작업 시간 s(비운 순서 = 위 단부터), 집기 성공 수, 집기 시도 수).

    작업 시간은 sim.py와 같다: 동작 시간 + 스캔마다 (촬영 가정값 - 시뮬의 촬영) + 비전 계산 실측. 한 단은 그 단의 두 번째 툴 교체에서 끝난다.
    """
    spent, per_level, changes = dict.fromkeys(KINDS, 0.0), [0.0], 0
    for row in csv.DictReader(open(ROOT / f"logs/lv{n}_events.csv")):
        took = float(row["t1_s"]) - float(row["t0_s"])
        if row["kind"] == "scan" and float(row["shoot_s"]) > 0:
            took += wt.CAPTURE - float(row["shoot_s"]) + float(row["vision_s"])
        spent[row["kind"]] += took
        per_level[-1] += took
        changes += row["kind"] == "change"
        if row["kind"] == "change" and changes % 2 == 0:
            per_level.append(0.0)
    picks = [row["result"] for row in csv.DictReader(open(ROOT / f"logs/lv{n}_picks.csv"))]
    return spent, [t for t in per_level if t > 0], picks.count("성공"), len(picks)


def modeled(settle, base):
    """{(단 수, 공정 이름): {종류: 시간 s}}: 상자마다 로터 153개인 팔레트 하나."""
    found = {level: wt.samples(level, DROP) for level in range(max(LEVELS))}  # 단마다의 견본은 전체 단 수와 상관없다
    out = {}
    for n in LEVELS:
        swapped = {level: wt.swaps(level, n, STAND, DROP) for level in range(n)}  # 옮기는 높이는 전체 단 수에 따라 다르다
        rotors = n * len(STACK) * wt.LAYERS * 51
        for name, tweak in (("지금 공정", {}), ("고른 공정", CHOSEN)):
            plan = {**base, **tweak}
            each = [wt.per_pick(found[level], plan, settle) for level in range(n)]
            out[n, name] = {"scan": sum(s for _, s in each) * rotors / n, "pick": sum(e - s for e, s in each) * rotors / n,
                            "change": sum(wt.cost(swapped[level][0], plan, settle) for level in range(n)),
                            "move": sum(wt.cost(swapped[level][1], plan, settle) for level in range(n))}
    return out


def clock(seconds):
    return f"{int(seconds // 60)}분 {seconds % 60:02.0f}초"


if __name__ == "__main__":
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False

    sims = {n: simulated(n) for n in LEVELS}
    print("시뮬(고른 공정, 상자마다 로터 4개)")
    for n, (spent, per_level, good, tried) in sims.items():
        total = sum(spent.values())
        print(f"  {n}단: 작업 시간 {clock(total)} ({total:.0f} s), 단마다 평균 {total / n:.0f} s, 집기 {good}/{tried}, "
              + ", ".join(f"{NAMES[k]} {v:.0f} s" for k, v in spent.items()) + f" | 단마다(위부터) {np.round(per_level).astype(int).tolist()}")

    base = {"carry": 0.5, "approach": 0.3, "insert": 0.05, "out": 0.2, "capture": wt.CAPTURE, "vision": 0.5, "batch": 1, "scan_out": False}
    settle, _, checks = wt.calibrate(sys.argv[1], base)
    base["vision"] = wt.measured(sys.argv[2])[1]
    print(f"\n모델 보정: 이동 명령마다 도착 대기 {settle * 1000:.0f} ms, 비전 계산 {base['vision']:.2f} s(꽉 찬 상자)")
    for kind, real, guess in checks:
        print(f"  {kind:6s} 실측 {real:6.2f} s   모델 {guess:6.2f} s")
    model = modeled(settle, base)
    print("\n모델(상자마다 로터 153개)")
    with open(ROOT / "logs/levels_model.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("levels", "plan", *KINDS))
        for (n, name), parts in model.items():
            writer.writerow((n, name, *(round(parts[k], 1) for k in KINDS)))
            rotors = n * len(STACK) * wt.LAYERS * 51
            print(f"  {n}단 {name}: {sum(parts.values()) / 3600:6.2f}시간 (로터 {rotors}개, 개당 {sum(parts.values()) / rotors:.2f} s, 단마다 {sum(parts.values()) / n / 60:.0f}분) "
                  + ", ".join(f"{NAMES[k]} {v / 60:.0f}분" for k, v in parts.items()))

    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(20, 6.2), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for row, n in enumerate(LEVELS):
        spent, per_level, good, tried = sims[n]
        start = 0.0
        for kind in KINDS:
            left.barh(row, spent[kind] / 60, left=start / 60, color=COLORS[kind], label=NAMES[kind] if row == 0 else None)
            start += spent[kind]
        left.text(start / 60 + 0.2, row, f"{clock(start)}  (단마다 {start / n:.0f}초, 집기 {good}/{tried})", va="center", fontsize=11)
        middle.plot(range(n, 0, -1), per_level, "o-", label=f"{n}단")  # 위 단부터 비웠다
    left.set_yticks(range(len(LEVELS)), [f"{n}단\n(상자 {n * 6}개, 로터 {n * 24}개)" for n in LEVELS], fontsize=11)
    left.invert_yaxis()
    left.set_xlim(0, max(sum(s[0].values()) for s in sims.values()) / 60 * 1.45)
    left.set_xlabel("작업 시간 (분)")
    left.legend(loc="upper right", fontsize=10)  # 아래 오른쪽은 9단 막대의 글과 겹친다
    left.set_title("시뮬: 고른 공정, 상자마다 로터 4개", fontsize=12)
    middle.set_xlabel("단 (1 = 맨 아래)")
    middle.set_ylabel("그 단을 비우는 데 든 작업 시간 (초)")
    middle.set_title("시뮬: 단 하나에 드는 시간 (위 단부터 비움)", fontsize=12)
    middle.legend(fontsize=10)
    middle.grid(alpha=0.3)
    width = 0.38
    for k, name in enumerate(("지금 공정", "고른 공정")):
        hours = [sum(model[n, name].values()) / 3600 for n in LEVELS]
        bars = right.bar(np.arange(len(LEVELS)) + (k - 0.5) * width, hours, width, color=("#9e9e9e", "#1565c0")[k], label=name)
        right.bar_label(bars, [f"{h:.1f}시간" for h in hours], fontsize=10)
    right.set_xticks(range(len(LEVELS)), [f"{n}단\n(로터 {n * 6 * wt.LAYERS * 51}개)" for n in LEVELS])
    right.set_ylabel("팔레트 하나를 비우는 시간 (시간)")
    right.set_title("시간 모델: 상자마다 로터 153개(3층)", fontsize=12)
    right.legend(fontsize=10)
    figure.tight_layout()
    out = ROOT / "previews/20_levels.png"
    figure.savefig(out, dpi=110)
    print(f"그림: {out}")
