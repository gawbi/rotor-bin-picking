"""E5 정리: 꽉 찬 상자 40개에서 고른 공정과 고른 공정 + 이어 가기(--blend 0.05) + 비전 겹치기(--pipeline)를 비교한다.

로터 한 개당 작업 시간 = 시뮬의 동작 시간(이동과 대기) + 스캔마다 (촬영 가정 0.5 s - 시뮬의 촬영 시간 + 비전 계산). picking_variants.py와 같은 식이다.
이동 몫과 비전 몫을 따로 내서, 이어 가기는 이동 몫에서, 비전 겹치기는 비전 몫에서 시간 모델(tools/remaining.py)의 예측과 비교한다.
실행: ~/isaacsim62_env/bin/python tools/e5_compare.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = 0.5  # sim.py와 같다
RUNS = {"chosen": "고른 공정", "ab": "고른 공정 + 이어 가기 + 비전 겹치기"}
# tools/remaining.py 출력(6단 팔레트 평균, 로터 한 개당): 이어 가기 접점 중 이 시험에 있는 둘(구멍 위 -> 내려가기 -0.048, 빼 올리기 -> 옮기기 -0.039)
MODEL_BLEND = -0.048 - 0.039


def summary(key):
    events = list(csv.DictReader(open(ROOT / f"logs/e5_{key}_events.csv")))
    picks = list(csv.DictReader(open(ROOT / f"logs/e5_{key}_picks.csv")))
    scans = [e for e in events if e["kind"] == "scan"]
    motion = sum(float(e["t1_s"]) - float(e["t0_s"]) for e in events if e["kind"] in ("scan", "pick"))
    seen = [e for e in scans if float(e["shoot_s"]) > 0]
    camera = sum(CAPTURE - float(e["shoot_s"]) for e in seen)
    vision = sum(float(e["vision_s"]) for e in seen)
    good = sum(p["result"] == "성공" for p in picks)
    bad = {r: sum(p["result"] == r for p in picks) for r in sorted({p["result"] for p in picks} - {"성공"})}
    blocked = sum("못 미쳤다" in line for line in open(ROOT / f"logs/e5_{key}.log", errors="replace"))
    return {"tried": len(picks), "good": good, "bad": bad, "scans": len(scans), "blocked": blocked,
            "motion": motion / good, "camera": camera / good, "vision": vision / good, "work": (motion + camera + vision) / good,
            "vision_scan": vision / max(len(seen), 1)}


rows = {key: summary(key) for key in RUNS}
base, new = rows["chosen"], rows["ab"]
for key, r in rows.items():
    print(f"{RUNS[key]:24s} 집기 {r['tried']}번, 성공 {r['good']}, 실패 {r['bad'] or '없음'}, 스캔 {r['scans']}번, 막힌 동작 {r['blocked']}번, "
          f"한 개당 {r['work']:.2f} s (동작 {r['motion']:.2f} + 촬영 {r['camera']:.2f} + 비전 {r['vision']:.2f}, 스캔당 비전 {r['vision_scan']:.2f} s)")
change = new["work"] / base["work"] - 1
print(f"한 개당 작업 시간 {base['work']:.2f} -> {new['work']:.2f} s ({change:+.1%})")
print(f"  동작 몫 {new['motion'] - base['motion']:+.3f} s (시간 모델의 이어 가기 예측 {MODEL_BLEND:+.3f} s)")
print(f"  비전 몫 {new['vision'] - base['vision']:+.3f} s (스캔당 {base['vision_scan']:.2f} -> {new['vision_scan']:.2f} s)")
# 비전 계산은 실제 시간이라 그때의 CPU 부하를 탄다. 꽉 찬 상자 보정값(1.70 s, tools/worktime.py)으로 맞추고, 겹치기는 이번에 잰 비율만 쓴다
FULL = 1.70
scale = FULL / base["vision_scan"]
fair = {k: r["motion"] + r["camera"] + r["vision"] * scale for k, r in rows.items()}
fair_change = fair["ab"] / fair["chosen"] - 1
print(f"비전을 보정값 {FULL} s/스캔으로 맞추면 {fair['chosen']:.2f} -> {fair['ab']:.2f} s ({fair_change:+.1%})")

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
figure, ax = plt.subplots(figsize=(11, 4.0))
parts = (("motion", "동작(이동과 대기, 시뮬)", "#1565c0"), ("camera", "촬영(가정 0.5 s)", "#90caf9"), ("vision", "비전 계산(실측)", "#64b5f6"))
for k, key in enumerate(RUNS):
    left = 0.0
    for part, label, color in parts:
        ax.barh(k, rows[key][part], left=left, color=color, label=label if k == 0 else None)
        left += rows[key][part]
    r = rows[key]
    ax.text(left + 0.05, k, f"{r['work']:.2f} s" + (f" ({change:+.1%})" if key == "ab" else "") + f"   성공 {r['good']}/{r['tried']}, 막힌 동작 {r['blocked']}", va="center", fontsize=11)
ax.set_yticks(range(len(RUNS)), list(RUNS.values()), fontsize=11)
ax.invert_yaxis()
ax.set_xlim(0, max(r["work"] for r in rows.values()) * 1.6)
ax.set_xlabel("성공한 로터 한 개당 작업 시간 (s)")
ax.set_title(f"시뮬 E5: 꽉 찬 상자에서 40개씩 (비전을 보정값 {FULL} s/스캔으로 맞추면 {fair_change:+.1%})", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=10)
figure.tight_layout()
out = ROOT / "previews/20_blend_pipeline.png"
figure.savefig(out, dpi=110)
print(f"그림: {out}")
