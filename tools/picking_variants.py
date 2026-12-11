"""E2 정리: 꽉 찬 상자에서 공정 안마다 40개씩 집은 시뮬 결과(logs/e2_<안>_events.csv, _picks.csv)를 표와 previews/19_picking_variants.png로.

작업 시간 = 시뮬의 동작 시간 + 스캔마다 (촬영 가정 0.5 s - 시뮬의 촬영 0.17 s + 비전 계산 실측). sim.py의 요약과 같은 식이다.
실행: ~/isaacsim62_env/bin/python tools/picking_variants.py
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = 0.5  # sim.py와 같다
VARIANTS = {"base": "지금(집을 때마다 찍기)", "batch3": "한 번 찍고 3개", "batch6": "한 번 찍고 6개", "fast": "빠른 동작 모두", "both": "한 번 찍고 3개 + 빠른 동작", "both6": "한 번 찍고 6개 + 빠른 동작"}

rows = []
for key, name in VARIANTS.items():
    try:
        events = list(csv.DictReader(open(ROOT / f"logs/e2_{key}_events.csv")))
        picks = list(csv.DictReader(open(ROOT / f"logs/e2_{key}_picks.csv")))
    except FileNotFoundError:
        print(f"{key}: 결과 없음", file=sys.stderr)
        continue
    scans = [e for e in events if e["kind"] == "scan"]
    motion = sum(float(e["t1_s"]) - float(e["t0_s"]) for e in events if e["kind"] in ("scan", "pick"))
    work = motion + sum(CAPTURE - float(e["shoot_s"]) + float(e["vision_s"]) for e in scans if float(e["shoot_s"]) > 0)
    good = sum(p["result"] == "성공" for p in picks)
    failed = sorted({p["result"] for p in picks} - {"성공"})
    rows.append((name, len(picks), good, len(picks) / len(scans), work / max(good, 1), ", ".join(f"{r} {sum(p['result'] == r for p in picks)}" for r in failed)))
    print(f"{name:20s} 집기 {len(picks):2d}번, 성공 {good:2d} ({good / len(picks):4.0%}), 스캔당 {len(picks) / len(scans):.2f}개, 성공 한 개당 작업 시간 {work / max(good, 1):.2f} s  {rows[-1][-1]}")

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
figure, ax = plt.subplots(figsize=(11, 4.8))
ax.barh(range(len(rows)), [r[4] for r in rows], color=["#1565c0" if r[2] == r[1] else "#ef6c00" for r in rows])
for k, (name, tried, good, per_scan, each, failed) in enumerate(rows):
    ax.text(each + 0.08, k, f"{each:.2f} s" + (f" ({each / rows[0][4] - 1:+.0%})" if k else "") + f"  성공 {good}/{tried}, 스캔당 {per_scan:.1f}개" + (f", 실패: {failed}" if failed else ""), va="center", fontsize=11)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11)
ax.invert_yaxis()
ax.set_xlim(0, max(r[4] for r in rows) * 1.75)
ax.set_xlabel(f"성공한 로터 한 개당 작업 시간 (s, 촬영 {CAPTURE} s 가정 + 비전 계산 실측)")
ax.set_title("시뮬 E2: 꽉 찬 상자(3층 153개)에서 40개씩, 공정 안마다 (빠른 동작 = 들고 옮길 때 0.9, 내려가기 0.6, 넣기 0.1, 빼기 0.5 m/s)", fontsize=11)
figure.tight_layout()
out = ROOT / "previews/19_picking_variants.png"
figure.savefig(out, dpi=110)
print(f"그림: {out}")
