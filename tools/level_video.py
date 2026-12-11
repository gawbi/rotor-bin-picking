"""상자 3단, 6단, 9단을 한 화면에 나란히 놓고 설명을 얹은 영상 (2026-12-11 사용자: "동영상에 대해서 설명이 너무 불친절").

sim.py가 남긴 녹화(logs/video/lvN_cell.mp4), 장마다의 시뮬 시각(lvN_cell.csv), 동작 기록(logs/lvN_events.csv, _picks.csv)을 맞춰
화면마다 지금 하는 일(①~⑤), 몇 단째인지, 집은 로터 수, 작업 시간을 얹고, 오른쪽 아래 칸에 세 실행의 작업 시간 막대를 그린다.
앞에 셀과 순서를 설명하는 장면 둘, 끝에 결과 표(logs/levels_model.csv: tools/levels.py가 만든다)를 붙인다.
실행: ~/isaacsim62_env/bin/python tools/level_video.py              -> logs/video/levels_3_6_9.mp4 (몇 분 걸린다)
      ~/isaacsim62_env/bin/python tools/level_video.py --still 300  -> 시뮬 300초의 한 장과 앞뒤 장면을 logs/video/levels_*.png로(배치 확인용)
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from layout import ROOT  # noqa: E402
from levels import COLORS, KINDS, LEVELS, clock, simulated  # noqa: E402  (막대 색과 숫자를 previews/20_levels.png와 같게)
from worktime import CAPTURE  # noqa: E402

SPEED, FPS = 8, 30  # 8배속
W, H, CW, CH, HEAD, BAND = 1920, 1080, 960, 540, 46, 70  # 화면, 칸, 칸 위 띠, 칸 아래 띠
CAPTION, CUT = 44, 15  # sim.py가 녹화 아래에 얹은 로그 한 줄(잘라 내고 새로 쓴다), 칸 높이를 맞추려고 위에서 자르는 줄 수
INSET = (10, 10, 418, 351)  # sim.py가 왼쪽 위에 얹는 손목 카메라 영상(1224 x 1024의 1/3)
BOLD, PLAIN = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
fonts = {}
# 실행이 끝난 뒤 보고 쓴 결론(결과 장면의 아래). 숫자는 기록에서 읽는다
TAKEAWAYS = ["결론: 상자가 3단에서 9단으로 높아져도 고른 공정이 끝까지 그대로 됩니다",
             "· 시도한 집기는 모두 성공 (71, 142, 214번). 못 집은 5개는 벽에 붙어 그리퍼가 들어갈 방향이 없어 건너뛴 로터",
             "· 단 하나를 비우는 시간이 3분 13초 ~ 3분 35초로 거의 같아서, 작업 시간은 단 수에 비례합니다",
             "· 9단은 처음 두 번 무너졌습니다: 시작 자세와 거치대로 가는 길이 더미에 걸림. 둘 다 고친 뒤 끝까지 비움",
             "· 상자마다 로터 153개면 고른 공정이 지금 공정보다 48% 빠릅니다 (6단 팔레트 15.7시간에서 8.2시간으로, 모델)"]


def font(size, bold=False):
    return fonts.setdefault((size, bold), ImageFont.truetype(BOLD if bold else PLAIN, size))


def ink(color):
    """색 위에 쓸 글자색: 밝은 바탕이면 검정."""
    r, g, b = (int(color[k : k + 2], 16) for k in (1, 3, 5))
    return "#111111" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "white"


STEPS = {
    "scan": ("① 찍기", "상자 위에서 손목 카메라로 찍고 로터 위치를 찾는 중"),
    "pick": ("② 로터 집기", "핀을 구멍에 넣고 벌려 잡아 로터 상자에 놓는 중"),
    "rotor->crate": ("③ 툴 교체", "로터 그리퍼를 거치대에 걸고 상자 그리퍼를 다는 중"),
    "move": ("④ 빈 상자 옮기기", "비운 상자를 빈 상자 팔레트에 쌓는 중"),
    "crate->rotor": ("⑤ 툴 교체", "상자 그리퍼를 걸고 로터 그리퍼로 돌아가는 중"),
}


class Run:
    """한 실행(N단): 녹화를 앞에서부터 읽으며 시뮬 시각 t의 장과 그때의 진행 상황을 준다."""

    def __init__(self, n):
        self.n, self.rotors = n, n * 6 * 4
        self.stamps = np.loadtxt(ROOT / f"logs/video/lv{n}_cell.csv", skiprows=1)
        # isaacsim62_env의 cv2는 동영상을 못 읽는 빌드라 ffmpeg로 푼다
        self.video = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(ROOT / f"logs/video/lv{n}_cell.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                      stdout=subprocess.PIPE)
        self.index, self.image = -1, None
        self.events = []
        for row in csv.DictReader(open(ROOT / f"logs/lv{n}_events.csv")):
            scan = row["kind"] == "scan" and float(row["shoot_s"]) > 0
            extra = CAPTURE - float(row["shoot_s"]) + float(row["vision_s"]) if scan else 0.0  # 작업 시간: sim.py와 같다
            self.events.append((row["kind"], int(row["crate"]), float(row["t0_s"]), float(row["t1_s"]), extra, row["note"]))
        self.end = self.events[-1][3]
        self.total = sum(simulated(n)[0].values())
        self.first_scan = next(e[3] for e in self.events if e[0] == "scan")

    def frame(self, t):
        while self.index + 1 < len(self.stamps) and (self.image is None or self.stamps[self.index + 1] <= t):
            data = self.video.stdout.read(1280 * 720 * 3)
            if len(data) < 1280 * 720 * 3:
                break
            self.index, self.image = self.index + 1, np.frombuffer(data, np.uint8).reshape(720, 1280, 3)
        return self.image

    def state(self, t):
        """(작업 시간 종류별, 지금 단계 키, 지금 단(1 = 맨 아래), 집은 수, 옮긴 상자 수, 툴 교체 수)."""
        work, step, level, picked, moved, changes = dict.fromkeys(KINDS, 0.0), None, self.n, 0, 0, 0
        for kind, crate, t0, t1, extra, note in self.events:
            if t0 > t:
                break
            level = crate // 6 + 1 if crate >= 0 else level
            step = note if kind == "change" else kind
            if t1 <= t:
                work[kind] += t1 - t0 + extra
                picked += kind == "pick" and note == "성공"
                moved += kind == "move"
                changes += kind == "change"
            else:
                work[kind] += t - t0
        return work, step, level, picked, moved, changes


def cell(run, t):
    """칸 하나: 위 띠(단 수, 작업 시간), 셀 화면, 아래 띠(지금 하는 일, 진행)."""
    view = cv2.resize(run.frame(t)[CUT : 720 - CAPTION], (CW, CH - HEAD), interpolation=cv2.INTER_AREA)
    tile = Image.new("RGB", (CW, CH), (28, 28, 28))
    tile.paste(Image.fromarray(np.ascontiguousarray(view)), (0, HEAD))
    draw = ImageDraw.Draw(tile, "RGBA")
    work, step, level, picked, moved, changes = run.state(t)
    done = t >= run.end
    draw.text((16, 8), f"{run.n}단: 상자 {run.n * 6}개, 로터 {run.rotors}개", font=font(27, True), fill="white")
    text = f"작업 시간 {clock(sum(work.values()))}"
    draw.text((CW - 16 - font(27, True).getlength(text), 8), text, font=font(27, True), fill="#ffd54f")
    if t >= run.first_scan and not done:  # 왼쪽 위의 작은 화면이 무엇인지
        x0, y1 = round(INSET[0] * CW / 1280), HEAD + round((INSET[3] - CUT) * (CH - HEAD) / (720 - CAPTION - CUT))
        draw.rectangle((x0, y1, x0 + 236, y1 + 26), fill=(0, 0, 0, 190))
        draw.text((x0 + 8, y1 + 3), "손목 카메라 화면", font=font(18, True), fill="white")
    name, about, color = ("끝", "모든 단을 비우고 빈 상자를 다 옮겼음", "#2e7d32") if done else ("준비", "로터와 상자가 자리 잡기를 기다리는 중", "#757575") if step is None else (*STEPS[step], COLORS["change" if "->" in step else step])
    draw.rectangle((0, CH - BAND, CW, CH), fill=(0, 0, 0, 185))
    width = font(25, True).getlength(name) + 26
    draw.rounded_rectangle((12, CH - BAND + 7, 12 + width, CH - BAND + 41), 8, fill=color)
    draw.text((25, CH - BAND + 10), name, font=font(25, True), fill=ink(color))
    draw.text((26 + width, CH - BAND + 11), about, font=font(23), fill="white")
    draw.text((14, CH - 26), f"지금 {level}단째 (맨 위 {run.n}단부터 비움)   집은 로터 {picked} / {run.rotors}   옮긴 빈 상자 {moved} / {run.n * 6}   툴 교체 {changes}번",
              font=font(19), fill="#e0e0e0")
    if done:
        box = (CW // 2 - 230, HEAD + 150, CW // 2 + 230, HEAD + 290)
        draw.rounded_rectangle(box, 16, fill=(20, 60, 20, 215))
        for text, size, y in (("끝", 40, box[1] + 18), (f"작업 시간 {clock(run.total)}", 32, box[1] + 76)):
            draw.text((CW // 2 - font(size, True).getlength(text) / 2, y), text, font=font(size, True), fill="white")
    return tile


LEGEND = [("scan", "① 찍기", "상자 위에서 찍고 로터 위치 찾기"), ("pick", "② 로터 집기", "핀을 넣어 잡고 로터 상자에 놓기"),
          ("change", "③ ⑤ 툴 교체", "거치대에서 그리퍼 바꿔 달기"), ("move", "④ 빈 상자 옮기기", "비운 상자를 빈 상자 팔레트로")]


def panel(runs, t):
    """오른쪽 아래 칸: 무엇을 보는지, 세 실행의 작업 시간 막대(색 = 하는 일), 색 설명."""
    tile = Image.new("RGB", (CW, CH), (250, 250, 250))
    draw = ImageDraw.Draw(tile)
    draw.text((28, 16), "상자를 3단, 6단, 9단으로 쌓았을 때", font=font(31, True), fill="#212121")
    draw.text((28, 60), "세 화면은 같은 순간입니다 (8배속). 단 수만 다르고 공정은 같습니다:", font=font(20), fill="#424242")
    draw.text((28, 86), "한 번 찍고 로터 6개까지 집기 + 빠른 동작, 상자마다 로터 4개", font=font(20), fill="#424242")
    scale = 600 / max(run.total for run in runs)
    for k, run in enumerate(runs):
        y = 130 + k * 58
        work = run.state(t)[0]
        draw.text((28, y + 5), f"{run.n}단", font=font(25, True), fill="#212121")
        x = 96
        for kind in KINDS:
            if work[kind] > 0:
                draw.rectangle((x, y, x + work[kind] * scale, y + 38), fill=COLORS[kind])
                x += work[kind] * scale
        draw.text((x + 12, y + 7), clock(sum(work.values())) + ("  끝" if t >= run.end else ""), font=font(23, True), fill="#2e7d32" if t >= run.end else "#212121")
    draw.text((28, 308), "막대 색 = 그동안 한 일", font=font(20, True), fill="#424242")
    for k, (kind, name, about) in enumerate(LEGEND):
        y = 340 + k * 34
        draw.rectangle((30, y + 3, 54, y + 27), fill=COLORS[kind])
        draw.text((66, y + 2), name, font=font(21, True), fill="#212121")
        draw.text((66 + 205, y + 3), about, font=font(20), fill="#424242")
    draw.text((28, 482), "한 단의 상자 6개를 다 비우면 ③ ④ ⑤ 를 차례로 하고 아래 단으로 내려갑니다.", font=font(19), fill="#424242")
    draw.text((28, 508), "손목 카메라 화면: 초록 동그라미 = 찾은 로터, 빨강 = 지금 집을 로터", font=font(19), fill="#424242")
    return tile


def title(draw, text, sub=None):
    draw.rectangle((0, 0, W, 84), fill=(28, 28, 28))
    draw.text((40, 14 if sub else 20), text, font=font(38, True), fill="white")
    if sub:
        draw.text((42, 58), sub, font=font(19), fill="#bdbdbd")


# 첫 장면에서 이름을 붙일 곳: (글, 화살표 끝 x, y(1280 x 676 녹화 좌표, 위에서 CUT을 자르기 전), 글 상자 x, y(같은 좌표)). 9단 첫 장을 보고 맞췄다
LABELS = [("로봇 (FANUC M-20iD/25)", 555, 300, 120, 290), ("툴 거치대: 상자 그리퍼가 걸려 있음", 578, 135, 100, 150),
          ("로터 그리퍼 (손목에 3D 카메라)", 812, 200, 905, 85), ("로터 놓는 상자", 745, 262, 905, 215),
          ("빈 상자 팔레트: 비운 상자를 쌓는 곳", 330, 520, 30, 410), ("들어오는 팔레트: 로터가 든 상자 9단", 760, 560, 950, 620)]


def intro_cell(run):
    """장면 1: 9단 실행의 첫 장에 셀의 구성 이름을 붙인다."""
    image = Image.new("RGB", (W, H), (28, 28, 28))
    frame = run.frame(0.0)[: 720 - CAPTION]
    run.video.kill()  # 첫 장만 쓴다
    scale = (H - 84) / frame.shape[0]
    shown = cv2.resize(frame, (round(frame.shape[1] * scale), H - 84), interpolation=cv2.INTER_AREA)
    left = (W - shown.shape[1]) // 2
    image.paste(Image.fromarray(np.ascontiguousarray(shown)), (left, 84))
    draw = ImageDraw.Draw(image, "RGBA")
    title(draw, "피킹 + 툴 교체 + 빈 상자 쌓기: 상자 3단, 6단, 9단 비교", "아래는 9단으로 시작하는 장면. 세 경우 모두 같은 셀, 같은 공정이고 들어오는 팔레트의 단 수만 다릅니다")
    for text, ax, ay, bx, by in LABELS:
        tip, at = (left + ax * scale, 84 + ay * scale), (left + bx * scale, 84 + by * scale)
        box = (at[0], at[1], at[0] + font(25, True).getlength(text) + 24, at[1] + 40)
        draw.line((tip, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)), fill="#ffeb3b", width=4)
        draw.ellipse((tip[0] - 7, tip[1] - 7, tip[0] + 7, tip[1] + 7), fill="#ffeb3b")
        draw.rounded_rectangle(box, 10, fill=(0, 0, 0, 205), outline="#ffeb3b", width=2)
        draw.text((box[0] + 12, box[1] + 6), text, font=font(25, True), fill="white")
    return image


def intro_steps():
    """장면 2: 한 단을 비우는 순서와 화면 보는 법."""
    image = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    title(draw, "한 단을 비우는 순서 (맨 위 단부터, 단마다 되풀이)")
    boxes = [("① 찍기", "상자 위에서 손목\n카메라로 찍고\n로터 위치 찾기", COLORS["scan"]), ("② 로터 집기", "핀을 구멍에 넣고\n벌려 잡아\n로터 상자에 놓기", COLORS["pick"]),
             ("③ 툴 교체", "로터 그리퍼를\n거치대에 걸고\n상자 그리퍼 달기", COLORS["change"]), ("④ 빈 상자 옮기기", "비운 상자 6개를\n빈 상자 팔레트에\n쌓기", COLORS["move"]),
             ("⑤ 툴 교체", "상자 그리퍼를\n걸고 로터\n그리퍼로", COLORS["change"])]
    for k, (name, about, color) in enumerate(boxes):
        x = 60 + k * 370
        draw.rounded_rectangle((x, 150, x + 300, 400), 18, fill=color)
        draw.text((x + 150 - font(30, True).getlength(name) / 2, 172), name, font=font(30, True), fill=ink(color))
        draw.multiline_text((x + 24, 232), about, font=font(25), fill=ink(color), spacing=10)
        if k < len(boxes) - 1:
            draw.polygon(((x + 310, 255), (x + 355, 275), (x + 310, 295)), fill="#616161")
    draw.text((60, 420), "①과 ②를 한 단의 상자 6개가 빌 때까지 되풀이 (한 번 찍으면 서로 6cm 넘게 떨어진 로터를 6개까지 집음)  →  ③ ④ ⑤  →  아래 단으로",
              font=font(24, True), fill="#212121")
    lines = ["무엇을 비교하나",
             "  들어오는 팔레트에 상자가 3단, 6단, 9단으로 쌓인 세 경우를, 같은 공정으로 끝까지 비웁니다.",
             "  노트북 메모리(15GB) 때문에 상자마다 로터를 4개만 넣었습니다. 실제 상자는 153개(3층)이고, 그 경우는 시간 모델로 계산해 끝에 적었습니다.",
             "",
             "화면 보는 법",
             "  칸마다 위 띠: 몇 단짜리인지와 지금까지의 작업 시간 (촬영 0.5초(가정)와 비전 계산 시간을 넣은 값)",
             "  칸마다 아래 띠: 지금 하는 일(①~⑤), 몇 단째인지, 집은 로터와 옮긴 빈 상자의 수",
             "  오른쪽 아래 칸: 세 경우의 작업 시간 막대. 색은 그동안 한 일입니다"]
    for k, line in enumerate(lines):
        bold = line and not line.startswith(" ")
        draw.text((60, 500 + k * 46), line, font=font(30 if bold else 25, bold), fill="#212121" if bold else "#424242")
    return image


def outro(runs):
    """마지막 장면: 결과 표와 결론."""
    model = {(int(r["levels"]), r["plan"]): sum(float(r[k]) for k in KINDS) for r in csv.DictReader(open(ROOT / "logs/levels_model.csv"))}
    image = Image.new("RGB", (W, H), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    title(draw, "결과: 상자 단 수에 따른 작업 시간")
    rows = [("", *(f"{run.n}단" for run in runs)),
            ("상자 / 로터 (시뮬)", *(f"{run.n * 6}개 / {run.rotors}개" for run in runs)),
            ("집은 로터 / 들어 있던 로터", *(f"{good} / {run.rotors}" + (f" (실패 {tried - good})" if tried > good else "")
                                       + (f" (벽 {run.rotors - tried})" if run.rotors > tried else "")
                                       for run in runs for _, _, good, tried in [simulated(run.n)])),
            ("작업 시간 (시뮬)", *(clock(run.total) for run in runs)),
            ("단 하나 평균 (시뮬)", *(clock(run.total / run.n) for run in runs)),
            ("상자마다 로터 153개면 (모델, 이 공정)", *(f"{model[run.n, '고른 공정'] / 3600:.1f}시간" for run in runs)),
            ("같은 팔레트, 지금 공정 (모델)", *(f"{model[run.n, '지금 공정'] / 3600:.1f}시간" for run in runs))]
    widths = (640, 380, 380, 380)
    for r, row in enumerate(rows):
        y, x = 130 + r * 70, 60
        if r == 0 or r == 5:
            draw.rectangle((60, y - 6, 60 + sum(widths), y + 58), fill="#e3f2fd" if r == 5 else "#eeeeee")
        for c, text in enumerate(row):
            draw.text((x + 16, y + 8), text, font=font(28, r == 0 or c == 0 or r == 5), fill="#212121")
            x += widths[c]
        draw.line((60, y + 58, 60 + sum(widths), y + 58), fill="#bdbdbd", width=2)
    for k, line in enumerate(TAKEAWAYS):
        draw.text((60, 650 + k * 48), line, font=font(27, k == 0), fill="#212121")
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--still", type=float, help="이 시뮬 시각의 한 장과 앞뒤 장면만 그림으로 남긴다")
    args = parser.parse_args()
    runs = [Run(n) for n in LEVELS]
    out = ROOT / "logs/video/levels_3_6_9.mp4"

    def compose(t):
        image = Image.new("RGB", (W, H))
        for k, run in enumerate(runs):
            image.paste(cell(run, t), (k % 2 * CW, k // 2 * CH))
        image.paste(panel(runs, t), (CW, CH))
        return image

    if args.still is not None:
        intro_cell(Run(LEVELS[-1])).save(out.with_name("levels_intro1.png"))
        intro_steps().save(out.with_name("levels_intro2.png"))
        compose(args.still).save(out.with_name("levels_still.png"))
        outro(runs).save(out.with_name("levels_outro.png"))
        print("그림:", *(out.with_name(f"levels_{name}.png") for name in ("intro1", "intro2", "still", "outro")))
        return
    film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for still, seconds in ((intro_cell(Run(LEVELS[-1])), 9), (intro_steps(), 12)):
        data = still.tobytes()
        for _ in range(seconds * FPS):
            film.stdin.write(data)
    last = max(run.end for run in runs)
    frames = int(last * FPS / SPEED) + 3 * FPS  # 마지막 실행이 끝나고 3초 더
    for k in range(frames):
        film.stdin.write(compose(k * SPEED / FPS).tobytes())
        if k % 600 == 0:
            print(f"  {k}/{frames}장", flush=True)
    data = outro(runs).tobytes()
    for _ in range(15 * FPS):
        film.stdin.write(data)
    film.stdin.close()
    print(f"영상: {out} (ffmpeg 종료 코드 {film.wait()}), 본편 {frames / FPS:.0f}초 + 앞 21초 + 끝 15초")


if __name__ == "__main__":
    main()
