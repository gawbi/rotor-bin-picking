"""받은 툴 홀더(tool_holder_v1, 치수는 가정값)에 우리 두 그리퍼가 실제로 앉는지: 앉힌 자세와 넣고 빼는 길의 간섭을 재서 previews/14_tool_holder_fit.png에 그린다.

실행: ~/isaacsim62_env/bin/python -I tools/tool_holder_fit.py      (Isaac Sim 불필요. 내려받은 STL을 읽으므로 -I)
좌표: TP 툴면 중심이 원점, +Z가 로봇 쪽, 커넥터가 -X (홀더와 상자 그리퍼 조립체의 좌표 그대로). 로터 그리퍼 부품은 (x, -y, 278 - z)로 옮긴다. 단위 mm.
"""

import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy import ndimage  # noqa: E402

DOWN = Path.home() / "Downloads"
PITCH = 0.5  # 홀더를 채우는 칸의 크기. 간섭 깊이는 이만큼 틀릴 수 있어서 CONTACT 미만은 맞닿은 것으로 본다
CONTACT = 1.0
FLIP = np.diag((1.0, -1.0, -1.0, 1.0))  # 로터 그리퍼 좌표(익스텐션 로봇면이 0, +Z가 핑거 쪽) -> TP 좌표
FLIP[2, 3] = 278.0


def zipped(archive, folder, names):
    with zipfile.ZipFile(DOWN / archive) as z:
        return {label: trimesh.load(io.BytesIO(z.read(f"{folder}/{name}.stl")), file_type="stl") for label, name in names.items()}


def rotor(names):
    return {label: trimesh.load(DOWN / f"01_rotor_gripper/parts/{name}.stl").apply_transform(FLIP) for label, name in names.items()}


holder = zipped("tool_holder_jig.zip", "tool_holder_v1_stl/stl", {"판·뒤판": "tool_holder_v1_bracket", "패드 -x": "tool_holder_v1_pad_nx", "패드 +x": "tool_holder_v1_pad_px", "키 -y": "tool_holder_v1_key_ny", "키 +y": "tool_holder_v1_key_py"})
TOOLS = {
    "상자 그리퍼": zipped("20261204_crate_gripper_assemble.zip", "crate-gripper-assemble/stl", {"TP": "02_JTCRA-40-TP-CN15", "플랜지": "01_flange_TP_AF30-50_v7", "그리퍼 본체": "04_AF30A-50", "훅": "05_AF30A-50_mount_hook_v5_E1", "패널": "06_AF30A-50_mount_panel_v5_E1"}),
    "로터 그리퍼": rotor({"TP": "03_JTCRA-40-TP-CN15", "플랜지": "04_flange_AF316_JTCRA40_v4", "그리퍼 본체": "05_AF316L-20_body", "조 +": "06_AF316L-20_jaw_plus", "조 -": "07_AF316L-20_jaw_minus", "핑거 R": "08_fingertip_JR_v25", "핑거 L": "09_fingertip_JL_v25"}),
}
robot = rotor({"MS": "02_JTCRA-40-MS-CN15", "익스텐션": "01_extension_200_M-20iD", "카메라 브라켓": "00_camera_bracket_M-20iD_5mm"})
MOVES = {  # 앉힌 자리에서 빼는 길(넣는 길은 그 반대)
    "위로 곧게 220": [(0, 0, s) for s in range(0, 221, 2)],
    "앞(-y)으로 곧게 250": [(0, -s, 0) for s in range(0, 251, 2)],
    "20 들고 앞(-y)으로 250": [(0, 0, s) for s in range(0, 21, 2)] + [(0, -s, 20) for s in range(0, 251, 2)],
}

solid = {}  # 홀더 부품 -> (칸 격자, 칸마다 겉에서 안으로 들어간 깊이 mm)
for label, mesh in holder.items():
    grid = mesh.voxelized(PITCH).fill()
    solid[label] = grid, ndimage.distance_transform_edt(np.pad(grid.matrix, 1))[1:-1, 1:-1, 1:-1] * PITCH  # 격자 바깥은 빈 곳이다. 안 덧대면 판 윗면에 얹힌 점이 판 두께만큼 파고든 것으로 나온다


def dig(points):
    """점마다 홀더 속으로 들어간 깊이(mm)와 그 홀더 부품."""
    deepest, which = np.zeros(len(points)), np.full(len(points), "", dtype=object)
    for label, (grid, depth) in solid.items():
        index = grid.points_to_indices(points)
        inside = ((index >= 0) & (index < grid.shape)).all(axis=1)
        here = np.zeros(len(points))
        here[inside] = depth[tuple(index[inside].T)]
        which[here > deepest] = label
        deepest = np.maximum(deepest, here)
    return deepest, which


def worst(points, path):
    """길을 따라 옮겼을 때 가장 깊은 간섭: (깊이 mm, 그때의 이동, 홀더 부품)."""
    found = (0.0, (0, 0, 0), "")
    for shift in path:
        deepest, which = dig(points + shift)
        if deepest.max() > found[0]:
            found = float(deepest.max()), shift, which[deepest.argmax()]
    return found


plate, _ = solid["판·뒤판"]
xs = np.arange(-84, 66.01, 0.5)
ys = np.arange(-60, 78.01, 0.5)


def gap(line, along):
    """판 두께 가운데(z -16)에서 툴 축을 지나는 줄을 따라, 축이 들어 있는 빈 구간의 양 끝."""
    empty = ~plate.is_filled(np.column_stack((*line, np.full(len(along), -16.0))))
    at = int(np.abs(along).argmin())
    assert empty[at], "툴 축 자리에 판이 있다"
    low = at - np.argmin(empty[at::-1]) + 1 if not empty[: at + 1].all() else 0
    high = at + np.argmin(empty[at:]) - 1 if not empty[at:].all() else len(along) - 1
    return along[low], along[high]


slot_x, slot_y = gap((xs, np.zeros(len(xs))), xs), gap((np.zeros(len(ys)), ys), ys)
print(f"홀더: 툴 축을 지나는 U슬롯 폭 x {slot_x[0]:.1f}~{slot_x[1]:.1f} ({slot_x[1] - slot_x[0] + 0.5:.1f} mm), 깊이 방향 y {slot_y[0]:.1f}~{slot_y[1]:.1f} (앞이 열려 있고 뒤는 y {slot_y[1]:.1f}에서 막힌다), 판 윗면 z -12")
cells = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
on_plate = plate.is_filled(np.column_stack((cells, np.full(len(cells), -12.4))))

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
VIEWS = (("위에서 본 모습 (x, y)", 0, 1), ("앞에서 본 모습 (x, z): 슬롯이 열린 쪽", 0, 2), ("옆에서 본 모습 (y, z)", 1, 2))
COLORS = {"TP": "#ffb74d", "플랜지": "#8d6e63", "그리퍼 본체": "#43a047", "훅": "#1e88e5", "패널": "#1e88e5", "조 +": "#00897b", "조 -": "#00897b", "핑거 R": "#1e88e5", "핑거 L": "#1e88e5"}
cloud = lambda mesh, count: np.asarray(trimesh.sample.sample_surface(mesh, count, seed=0)[0])  # noqa: E731
fig, axes = plt.subplots(len(TOOLS), 3, figsize=(20, 12.5), dpi=100)
for row, (name, parts) in enumerate(TOOLS.items()):
    print(f"\n== {name}")
    points = {label: cloud(mesh, 30000) for label, mesh in parts.items()}
    flange = parts["플랜지"].voxelized(PITCH).fill()
    under = flange.is_filled(np.column_stack((cells, np.full(len(cells), -11.6))))
    size = parts["플랜지"].extents
    rest = (under & on_plate).sum() * 0.25
    print(f"  플랜지 {size[0]:.0f} x {size[1]:.0f}: 밑면 {under.sum() * 0.25:.0f} mm² 중 판에 얹히는 넓이 {rest:.0f} mm²")
    block = parts["TP"].vertices[parts["TP"].vertices[:, 0] < -60]
    print(f"  커넥터 블록 폭 y {block[:, 1].min():.2f}~{block[:, 1].max():.2f} (키 안쪽 면 ±23.6)")
    seated = {label: dig(p) for label, p in points.items()}
    for label, (deepest, which) in seated.items():
        if deepest.max() >= CONTACT:
            print(f"  앉힌 자세: {label}이(가) {which[deepest.argmax()]}에 {deepest.max():.1f} mm 파고든다 (표면 점의 {np.mean(deepest >= CONTACT):.1%})")
    verdict = []
    for move, path in MOVES.items():
        hits = {label: worst(p, path) for label, p in points.items()}
        label = max(hits, key=lambda k: hits[k][0])
        depth, shift, part = hits[label]
        verdict.append(f"{move}: " + ("걸리지 않음" if depth < CONTACT else f"{label}이(가) {part}에 {depth:.0f} mm"))
        print(f"  {verdict[-1]}" + ("" if depth < CONTACT else f" (이동 {shift}일 때)"))
    for ax, (title, a, b) in zip(axes[row], VIEWS):
        for label, mesh in holder.items():
            p = cloud(mesh, 12000)
            ax.scatter(p[:, a], p[:, b], s=0.3, color="#b71c1c" if label == "판·뒤판" else "#ff6f00", alpha=0.35, linewidths=0)
        for label, mesh in robot.items():
            p = cloud(mesh, 6000)
            ax.scatter(p[:, a], p[:, b], s=0.2, color="#90a4ae", alpha=0.25, linewidths=0)
        for label, p in points.items():
            ax.scatter(p[::4, a], p[::4, b], s=0.3, color=COLORS[label], alpha=0.5, linewidths=0)
            bad = p[seated[label][0] >= CONTACT]
            ax.scatter(bad[:, a], bad[:, b], s=5, color="#d500f9", linewidths=0)
        ax.set_title(f"{name}: {title}", fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlim(-100, 100)
        ax.set_ylim((-100, 130) if b == 1 else (-170, 110))
        ax.grid(alpha=0.2)
    axes[row][0].text(0.01, 0.99, f"플랜지가 판에 얹히는 넓이 {rest:.0f} mm²\n" + "\n".join(verdict), transform=axes[row][0].transAxes, va="top", fontsize=8.5, bbox=dict(fc="white", ec="#999", alpha=0.9))

for label, mesh in robot.items():  # 빈 MS가 주차된 TP에 내려올 때 로봇 쪽이 홀더에 걸리는가
    depth, shift, part = worst(cloud(mesh, 30000), MOVES["위로 곧게 220"])
    print(f"\n로봇 쪽 {label}: 위로 곧게 220 -> " + ("걸리지 않음" if depth < CONTACT else f"{part}에 {depth:.1f} mm (이동 {shift})"))
fig.suptitle("받은 툴 홀더 v1에 우리 두 그리퍼를 앉힌 모습 (빨강·주황 = 홀더, 보라 = 홀더 속으로 파고든 곳, 회색 = 로봇에 남는 쪽)", fontsize=14)
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "previews/14_tool_holder_fit.png"
fig.savefig(out)
print(out)
