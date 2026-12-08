"""STL을 사진으로: STL마다 등각·위·앞 모습을 한 장에 그려 previews/ 에 PNG로 모은다.

실행: ~/isaacsim62_env/bin/python -I tools/preview_stl.py     (trimesh와 matplotlib가 그 환경에 있다)

그리는 방식은 01_rotor_gripper/scripts/render.py와 같다(보이는 면만, 먼 것부터 칠한다).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "previews"
GRIPPER = Path.home() / "Downloads/01_rotor_gripper"
Y_UP_TO_Z_UP = np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)), float)  # 과제 STL은 Y가 위다: (x, y, z) -> (x, -z, y)
# shortcut: 면이 이보다 많으면 넓은 면부터 이만큼만 그린다(도어는 189만 면이고 거의 다 손잡이의 자잘한 면이다).
# 무작위로 고르면 문짝 판을 이루는 큰 삼각형 몇 개가 빠져 문이 찢어져 보인다. 자잘한 부분이 뭉개지면 값을 올린다
MAX_FACES = 300_000
VIEWS = (("등각", 25, -55), ("위", 90, -90), ("앞", 0, -90))  # 이름, 올려다보는 각, 돌아선 각

WOOD, STEEL, YELLOW, DARK, BLUE = (0.72, 0.55, 0.35), (0.55, 0.60, 0.66), (0.95, 0.75, 0.05), (0.35, 0.35, 0.38), (0.25, 0.45, 0.80)
# (파일 이름, 제목, STL, Y가 위인가, 색, 과제 표의 크기 mm 또는 None)
ITEMS = [
    ("01_pallet", "팔레트", ROOT / "pallet.stl", True, WOOD, (1100, 1100, 120)),
    ("02_robot_base", "로봇 받침대", ROOT / "robot_base.stl", True, STEEL, (600, 600, 410)),
    ("03_safety_fence", "안전 펜스", ROOT / "safety_fence.stl", True, YELLOW, (75, 1025, 2100)),
    ("04_safety_fence_door", "안전 펜스 도어", ROOT / "safety_fance_door.stl", True, YELLOW, (162.59, 1025, 2150)),
    ("05_rotor", "로터 (gear_part.stl)", Path.home() / "my_lite6_lab/binpick_stl/gear_part.stl", False, DARK, None),
    ("06_crate", "노란 상자", Path.home() / "lite6_project/assets/yellow_crate.stl", False, YELLOW, None),
    ("07_gripper_assembly", "로터 그리퍼 조립체", GRIPPER / "assembly/assembled.stl", False, BLUE, None),
    *((f"08_gripper_{p.stem}", f"그리퍼 부품 {p.stem}", p, False, BLUE, None) for p in sorted((GRIPPER / "parts").glob("*.stl"))),
]


def draw(ax, mesh, color, elevation, azimuth):
    e, a = np.radians(elevation), np.radians(azimuth)
    toward = np.array((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)))  # 물체에서 눈 쪽으로
    right = np.array((-np.sin(a), np.cos(a), 0.0))
    up = np.cross(toward, right)
    light = toward * 0.6 + up * 0.5 + right * 0.3
    light /= np.linalg.norm(light)
    seen = np.flatnonzero(mesh.face_normals @ toward > -1e-3)
    if len(seen) > MAX_FACES:
        seen = seen[np.argsort(mesh.area_faces[seen])[-MAX_FACES:]]
    tri, normal = mesh.triangles[seen], mesh.face_normals[seen]
    order = np.argsort((tri @ toward).mean(axis=1))
    shade = np.clip(np.outer(0.30 + 0.70 * np.clip(normal @ light, 0, 1), color), 0, 1)[order]
    ax.add_collection(PolyCollection(np.stack((tri @ right, tri @ up), -1)[order], facecolors=shade, edgecolors=shade, linewidths=0.15))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")


if __name__ == "__main__":
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False  # 나눔고딕에는 유니코드 빼기 기호가 없다
    OUT.mkdir(exist_ok=True)
    parts = []
    for name, title, path, y_up, color, expected in ITEMS:
        mesh = trimesh.load(path, force="mesh", process=False)
        if y_up:
            mesh.apply_transform(np.vstack((np.column_stack((Y_UP_TO_Z_UP, np.zeros(3))), (0, 0, 0, 1))))
        size = mesh.extents
        if expected:  # 과제 표와 다르면 단위나 축을 잘못 읽은 것이다
            assert np.allclose(size, expected, atol=0.5), f"{path.name}: 크기 {size.round(2)} mm가 과제 표 {expected}와 다르다"
        fig, axes = plt.subplots(1, len(VIEWS), figsize=(15, 6), dpi=130)
        for ax, (view, elevation, azimuth) in zip(axes, VIEWS):
            draw(ax, mesh, color, elevation, azimuth)
            ax.set_title(view, fontsize=11)
        capped = f" (그림에는 면 {MAX_FACES:,}개만)" if len(mesh.faces) > MAX_FACES else ""
        fig.suptitle(f"{title}   {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm (X × Y × Z, Z가 위)   삼각형 {len(mesh.faces):,}개{capped}", fontsize=13)
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        assert (OUT / f"{name}.png").stat().st_size > 5000, f"{name}.png가 비어 있다"
        print(f"{name}.png  {size.round(1).tolist()} mm  {len(mesh.faces):,} faces", flush=True)
        if name.startswith("08_"):
            parts.append((path.stem, mesh, size))
    # 그리퍼 부품 10개를 한 장에. 칸마다 배율이 다르므로 크기와 조립 위치(Z)를 제목에 적는다
    fig, axes = plt.subplots(2, 5, figsize=(22, 10), dpi=130)
    for ax, (stem, mesh, size) in zip(axes.ravel(), parts):
        draw(ax, mesh, BLUE, 25, -55)
        ax.set_title(f"{stem}\n{size[0]:.0f} × {size[1]:.0f} × {size[2]:.0f} mm   Z {mesh.bounds[0][2]:.0f} ~ {mesh.bounds[1][2]:.0f}", fontsize=10)
    fig.suptitle("로터 그리퍼 부품 (01_rotor_gripper/parts). 00이 로봇 쪽이고 08, 09가 핀 끝이다. Z는 조립했을 때의 위치(mm)", fontsize=14)
    fig.savefig(OUT / "09_gripper_parts.png", bbox_inches="tight")
    print(f"끝: {OUT} 에 {len(ITEMS) + 1}장")
