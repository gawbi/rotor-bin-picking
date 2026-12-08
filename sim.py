"""로터 빈 피킹 셀 (Isaac Sim 6.2).

    받침대 위의 M-20iD/25 + 로터 그리퍼, 팔레트 위의 노란 상자 8개(로터가 구멍을 위로 하고 층층이), 안전 펜스 12장 + 도어 2장.
    손목의 Zivid로 상자를 찍고(zivid.py) -> 깊이에서 6D 자세를 찾고(vision.py) -> 육각 핀을 구멍에 넣고 벌려 집어(arm.py) -> 옆의 빈 상자에 놓는다.

실행: ./run.sh [옵션]        (assets/ 가 없으면 먼저 build_assets.py)
    ./run.sh --headless --no-eye --picks 10              동작과 파지만 검증(정답 자세로 집는다)
    ./run.sh --headless --picks 30 --capture logs/shots  비전으로 집고, 스캔마다 카메라 영상을 저장
    ./run.sh --headless --dataset data/rotor --frames 50 집지 않고 데이터셋만 모은다(RGB, 깊이, 마스크, 정답 자세)
집을 때마다 logs/picks.csv에 추정 자세와 정답의 차이, 결과를 남긴다.
"""

import argparse
import csv
import subprocess
import time
import traceback
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--crates", type=int, default=1, help="로터를 채울 상자 수(1~8). 나머지 상자는 비워 둔다")
parser.add_argument("--layers", type=int, default=3, help="상자당 층수(한 층 51개, 최대 6)")
parser.add_argument("--mess", type=int, default=0, help="상자마다 이만큼을 위에 아무렇게나 떨어뜨린다(세워지거나 기운 로터)")
parser.add_argument("--picks", type=int, default=10, help="이만큼 집기를 시도하면 끝낸다")
parser.add_argument("--no-eye", action="store_true", help="카메라 없이 시뮬레이터의 정답 자세로 집는다(비전 실패와 동작 실패를 가른다)")
parser.add_argument("--noise", type=float, default=0.0, metavar="MM", help="깊이에 Zivid 유사 잡음(0.6m에서의 표준편차 mm)과 결손을 넣는다. 0이면 깨끗한 깊이")
parser.add_argument("--err-mm", type=float, default=0.0, metavar="MM", help="카메라 위치를 이만큼 틀리게 안다(핸드아이 캘리브레이션 오차)")
parser.add_argument("--friction", type=float, default=0.3, help="로터와 핀의 마찰계수(오일 묻은 금속은 0.1~0.15)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--capture", type=Path, help="스캔할 때마다 카메라의 컬러와 깊이, 셀 전체 화면을 이 폴더에 저장한다")
parser.add_argument("--dataset", type=Path, help="집지 않고, 장면을 바꿔 가며 이 폴더에 데이터셋을 모은다")
parser.add_argument("--frames", type=int, default=50, help="--dataset으로 모을 장수")
parser.add_argument("--video", type=Path, help="셀 화면을 이 mp4 파일로 녹화한다(왼쪽 위에 마지막 Zivid 영상, 아래에 진행 상황 한 줄)")
# 아래 넷은 특정 상황(엣지케이스)을 일부러 만들 때 쓴다
parser.add_argument("--near", metavar="X,Y", help="상자 좌표(mm)의 이 자리에서 가까운 로터부터 집는다")
parser.add_argument("--gone", type=int, default=0, help="맨 위층에서 이만큼을 아무 데서나 빼고 시작한다")
parser.add_argument("--crate-off", type=float, default=0.0, metavar="MM", help="첫 상자를 Y로 이만큼 밀어 놓는다. 프로그램은 모른다(상자 위치 오차)")
parser.add_argument("--close", action="store_true", help="녹화 화면을 첫 상자 가까이로 잡는다")
parser.add_argument("--title", default="", help="녹화 화면 위에 얹는 제목")
args = parser.parse_args()
assert 1 <= args.crates <= 8 and 1 <= args.layers <= 6

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# Kit이 뜬 뒤에만 임포트할 수 있다.
import cv2  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.core.rendering_manager import ViewportManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import vision  # noqa: E402
from arm import Arm, Unreachable  # noqa: E402
from kinematics import frame, pose, quat_to_rot, rot  # noqa: E402
from layout import ASSETS, CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, CRATES, DROP, EYE_K, INSERT, LEANS, PALLET, ROOT, ROTOR_T, back, fence, grasp, jaw_clear, nest, scan, top_of  # noqa: E402
from zivid import SIGMA, Dataset, Zivid, degrade  # noqa: E402

DT = 1.0 / 60.0  # 화면 한 프레임에 흐르는 시뮬레이션 시간. 로봇 프로그램도 이 주기로 돈다
PHYSICS_DT = 1.0 / 240.0  # 좁은 구멍 안의 접촉이 안정적인 주기(~/my_lite6_lab/real2sim/pick_sim.py에서 쓰던 값)
LIFT = 0.10  # 집기 전후에 핀 끝이 머무는 높이(상자 테두리 위)
PARKED = np.array((4.0, 4.0, 0.02))  # 장면에서 뺀 로터를 눕혀 두는 곳(펜스 밖 바닥)
rng = np.random.default_rng(args.seed)
assert (ASSETS / "rotor.usd").exists(), "에셋이 없습니다. 먼저 build_assets.py를 돌립니다."

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")


def look(name, color, metallic=0.0, roughness=0.5):
    """겉모습 재질(/World/Looks 아래). 돌려주는 것은 (재질, 셰이더): 데이터셋을 모을 때 셰이더 값을 바꾼다."""
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material, shader


def place(path, asset, at, paint=None):
    """assets/<asset>.usd를 월드 자세 at에 놓는다. PhysX가 강체 자세를 translate + orient로 쓰므로 처음부터 그 형식으로 둔다."""
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(ASSETS / f"{asset}.usd"))
    x, y, z, w = Rotation.from_matrix(at[:3, :3]).as_quat()
    UsdGeom.Xformable(prim).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*at[:3, 3].tolist()))
    UsdGeom.Xformable(prim).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
    if paint:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(paint[0])
    return prim


# ── 셀 ────────────────────────────────────────────────────────────────────────
# 바닥: 충돌은 무한 평면이 맡고 보이는 것은 얇은 판이다
UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/World/Ground").GetPrim())
UsdGeom.Plane(stage.GetPrimAtPath("/World/Ground")).CreateAxisAttr("Z")
UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()
floor = UsdGeom.Cube.Define(stage, "/World/Floor")
floor.CreateSizeAttr(1.0)  # 기본값은 변 길이 2다
floor.AddTranslateOp().Set(Gf.Vec3d(0.5, 0, -0.01))
floor.AddScaleOp().Set(Gf.Vec3f(8, 8, 0.02))
UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(look("concrete", (0.42, 0.42, 0.4), 0.0, 0.8)[0])
sky = UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(300)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(800)
sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))

yellow, steel = look("yellow", (0.95, 0.72, 0.05)), look("rotor", (0.4, 0.41, 0.43), 1.0, 0.4)
paint = look("paint", (0.3, 0.32, 0.35), 0.3)
place("/World/Pedestal", "robot_base", np.eye(4), paint)
place("/World/Pallet", "pallet", pose((*PALLET, 0)), look("pallet", (0.1, 0.2, 0.45)))
for k, (kind, x, y, yaw) in enumerate(fence()):
    place(f"/World/Fence/p{k:02d}", kind, pose((x, y, 0), rot((0, 0, 1), yaw)), yellow)
ACTUAL = [crate @ pose((0, args.crate_off / 1000 if k == 0 else 0, 0)) for k, crate in enumerate(CRATES)]  # 상자가 실제로 놓인 자리. 프로그램은 CRATES로 안다
for k, crate in enumerate(ACTUAL):
    place(f"/World/Crates/c{k}", "crate", crate, yellow)
place("/World/Drop/crate", "crate", DROP, yellow)
stand = UsdGeom.Cube.Define(stage, "/World/Drop/stand")  # 빈 상자를 올려 둔 받침
stand.CreateSizeAttr(1.0)
stand.AddTranslateOp().Set(Gf.Vec3d(DROP[0, 3], DROP[1, 3], DROP[2, 3] / 2))
stand.AddScaleOp().Set(Gf.Vec3f(0.5, 0.35, float(DROP[2, 3])))
UsdPhysics.CollisionAPI.Apply(stand.GetPrim())
UsdShade.MaterialBindingAPI.Apply(stand.GetPrim()).Bind(paint[0])

# ── 로터 ──────────────────────────────────────────────────────────────────────
PER_CRATE = args.layers * 51 + args.mess


def arrange(layers, gone=0):
    """로터 전부의 월드 자세(N x 4 x 4). 상자마다 layers층을 쌓고, 맨 위층에서 gone개를 빼고, --mess개를 위에 아무렇게나 띄워 둔다. 남는 것은 펜스 밖에 눕혀 둔다."""
    out = np.tile(np.eye(4), (args.crates * PER_CRATE, 1, 1))
    out[:, :3, 3] = PARKED + np.column_stack((np.arange(len(out)) % 40 * 0.045, np.arange(len(out)) // 40 * 0.045, np.zeros(len(out))))
    for c in range(args.crates):
        spots = nest(layers, rng)
        spots = np.delete(spots, len(spots) - 51 + rng.choice(51, gone, replace=False), axis=0)
        mine = out[c * PER_CRATE : (c + 1) * PER_CRATE]
        mine[: len(spots)] = [ACTUAL[c] @ pose(spot[:3], rot((0, 0, 1), spot[3])) for spot in spots]
        for m in range(args.mess):  # 위에서 하나씩 떨어진다
            xy = rng.uniform(-1, 1, 2) * (np.array(CRATE_INNER) / 2 - 0.04)
            mine[args.layers * 51 + m] = ACTUAL[c] @ pose((*xy, CRATE_FLOOR + layers * 0.0145 + 0.03 + 0.03 * m), Rotation.random(random_state=rng).as_matrix())
    return out


UsdGeom.Scope.Define(stage, "/World/Rotors")
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Rotors")).Bind(steel[0])
paths = [f"/World/Rotors/r_{n:04d}" for n in range(args.crates * PER_CRATE)]
for path, at in zip(paths, arrange(args.layers, args.gone)):
    place(path, "rotor", at)
grip = UsdShade.Material.Define(stage, "/World/Looks/grip")  # 로터와 핀의 마찰
friction = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
friction.CreateStaticFrictionAttr(args.friction)
friction.CreateDynamicFrictionAttr(args.friction)
friction.CreateRestitutionAttr(0.0)
grippy = lambda prim: UsdShade.MaterialBindingAPI.Apply(prim).Bind(grip, UsdShade.Tokens.weakerThanDescendants, "physics")  # noqa: E731
grippy(stage.GetPrimAtPath("/World/Rotors"))

arm = Arm(stage)
eye = None if args.no_eye and not args.dataset else Zivid(stage)
app.update()
while is_stage_loading():
    app.update()
arm.finish_stage(stage, grippy)

scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr("TGS")
ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=np.array((1.85, -1.8, 2.3)), target=np.array((0.6, -0.1, 0.3)))  # 펜스 안쪽 구석 위에서
if args.video:  # 녹화는 창에 보이는 화면을 그대로 받는다(따로 렌더하지 않는다)
    import omni.replicator.core as rep

    if args.close:  # 겨누는 자리(--near, 없으면 상자 가운데)를 상자 안쪽 위에서 가까이 들여다본다. 바깥쪽에서 보면 벽에 가린다
        spot = np.array((*(np.array(args.near.split(","), float) / 1000 if args.near else (0.0, 0.0)), 0.04))
        inward = -spot[:2] / np.linalg.norm(spot[:2]) if np.linalg.norm(spot[:2]) > 0.02 else np.array((0.95, 0.3))
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=(CRATES[0] @ (*(spot[:2] + 0.27 * inward), 0.36, 1))[:3], target=(CRATES[0] @ (*spot, 1))[:3])
        sky.Set(1500)  # 상자 안은 그늘이라 주변광을 올린다
    else:  # 집는 상자, 놓는 상자, 팔이 함께 보이게
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=np.array((2.0, -1.75, 1.65)), target=np.array((0.4, -0.4, 0.55)))
    screen = rep.AnnotatorRegistry.get_annotator("rgb")
    screen.attach([get_active_viewport().render_product_path])
    font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 24)
SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
app_utils.play()
app.update()

rotors = RigidPrim(paths)
arm.connect()
frames = 0
arm.dt, arm.clock = DT, lambda: frames * DT
for _ in range(10):  # 관절을 home으로 옮긴 것이 링크 위치에 반영되려면 물리가 몇 걸음 돌아야 한다
    app.update()
# URDF로 푼 기구학이 이 USD와 맞는지 움직이기 전에 확인한다. 어긋나면 모든 자세가 틀린다.
arm.check("J6_link", RigidPrim(next(p for p in arm.art.link_paths[0] if p.endswith("/J6_link"))).get_world_poses()[0].numpy()[0])


def truth():
    """로터 전부의 지금 월드 자세(N x 4 x 4)."""
    positions, quats = (a.numpy() for a in rotors.get_world_poses())
    return np.array([pose(p, quat_to_rot(q)) for p, q in zip(positions, quats)])


def within(points, box, size, top):
    """월드 점들(N x 3)이 상자 box 안(높이 top까지)에 있는가."""
    local = (points - box[:3, 3]) @ box[:3, :3]
    return (np.abs(local[:, :2]) < np.array(size) / 2).all(axis=1) & (local[:, 2] > 0) & (local[:, 2] < top)


# ── 집는 순서 ─────────────────────────────────────────────────────────────────
def pick_order(found, crate, last):
    """찾은 로터들을 집어 볼 순서대로 늘어놓는다.

    found: [(윗면 좌표 4x4(월드), 노출 비율 0..1, 점수 0..1), ...]    vision.find()의 결과
    crate: 상자의 월드 자세 4x4 (np.linalg.inv(crate) @ 윗면 좌표 로 상자 좌표를 얻는다. 벽은 x = ±0.1775, y = ±0.1136)
    last:  바로 앞에 집은 자리(월드 xyz) 또는 None
    돌려주는 것: found의 원소들을 집어 볼 순서로 늘어놓은 목록(빼도 된다)

    TODO(human): 이 정책을 정해 주세요. 지금은 "높은 것부터"만 있다.
    """
    return sorted(found, key=lambda item: -item[0][2, 3])


def choose(top, crate):
    """윗면 좌표 top의 로터를 집을 (툴 자세, 조가 육각의 변에 맞춰졌는가, 툴을 기울인 각). 벽에 걸리거나 닿지 못해서 집을 방법이 없으면 (None, False, 0.0).

    육각 구멍의 변에 맞는 세 방향을 먼저 보고, 다 벽에 걸리면 벽과 나란한 방향으로 잡는다(핀의 모서리가 구멍의 두 변에 걸친다).
    그래도 걸리면(모서리) 조를 한 벽과 나란히 둔 채 툴을 다른 벽 반대쪽으로 기울여 비스듬히 들어간다.
    """
    local = np.linalg.inv(crate) @ top
    yaw = np.arctan2(local[1, 0], local[0, 0])  # 상자 좌표에서 윗면 X축(육각의 한 변)의 방향
    upright = [(yaw + k * np.pi / 3, True, 0.0) for k in range(3)] + [(0.0, False, 0.0), (np.pi / 2, False, 0.0)]
    leaning = [(angle, False, lean) for lean in LEANS for angle in np.radians((0, 90, 180, 270))]
    for angle, aligned, lean in upright + leaning:
        if jaw_clear(local[:2, 3], angle, local[2, 3], lean=lean):
            target = arm.prefer(grasp(top, angle - yaw, lean), LIFT + CRATE_SIZE[2] - (local[2, 3] - INSERT))
            if target is not None:
                return target, aligned, lean
    return None, False, 0.0


# ── 녹화 ──────────────────────────────────────────────────────────────────────
caption, inset, film = "", None, None  # 화면 아래의 진행 상황 한 줄, 왼쪽 위의 마지막 Zivid 영상, 인코더(ffmpeg)


def say(text):
    """진행 상황 한 줄: 터미널에 찍고, 녹화 중이면 화면 아래에도 얹는다."""
    global caption
    caption = text
    print(text, flush=True)


def marked(rgb, seen_from, found, chosen):
    """Zivid 컬러 영상에 찾은 로터(초록)와 집을 로터(빨강)를 그려 1/3 크기로 줄인다. seen_from은 자세를 찾을 때 쓴 카메라 자세다."""
    image = np.ascontiguousarray(rgb)
    for top, color, thick in [(item[0], (0, 255, 0), 3) for item in found] + [(chosen, (255, 0, 0), 8)]:
        u, v, w = EYE_K @ (np.linalg.inv(seen_from) @ top[:, 3])[:3]
        cv2.circle(image, (round(u / w), round(v / w)), 24, color, thick)
    return cv2.resize(image, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)


def record():
    """녹화 한 장: 셀 화면 + 마지막 Zivid 영상(왼쪽 위) + 진행 상황 한 줄(아래)."""
    global film
    image = np.array(screen.get_data())[..., :3]
    if image.ndim != 3 or image.shape[0] < 100:
        return  # 첫 프레임이 아직 오지 않았다
    image = np.ascontiguousarray(image[: image.shape[0] // 2 * 2, : image.shape[1] // 2 * 2])  # H.264는 짝수 크기만 받는다
    if film is None:
        film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{image.shape[1]}x{image.shape[0]}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.video)], stdin=subprocess.PIPE)
        film.size = image.shape
    if image.shape != film.size:
        return  # 창 크기를 바꾸면 그동안은 찍지 않는다
    if inset is not None:
        top = 54 if args.title else 10
        image[top : top + inset.shape[0], 10 : 10 + inset.shape[1]] = inset
    for text, row in [(caption, image.shape[0] - 44)] + ([(args.title, 0)] if args.title else []):
        strip = Image.new("RGB", (image.shape[1], 44), (20, 20, 20))
        ImageDraw.Draw(strip).text((14, 7), text, font=font, fill=(255, 255, 255))
        image[row : row + 44] = np.asarray(strip)
    film.stdin.write(image.tobytes())


# ── 로봇 프로그램 ─────────────────────────────────────────────────────────────
log, shots = [], 0


def picking():
    global shots, inset
    yield from arm.wait(1.5)  # 로터가 가라앉기를 기다린다
    wrong = pose(Rotation.random(random_state=rng).apply((args.err_mm / 1000, 0, 0)))  # 카메라 위치를 틀리게 아는 만큼(툴에 고정된 오차)
    drop_at, last = DROP[:3, 3] + (0, 0, CRATE_SIZE[2] + 0.06), None  # 놓을 때의 핀 끝. 옮기는 내내 테두리보다 60mm 넘게 높다(옆에서 벽을 치면 손목이 비틀린다)
    for c, crate in enumerate(CRATES[: args.crates]):
        skip = []  # 이 상자에서 집다가 실패한 자리들
        while len(log) < args.picks:
            tool, seen_from = scan(crate)
            yield from arm.reach(tool)
            actual = truth()
            tops = np.array([top_of(T) for T in actual])
            if eye:
                eye.look(seen_from)  # 손목에 달린 카메라가 있을 자리. 카메라 프림은 팔에 붙이지 않고 그 자리에 옮겨 놓는다
                shot = yield from eye.shoot()
                depth = degrade(shot["depth"], shot["rgb"], rng, args.noise / 1000) if args.noise else shot["depth"]
                found = [] if args.no_eye else vision.find(depth, EYE_K, seen_from @ wrong, crate)
                if args.capture:
                    cv2.imwrite(str(args.capture / f"scan{shots:03d}_rgb.png"), shot["rgb"][..., ::-1])
                    near, far = depth[depth > 0].min(), depth.max()
                    cv2.imwrite(str(args.capture / f"scan{shots:03d}_depth.png"), cv2.applyColorMap(np.where(depth > 0, 255 - 235 * (depth - near) / (far - near), 0).astype(np.uint8), cv2.COLORMAP_TURBO))
                    capture_viewport_to_file(get_active_viewport(), str(args.capture / f"scan{shots:03d}_cell.png"))
                shots += 1
                say(f"[{arm.clock():7.1f}s] 스캔 {shots}: 상자 {c}에서 로터 {len(found)}개의 자세를 찾았다")
            if args.no_eye:  # 정답 자세에서: 이 상자 안의 맨 위층 가운데 구멍이 위를 보는 것
                inside = within(tops[:, :3, 3], crate, CRATE_INNER, CRATE_SIZE[2] + 0.05) & (tops[:, 2, 2] > np.cos(vision.MAX_TILT))
                found = [(T, 1.0, 1.0) for T in tops[inside] if T[2, 3] > tops[inside, 2, 3].max() - 0.005]
            found = [item for item in found if all(np.linalg.norm(item[0][:2, 3] - spot[:2]) > 0.01 for spot in skip)]
            target = None
            order = pick_order(found, crate, last)
            if args.near:  # 시험용: 정한 자리에서 가까운 것부터
                order = sorted(order, key=lambda item: np.linalg.norm((np.linalg.inv(crate) @ item[0])[:2, 3] - np.array(args.near.split(","), float) / 1000))
            for top, exposed, score in order:
                target, aligned, lean = choose(top, crate)
                if target is not None:
                    break
                skip.append(top[:3, 3])
                say(f"[{arm.clock():7.1f}s] 상자 {c}: 벽에 걸려 집을 방법이 없는 로터가 있다. 건너뛴다")
            if target is None:
                say(f"[{arm.clock():7.1f}s] 상자 {c}: 집을 것이 없다(찾은 것 {len(found)}개). 다음 상자로")
                break
            n = int(np.linalg.norm(tops[:, :3, 3] - top[:3, 3], axis=1).argmin())  # 겨눈 로터(정답에서 가장 가까운 것)
            off = vision.errors(top, tops[n])
            if args.video and eye:
                inset = marked(shot["rgb"], seen_from @ wrong, found, top)
            lift = LIFT + CRATE_SIZE[2] - (np.linalg.inv(crate) @ target)[2, 3]  # 핀 끝이 테두리 위 LIFT에 올 때까지
            yield from arm.reach(back(target, lift))
            yield from arm.movel(back(target, 0.03), speed=0.3)
            arrived = yield from arm.movel(target, speed=0.05)  # 마지막 30mm는 천천히 넣는다
            width = (yield from arm.grip()) if arrived else 0.0
            result = "막힘" if not arrived else "헛집음" if not arm.holding else None
            if result:
                yield from arm.release()
                skip.append(top[:3, 3])
            # 기울여 들어갔으면 뺄 때는 곧게 위로 뺀다. 기운 축을 따라 빼면 로터가 옆으로 움직여 이웃에 걸린다
            yield from arm.movel(pose((0, 0, lift)) @ target if lean else back(target, lift), speed=0.2)
            if not result:
                slipped = arm.measured()[1] > width + 0.0004  # 들어 올리는 사이에 조가 더 벌어졌다
                yield from arm.reach(frame((0, 0, -1), (0, 1, 0), drop_at + (*rng.uniform(-1, 1, 2) * (0.10, 0.05), 0)))
                yield from arm.release()
                yield from arm.wait(0.4)
                landed = within(truth()[n : n + 1, :3, 3], DROP, CRATE_SIZE[:2], 0.3)[0]
                result = "성공" if landed else "놓침" if slipped else "떨어뜨림"  # 놓는 상자에 들어갔는가로 판정한다. 놓침 = 들어 올리다가, 떨어뜨림 = 옮기다가
                if not landed:
                    skip.append(top[:3, 3])  # 같은 자리에 그대로 있으면 다시 집지 않는다(움직였으면 한 번 더 본다). 없으면 놓치는 로터를 끝없이 다시 집는다
                last = top[:3, 3]
            log.append((len(log), round(arm.clock(), 1), c, n, round(off[0] * 1000, 3), round(off[1] * 1000, 3), round(np.degrees(off[2]), 2), round(np.degrees(off[3]), 2), round(exposed, 3), round(score, 3), int(aligned), round(np.degrees(lean)), round(width * 1000, 2), result))
            say(f"[{arm.clock():7.1f}s] 집기 {len(log)}: 상자 {c} 로터 {n} -> {result}  (추정 오차 옆 {off[0] * 1000:.2f} mm, yaw {np.degrees(off[3]):.1f}도, 벌림 {width * 1000:.2f} mm{f', 툴 기울임 {np.degrees(lean):.0f}도' if lean else ''})")
    yield from arm.movej(arm.home)


def collecting():
    """집지 않고 데이터셋만 모은다. 장마다 층수, 빈자리, 조명, 로터의 광택, 카메라 자리를 바꾼다. 로봇은 대기 자세에 서 있다(카메라는 손목 자리에 따로 옮겨 놓는다)."""
    data = Dataset(args.dataset)
    for shot_number in range(args.frames):
        layers = int(rng.integers(1, args.layers + 1))
        spots = arrange(layers, gone=int(rng.integers(0, 45)))
        quats = Rotation.from_matrix(spots[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
        rotors.set_world_poses(positions=spots[:, :3, 3].astype(np.float32), orientations=quats.astype(np.float32))
        rotors.set_velocities(np.zeros((len(spots), 3), np.float32), np.zeros((len(spots), 3), np.float32))
        yield from arm.wait(1.5 if args.mess else 0.8)  # 가라앉기를 기다린다
        sky.Set(float(rng.uniform(50, 600)))  # 주변광: 어두운 셀 ~ 밝은 공장
        eye.lamp.Set(float(rng.uniform(0.7e5, 3e5)))  # 프로젝터 밝기(노출)
        steel[1].GetInput("roughness").Set(float(rng.uniform(0.2, 0.6)))  # 오일이 묻으면 매끈하고, 마르면 거칠다
        steel[1].GetInput("diffuseColor").Set(Gf.Vec3f(*(rng.uniform(0.3, 0.55) * np.array((1.0, 1.02, 1.06))).tolist()))
        crate = CRATES[int(rng.integers(args.crates))]
        jitter = pose((*rng.uniform(-0.03, 0.03, 2), rng.uniform(-0.08, 0.08)), Rotation.from_euler("xyz", (*rng.uniform(-5, 5, 2), rng.uniform(-10, 10)), degrees=True).as_matrix())
        seen_from = scan(crate)[1] @ jitter
        eye.look(seen_from)
        shot = yield from eye.shoot()
        count = data.add(shot, degrade(shot["depth"], shot["rgb"], rng, (args.noise / 1000) or SIGMA), seen_from, truth())
        print(f"[DATA] {shot_number + 1}/{args.frames}: {layers}층, 보이는 로터 {count}개", flush=True)


for folder in (args.capture, ROOT / "logs", args.video and args.video.parent):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
program = collecting() if args.dataset else picking()
timeline = omni.timeline.get_timeline_interface()
print(f"[SIM] READY: 로터 {len(paths)}개", flush=True)
started = time.time()
try:
    while app.is_running():
        app.update()
        if not timeline.is_playing():
            continue  # 창의 정지·일시정지를 누르면 물리 뷰가 비워진다. 다시 재생할 때까지 아무것도 읽지 않는다
        frames += 1
        try:
            next(program)
        except StopIteration:
            break
        except Unreachable as error:
            print(f"[SIM] 멈춤: {error}", flush=True)
            break
        if args.video and frames % 2 == 0:  # 초당 30장 = 시뮬레이션 시간 그대로의 속도
            record()
        if frames % 600 == 0:
            print(f"[SIM] t={frames * DT:.0f}s  실시간 대비 {frames * DT / (time.time() - started):.2f}배", flush=True)
except Exception:  # 아래에서 앱을 닫으면 프로세스가 트레이스백을 찍기 전에 끝난다. 여기서 직접 남긴다
    print("[SIM] 오류로 멈춤:\n" + traceback.format_exc(), flush=True)
finally:
    if log:
        with open(ROOT / "logs/picks.csv", "w", newline="") as file:
            csv.writer(file).writerows([("pick", "t_s", "crate", "rotor", "err_xy_mm", "err_z_mm", "err_tilt_deg", "err_yaw_deg", "exposed", "score", "aligned", "lean_deg", "width_mm", "result"), *log])
        good = sum(row[-1] == "성공" for row in log)
        print(f"[SIM] 끝. 집기 {len(log)}회 중 성공 {good}회 ({good / len(log):.0%}). 추정 오차 평균 옆 {np.mean([r[4] for r in log]):.2f} mm, 최대 {np.max([r[4] for r in log]):.2f} mm. 결과 {sorted({r[-1]: [x[-1] for x in log].count(r[-1]) for r in log}.items())}", flush=True)
    print(f"[SIM] 시뮬레이션 {frames * DT:.0f}s, 실제 {time.time() - started:.0f}s", flush=True)
    if film:
        film.stdin.close()
        print(f"[SIM] 녹화 {args.video} (ffmpeg 종료 코드 {film.wait()})", flush=True)
    for _ in range(5):
        app.update()
    app_utils.stop()
    app.close()
