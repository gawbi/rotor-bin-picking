"""로터 빈 피킹 셀 (Isaac Sim 6.2).

    받침대 위의 M-20iD/25, 들어오는 팔레트에 단으로 쌓인 노란 상자(로터가 구멍을 위로 하고 층층이), 빈 상자 팔레트, 로터를 놓는 상자, 툴 거치대, 안전 펜스 12장 + 도어 2장.
    로터 그리퍼로: 손목의 Zivid로 상자를 찍고(zivid.py) -> 깊이에서 6D 자세를 찾고(vision.py) -> 육각 핀을 구멍에 넣고 벌려 집어(arm.py) -> 로터 상자에 놓는다.
    --swap이면 한 단을 다 집은 뒤 거치대에서 상자 그리퍼로 바꿔 달고, 그 단의 빈 상자를 빈 상자 팔레트에 옮겨 쌓은 뒤 로터 그리퍼로 돌아온다.

실행: ./run.sh [옵션]        (assets/ 가 없으면 먼저 build_assets.py)
    ./run.sh --headless --no-eye --picks 10              동작과 파지만 검증(정답 자세로 집는다)
    ./run.sh --headless --picks 30 --capture logs/shots  비전으로 집고, 스캔마다 카메라 영상을 저장
    ./run.sh --headless --levels 2 --crates 12 --layers 1 --gone 47 --swap   두 단을 다 비우고 빈 상자까지 옮긴다(상자마다 로터 4개)
    ./run.sh --headless --dataset data/rotor --frames 50 집지 않고 데이터셋만 모은다(RGB, 깊이, 마스크, 정답 자세)
집을 때마다 logs/picks.csv에 추정 자세와 정답의 차이와 결과를, 스캔·집기·툴 교체·상자 옮기기마다 logs/events.csv에 걸린 시간을 남긴다.

shortcut: 툴 교체는 겉모습과 충돌체를 맞바꾸는 것이다. 툴 체인저의 잠금 기구, 거치대의 충돌체, 툴 무게는 없다. 거치대 설계가 나오면 바꾼다
shortcut: 상자 그리퍼는 무는 동작이 없다(stack.py와 같다). 상자는 고정 관절로 손목에 붙였다 뗀다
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
parser.add_argument("--levels", type=int, default=1, help="들어오는 팔레트에 쌓인 상자 단 수(한 단 2 x 3 = 6개)")
parser.add_argument("--crates", type=int, default=1, help="로터를 채울 상자 수. 위 단부터, 단 안에서는 시계방향 1~6번 순서로 채우고 나머지는 빈 상자다")
parser.add_argument("--layers", type=int, default=3, help="상자당 층수(한 층 51개, 최대 6)")
parser.add_argument("--mess", type=int, default=0, help="상자마다 이만큼을 위에 아무렇게나 떨어뜨린다(세워지거나 기운 로터)")
parser.add_argument("--picks", type=int, default=float("inf"), help="이만큼 집기를 시도하면 끝낸다(기본: 다 집을 때까지)")
parser.add_argument("--swap", action="store_true", help="한 단을 다 집으면 상자 그리퍼로 바꿔 달고 그 단의 상자를 빈 상자 팔레트로 옮긴 뒤 돌아온다. 없으면 맨 위 단만 집는다")
parser.add_argument("--batch", type=int, default=1, help="한 번 찍고 이만큼까지 집는다(서로 BATCH_GAP보다 떨어진 것만). 1이면 집을 때마다 다시 찍는다")
parser.add_argument("--carry", type=float, help="쥐고 옮길 때의 관절 속도 비율(기본: arm.py의 CARRY_SPEED)")
parser.add_argument("--approach", type=float, default=0.3, help="테두리 위에서 구멍 30 mm 위까지 곧게 내려가는 속도(m/s)")
parser.add_argument("--insert", type=float, default=0.05, help="핀을 구멍에 넣는 마지막 30 mm의 속도(m/s)")
parser.add_argument("--out", type=float, default=0.2, help="쥔 로터를 상자 테두리 위까지 빼 올리는 속도(m/s)")
parser.add_argument("--blend", type=float, default=0.0, help="이어 가기(CNT): 자유 공간의 접점(구멍 위로 가기 -> 곧게 내려가기, 빼 올리기 -> 놓는 상자로 가기)에서 앞 명령의 끝을 이 비율만큼 겹치고 도착 판정을 기다리지 않는다. 0이면 지금처럼 멈춘다. tools/remaining.py는 0.05")
parser.add_argument("--pipeline", action="store_true", help="비전: 높은 후보부터 첫 로터를 받아들일 때까지만 작업 시간에 넣고, 나머지 후보의 맞추기는 첫 집기 동작과 겹친 것으로 센다(겹치고 남는 몫만 더한다)")
parser.add_argument("--no-eye", action="store_true", help="카메라 없이 시뮬레이터의 정답 자세로 집는다(비전 실패와 동작 실패를 가른다)")
parser.add_argument("--noise", type=float, default=0.0, metavar="MM", help="깊이에 Zivid 유사 잡음(0.6m에서의 표준편차 mm)과 결손을 넣는다. 0이면 깨끗한 깊이")
parser.add_argument("--err-mm", type=float, default=0.0, metavar="MM", help="카메라 위치를 이만큼 틀리게 안다(핸드아이 캘리브레이션 오차)")
parser.add_argument("--friction", type=float, default=0.3, help="로터와 핀의 마찰계수(오일 묻은 금속은 0.1~0.15)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--capture", type=Path, help="스캔할 때마다 카메라의 컬러와 깊이, 셀 전체 화면을 이 폴더에 저장한다")
parser.add_argument("--dataset", type=Path, help="집지 않고, 장면을 바꿔 가며 이 폴더에 데이터셋을 모은다")
parser.add_argument("--frames", type=int, default=50, help="--dataset으로 모을 장수")
parser.add_argument("--video", type=Path, help="셀 화면을 이 mp4 파일로 녹화한다(왼쪽 위에 마지막 Zivid 영상, 아래에 진행 상황 한 줄)")
parser.add_argument("--fast", type=int, default=1, help="녹화 배속")
# 아래 넷은 특정 상황(엣지케이스)을 일부러 만들 때 쓴다
parser.add_argument("--near", metavar="X,Y", help="상자 좌표(mm)의 이 자리에서 가까운 로터부터 집는다")
parser.add_argument("--gone", type=int, default=0, help="맨 위층에서 이만큼을 아무 데서나 빼고 시작한다")
parser.add_argument("--crate-off", type=float, default=0.0, metavar="MM", help="첫 상자를 Y로 이만큼 밀어 놓는다. 프로그램은 모른다(상자 위치 오차)")
parser.add_argument("--close", action="store_true", help="녹화 화면을 첫 상자 가까이로 잡는다")
parser.add_argument("--title", default="", help="녹화 화면 위에 얹는 제목")
args = parser.parse_args()
assert 1 <= args.layers <= 6 and 1 <= args.crates <= 6 * args.levels and (args.swap or args.crates <= 6), "--swap 없이는 맨 위 단(6개)만 집는다"

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# Kit이 뜬 뒤에만 임포트할 수 있다.
import cv2  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import trimesh  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.core.rendering_manager import ViewportManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import vision  # noqa: E402
from arm import FINGERS, Arm, Unreachable  # noqa: E402
from kinematics import frame, pose, quat_to_rot, rot  # noqa: E402
from layout import ASSETS, CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, CRATE_TOOL, DROP, EYE_K, GRAB, GRIPPER, INSERT, LEANS, PALLET, PALLET_SIZE, ROOT, SPLIT, STACK, STAND_HEIGHT, STAND_LIFT, TCP, TO_EMPTY, TOOLS, back, fence, grasp, hold, jaw_clear, nest, scan, seat, top_of  # noqa: E402
from zivid import SIGMA, Dataset, Zivid, degrade  # noqa: E402

DT = 1.0 / 60.0  # 화면 한 프레임에 흐르는 시뮬레이션 시간. 로봇 프로그램도 이 주기로 돈다
PHYSICS_DT = 1.0 / 240.0  # 좁은 구멍 안의 접촉이 안정적인 주기(~/my_lite6_lab/real2sim/pick_sim.py에서 쓰던 값)
LIFT = 0.10  # 집기 전후에 핀 끝이 머무는 높이(상자 테두리 위)
BATCH_GAP = 0.06  # 한 번 찍고 여러 개 집을 때 고른 로터끼리의 최소 거리. 하나를 집으면 핀과 조가 이웃(중심 간격 39 mm)을 건드릴 수 있어 그런 것은 다음 스캔으로 미룬다
CAPTURE = 0.5  # 가정: Zivid 2+ MR60 한 번 찍는 시간(촬영 + 점군 처리, 데이터시트 대표값 0.025~1.5 s). 시뮬의 촬영(렌더 10프레임 0.17 s)을 작업 시간에서는 이 값으로 바꾼다
LOCK = 0.5  # 가정: 툴 체인저를 잠그거나 푸는 시간(s). JRT 카탈로그에서 확인하지 못했다
PARKED = np.array((4.0, 4.0, 0.02))  # 장면에서 뺀 로터를 눕혀 두는 곳(펜스 밖 바닥)
RELEASE_AT = DROP[2, 3] + CRATE_SIZE[2] + 0.06  # 로터를 놓는 핀 끝 높이: 놓는 상자 테두리 60mm 위
# 상자 옮기기(stack.py와 같은 값): 옮기는 상자 밑면과 가장 높은 더미 사이, 놓기 직전 상자 밑면과 아래 상자 사이. 곧게 오르내릴 때는 마지막 SLOW(m)만 CREEP(m/s)으로 가고 나머지는 SPEED로 간다(가정값)
MARGIN, GAP, SLOW, SPEED, CREEP = 0.05, 0.003, 0.05, 0.5, 0.1
CRATE_MASS, CRATE_FRICTION = 1.2, 0.3  # 가정: 빈 상자의 무게(kg)와 상자끼리의 마찰계수(재 보기 전)
TALL = CRATE_SIZE[2]
EMPTY = (TO_EMPTY @ pose((*PALLET, 0)))[:2, 3]  # 빈 상자 팔레트의 가운데
START = [pose((0, 0, level * TALL)) @ slot for level in range(args.levels) for slot in STACK]  # 상자 번호 = 단 x 6 + 자리(시계방향 0~5)
GOAL = [TO_EMPTY @ pose((0, 0, (args.levels - 1 - level) * TALL)) @ slot for level in range(args.levels) for slot in STACK]  # 맨 위 단이 빈 상자 팔레트의 맨 아래로 간다
ORDER = [level * len(STACK) + slot for level in reversed(range(args.levels)) for slot in range(len(STACK))]  # 비우는 순서: 위 단부터, 단 안에서는 시계방향
FILLED = ORDER[: args.crates]  # 로터가 든 상자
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


def rubbing(name, mu):
    """마찰계수 mu인 물리 재질을 만들고, 프림에 거는 함수를 돌려준다(아래 프림의 재질이 우선)."""
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(mu)
    friction.CreateDynamicFrictionAttr(mu)
    friction.CreateRestitutionAttr(0.0)
    return lambda prim: UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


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


def block(path, center, size, paint, yaw=0.0):
    """직육면체(가운데, 변 길이, z축 둘레로 돌린 각)."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)  # 기본값은 변 길이 2다
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    cube.AddRotateZOp().Set(float(np.degrees(yaw)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(paint[0])
    return cube.GetPrim()


# ── 셀 ────────────────────────────────────────────────────────────────────────
# 바닥: 충돌은 무한 평면이 맡고 보이는 것은 얇은 판이다
UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/World/Ground").GetPrim())
UsdGeom.Plane(stage.GetPrimAtPath("/World/Ground")).CreateAxisAttr("Z")
UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()
block("/World/Floor", (0.5, 0, -0.01), (8, 8, 0.02), look("concrete", (0.42, 0.42, 0.4), 0.0, 0.8))
sky = UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(300)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(800)
sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))

yellow, steel = look("yellow", (0.95, 0.72, 0.05)), look("rotor", (0.4, 0.41, 0.43), 1.0, 0.4)
paint, blue = look("paint", (0.3, 0.32, 0.35), 0.3), look("pallet", (0.1, 0.2, 0.45))
place("/World/Pedestal", "robot_base", np.eye(4), paint)
place("/World/Pallet", "pallet", pose((*PALLET, 0)), blue)
place("/World/Empty", "pallet", pose((*EMPTY, 0)), blue)
for k, (kind, x, y, yaw) in enumerate(fence()):
    place(f"/World/Fence/p{k:02d}", kind, pose((x, y, 0), rot((0, 0, 1), yaw)), yellow)
# 상자: 강체. 실제로 놓인 자리(ACTUAL)와 프로그램이 아는 자리(START)는 --crate-off만큼 다르다
ACTUAL = [crate @ pose((0, args.crate_off / 1000 if c == FILLED[0] else 0, 0)) for c, crate in enumerate(START)]
UsdGeom.Scope.Define(stage, "/World/Crates")
rubbing("plastic", CRATE_FRICTION)(stage.GetPrimAtPath("/World/Crates"))
crate_paths = [f"/World/Crates/c{c:02d}" for c in range(len(START))]
for path, at in zip(crate_paths, ACTUAL):
    crate = place(path, "crate", at, yellow)
    UsdPhysics.RigidBodyAPI.Apply(crate)
    UsdPhysics.MassAPI.Apply(crate).CreateMassAttr(CRATE_MASS)
    PhysxSchema.PhysxRigidBodyAPI.Apply(crate).CreateSolverPositionIterationCountAttr(16)
place("/World/Drop/crate", "crate", DROP, yellow)  # 로터를 놓는 상자는 받침 위에 고정
UsdPhysics.CollisionAPI.Apply(block("/World/Drop/stand", (*DROP[:2, 3], DROP[2, 3] / 2), (0.5, 0.35, DROP[2, 3]), paint))
for tool in TOOLS:  # 툴 거치대: 슬롯마다 기둥 하나와, 툴체인저 판(TP)의 아랫면을 받치는 포크 둘. 겉모습만 있다
    middle = seat(tool, SPLIT)[:2, 3]
    out = middle / np.linalg.norm(middle)  # 로봇에서 멀어지는 쪽
    rest = STAND_HEIGHT - 0.020  # TP의 아랫면(CAD z 278, 결합면 258보다 20 mm 아래)
    yaw = np.arctan2(out[1], out[0])
    block(f"/World/Stand/{tool}_post", (*(middle + 0.16 * out), rest / 2), (0.06, 0.06, rest), paint, yaw)
    for sign in (-1, 1):
        block(f"/World/Stand/{tool}_fork{sign + 1}", (*(middle + 0.05 * out + sign * 0.055 * np.array((-out[1], out[0]))), rest - 0.0075), (0.24, 0.02, 0.015), paint, yaw)

# ── 로터 ──────────────────────────────────────────────────────────────────────
PER_CRATE = args.layers * 51 + args.mess


def arrange(layers, gone=0):
    """로터 전부의 월드 자세(N x 4 x 4). 채울 상자마다 layers층을 쌓고, 맨 위층에서 gone개를 빼고, --mess개를 위에 아무렇게나 띄워 둔다. 남는 것은 펜스 밖에 눕혀 둔다."""
    out = np.tile(np.eye(4), (args.crates * PER_CRATE, 1, 1))
    out[:, :3, 3] = PARKED + np.column_stack((np.arange(len(out)) % 40 * 0.045, np.arange(len(out)) // 40 * 0.045, np.zeros(len(out))))
    for k, c in enumerate(FILLED):
        spots = nest(layers, rng)
        spots = np.delete(spots, len(spots) - 51 + rng.choice(51, gone, replace=False), axis=0)
        mine = out[k * PER_CRATE : (k + 1) * PER_CRATE]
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
grippy = rubbing("grip", args.friction)  # 로터와 핀의 마찰
grippy(stage.GetPrimAtPath("/World/Rotors"))

arm = Arm(stage)
if args.carry:
    arm.carry = args.carry
top = PALLET_SIZE[2] + args.levels * TALL  # 들어오는 더미의 꼭대기
if arm.tool()[2, 3] < top + 0.15:  # 시작 자세의 툴 끝은 0.95 m라 8단부터는 그리퍼가 맨 위 상자와 겹쳐 시작하자마자 더미가 무너진다(12-11 9단에서 겪음)
    arm.home = arm.q = arm.solve(pose((0, 0, top + 0.15 - arm.tool()[2, 3])) @ arm.tool())
eye = None if args.no_eye and not args.dataset else Zivid(stage)
app.update()
while is_stage_loading():
    app.update()
arm.finish_stage(stage, grippy)

# ── 툴: 손목에 단 툴은 보이고 부딪히며, 거치대에 건 툴은 겉모습만 있다 ──────────
wrist = next(prim for prim in Usd.PrimRange(stage.GetPrimAtPath(arm.path)) if prim.GetName() == "J6_link")
mount = arm.chain.tail @ pose((-TCP, 0, 0)) @ GRIPPER  # 그리퍼 CAD 좌표(m) -> J6 링크 좌표. 두 툴의 CAD 좌표가 같다
assert np.allclose(np.abs(mount[:3, :3]).max(axis=0), 1), "축이 맞바뀌기만 해야 아래의 상자 충돌체를 돌리지 않고 넣을 수 있다"


def skin(path, triangles, at):
    """삼각형들(CAD mm, K x 3 x 3)로 보이기만 하는 메시를 만든다. at은 CAD 좌표(m) -> 부모 좌표."""
    points = np.ascontiguousarray(triangles.reshape(-1, 3) / 1000, np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(points) // 3, 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.3, 0.32)])
    mesh.AddTransformOp().Set(Gf.Matrix4d(at.T.tolist()))
    return mesh.GetPrim()


parts = ASSETS / "meshes"  # build_assets.py가 줄여 둔 로터 그리퍼 부품(CAD mm)
shape = trimesh.load(CRATE_TOOL, force="mesh", process=False)
assert np.allclose(shape.bounds, ((-90, -83.5, -5), (106, 83.5, 437)), atol=0.5), shape.bounds  # 아래 충돌체 치수와 TOOLS["crate"]가 이 파일을 잰 값이다
shape.update_faces(shape.triangles[:, :, 2].min(axis=1) >= 278)  # 툴 쪽(플랜지부터 핑거까지)만. 그 위의 브라켓, 익스텐션, 툴체인저 로봇 쪽은 로봇 USD에 있다
shape.update_faces(np.argsort(shape.area_faces)[-60_000:])  # shortcut: build_assets.py의 lite()와 같다. 넓은 면만 그린다
plate = trimesh.load(parts / "03_JTCRA-40-TP-CN15.stl", force="mesh").triangles  # 툴체인저의 툴 쪽 판(TP). 툴마다 하나씩 달려 있다
triangles = {"rotor": np.concatenate([trimesh.load(path, force="mesh").triangles for path in sorted(parts.glob("0[3-9]_*.stl"))]), "crate": np.concatenate((plate, shape.triangles))}
hung = {tool: skin(f"/World/Stand/{tool}_tool", triangles[tool], seat(tool, SPLIT) @ pose((-SPLIT, 0, 0)) @ GRIPPER) for tool in TOOLS}  # 거치대에 건 툴: 결합면이 슬롯에 온다
# 손목에 단 툴의 겉모습: 로터 그리퍼는 로봇 USD에 있는 부품(TP부터 핑거까지), 상자 그리퍼는 여기서 덧붙인다
looks = {"rotor": [prim for prim in wrist.GetChildren() if prim.GetName()[:6] in ("tn__03", "tn__04", "tn__05") or prim.GetName() in FINGERS], "crate": [skin(wrist.GetPath().AppendChild("crate_tool"), triangles["crate"], mount)]}
solids = {"rotor": [wrist.GetChild("box")] + [prim for name in FINGERS for prim in Usd.PrimRange(wrist.GetChild(name)) if prim.HasAPI(UsdPhysics.CollisionAPI)], "crate": []}
assert len(looks["rotor"]) == 5 and solids["rotor"][0].HasAPI(UsdPhysics.CollisionAPI), "로봇 USD의 툴 부품 이름이 바뀌었다(build_assets.py)"
# 상자 그리퍼의 충돌체(CAD 좌표 mm: x, y, z 범위). 브라켓부터 플랜지까지는 로봇 USD의 원기둥이 덮는다. 두 핑거 사이(y -6.5 ~ 25.5)가 벽이 들어오는 자리다
for name, *box in (("body", (-31, 31), (-80.4, 80.4), (287, 353)), ("plate", (-90, 90), (-83.5, 83.5), (353, 369)), ("hook", (-90, 90), (-35.5, -6.5), (369, 437)), ("panel", (-90, 90), (25.5, 35.5), (369, 437))):
    low, high = np.array(box).T / 1000
    cube = UsdGeom.Cube.Define(stage, wrist.GetPath().AppendChild(f"crate_tool_{name}"))
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*(mount @ (*(low + high) / 2, 1))[:3].tolist()))
    cube.AddScaleOp().Set(Gf.Vec3f(*np.abs(mount[:3, :3] @ (high - low)).tolist()))
    cube.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    solids["crate"].append(cube.GetPrim())


def wear(tool, on):
    """tool을 손목에 단다(on) 또는 거치대에 건다: 손목 쪽의 겉모습과 충돌체를 켜거나 끄고, 거치대 쪽 겉모습은 그 반대로 둔다."""
    for prim in looks[tool]:
        UsdGeom.Imageable(prim).CreateVisibilityAttr("inherited" if on else "invisible")
    for prim in solids[tool]:
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(on)
    UsdGeom.Imageable(hung[tool]).CreateVisibilityAttr("invisible" if on else "inherited")


wear("crate", False)  # 처음에는 로터 그리퍼를 달고 있다
wear("rotor", True)

scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr("TGS")
ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=np.array((1.9, -1.8, 3.0)), target=np.array((0.2, 0.0, 0.45)))  # 펜스 안쪽 구석 위에서 셀 전체를
if args.video:  # 녹화는 창에 보이는 화면을 그대로 받는다(따로 렌더하지 않는다)
    import omni.replicator.core as rep

    if args.close:  # 겨누는 자리(--near, 없으면 상자 가운데)를 상자 안쪽 위에서 가까이 들여다본다. 바깥쪽에서 보면 벽에 가린다
        first = START[FILLED[0]]
        spot = np.array((*(np.array(args.near.split(","), float) / 1000 if args.near else (0.0, 0.0)), 0.04))
        inward = -spot[:2] / np.linalg.norm(spot[:2]) if np.linalg.norm(spot[:2]) > 0.02 else np.array((0.95, 0.3))
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=(first @ (*(spot[:2] + 0.27 * inward), 0.36, 1))[:3], target=(first @ (*spot, 1))[:3])
        sky.Set(1500)  # 상자 안은 그늘이라 주변광을 올린다
    screen = rep.AnnotatorRegistry.get_annotator("rgb")
    screen.attach([get_active_viewport().render_product_path])
    font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 24)
SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
app_utils.play()
app.update()

rotors, crates = RigidPrim(paths), RigidPrim(crate_paths)
arm.connect()
frames = 0
arm.dt, arm.clock = DT, lambda: frames * DT
for _ in range(10):  # 관절을 home으로 옮긴 것이 링크 위치에 반영되려면 물리가 몇 걸음 돌아야 한다
    app.update()
# URDF로 푼 기구학이 이 USD와 맞는지 움직이기 전에 확인한다. 어긋나면 모든 자세가 틀린다.
wrist_path = next(p for p in arm.art.link_paths[0] if p.endswith("/J6_link"))
hand = RigidPrim(wrist_path)
arm.check("J6_link", hand.get_world_poses()[0].numpy()[0])


def world(prims):
    """강체들의 지금 월드 자세(N x 4 x 4)."""
    positions, quats = (a.numpy() for a in prims.get_world_poses())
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
stamps = []  # 녹화한 장마다의 시뮬 시각(s). 영상 옆에 .csv로 남겨 events.csv와 맞춰 설명을 얹는다(tools/level_video.py)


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
    stamps.append(round(frames * DT, 4))


# ── 로봇 프로그램 ─────────────────────────────────────────────────────────────
log, events, shots = [], [], 0  # 집기마다 한 줄(picks.csv), 동작마다 한 줄(events.csv), 찍은 수


def picking(ids):
    """상자 ids에서 차례로, 집을 것이 없을 때까지 로터를 집어 로터 상자에 놓는다."""
    global shots, inset
    last = None
    for c in ids:
        crate, skip = START[c], []  # skip: 이 상자에서 집다가 실패한 자리들
        # 놓을 때의 핀 끝: 집는 상자와 놓는 상자 중 높은 테두리보다 60mm 위. 옮기는 내내 그쯤으로 간다(옆에서 벽을 치면 손목이 비틀린다)
        drop_at = DROP[:3, 3] + (0, 0, max(crate[2, 3] - DROP[2, 3], 0) + CRATE_SIZE[2] + 0.06)
        while len(log) < args.picks:
            began = arm.clock()
            tool, seen_from = scan(crate)
            yield from arm.reach(tool)
            tops = np.array([top_of(T) for T in world(rotors)])
            shoot = think = 0.0  # 촬영에 든 시뮬 시간, 비전 계산에 든 실제 시간
            if eye:
                eye.look(seen_from)  # 손목에 달린 카메라가 있을 자리. 카메라 프림은 팔에 붙이지 않고 그 자리에 옮겨 놓는다
                shoot = arm.clock()
                shot = yield from eye.shoot()
                shoot = arm.clock() - shoot
                depth = degrade(shot["depth"], shot["rgb"], rng, args.noise / 1000) if args.noise else shot["depth"]
                think, timing = time.perf_counter(), []
                found = [] if args.no_eye else vision.find(depth, EYE_K, seen_from @ wrong, crate, timing)
                think = time.perf_counter() - think
                behind = 0.0  # --pipeline: 첫 집기 동작과 겹쳐 계산할 수 있는 몫(s)
                if args.pipeline and timing:
                    # shortcut: 높이순 첫 후보를 받아들일 때까지를 앞에 둔다. pick_order나 choose()가 다른 로터를 먼저 고르면 실제로는 그만큼 더 기다린다, 순서 정책을 바꾸면 여기도 맞춘다
                    ranked = sorted(timing, key=lambda item: -item[0])
                    first = next((k for k, item in enumerate(ranked) if item[2]), len(ranked) - 1)
                    behind = sum(item[1] for item in ranked[first + 1 :])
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
            order = pick_order(found, crate, last)
            if args.near:  # 시험용: 정한 자리에서 가까운 것부터
                order = sorted(order, key=lambda item: np.linalg.norm((np.linalg.inv(crate) @ item[0])[:2, 3] - np.array(args.near.split(","), float) / 1000))
            chosen = []  # 이번 스캔으로 집을 것들: 순서대로 보며 집을 수 있고 앞서 고른 것과 BATCH_GAP보다 떨어진 것을 batch개까지
            for top, exposed, score in order:
                if len(chosen) == args.batch:
                    break
                if any(np.linalg.norm(top[:2, 3] - other[0][:2, 3]) < BATCH_GAP for other in chosen):
                    continue
                target, aligned, lean = choose(top, crate)
                if target is None:
                    skip.append(top[:3, 3])
                    say(f"[{arm.clock():7.1f}s] 상자 {c}: 벽에 걸려 집을 방법이 없는 로터가 있다. 건너뛴다")
                else:
                    chosen.append((top, exposed, score, target, aligned, lean))
            scan_event = ["scan", c, round(began, 3), round(arm.clock(), 3), round(shoot, 3), round(think, 3), len(found)]
            events.append(scan_event)
            if not chosen:
                say(f"[{arm.clock():7.1f}s] 상자 {c}: 집을 것이 없다(찾은 것 {len(found)}개). 다음 상자로")
                break
            for k, (top, exposed, score, target, aligned, lean) in enumerate(chosen):
                if len(log) >= args.picks:
                    break
                began = arm.clock()
                n = int(np.linalg.norm(tops[:, :3, 3] - top[:3, 3], axis=1).argmin())  # 겨눈 로터(정답에서 가장 가까운 것)
                off = vision.errors(top, tops[n])
                if args.video and eye:
                    inset = marked(shot["rgb"], seen_from @ wrong, found, top)
                lift = LIFT + CRATE_SIZE[2] - (np.linalg.inv(crate) @ target)[2, 3]  # 핀 끝이 테두리 위 LIFT에 올 때까지
                yield from arm.reach(back(target, lift), blend=args.blend)  # 테두리 위 자유 공간: 이어 가도 된다
                yield from arm.movel(back(target, 0.03), speed=args.approach, floor=0.0 if args.blend else 0.3)  # 넣기 앞이라 여기서는 멈춘다
                arrived = yield from arm.movel(target, speed=args.insert)  # 마지막 30mm는 천천히 넣는다
                width = (yield from arm.grip()) if arrived else 0.0
                result = "막힘" if not arrived else "헛집음" if not arm.holding else None
                if result:
                    yield from arm.release()
                    skip.append(top[:3, 3])
                # 기울여 들어갔으면 뺄 때는 곧게 위로 뺀다. 기운 축을 따라 빼면 로터가 옆으로 움직여 이웃에 걸린다
                yield from arm.movel(pose((0, 0, lift)) @ target if lean else back(target, lift), speed=args.out, blend=0.0 if result else args.blend)
                if not result:
                    slipped = arm.measured()[1] > width + 0.0004  # 들어 올리는 사이에 조가 더 벌어졌다
                    over = drop_at + (*rng.uniform(-1, 1, 2) * (0.10, 0.05), 0)
                    yield from arm.reach(frame((0, 0, -1), (0, 1, 0), over))
                    # 위 단에서 집었으면 놓는 상자 테두리 60mm 위까지 내려가 놓는다(그 높이에서 놓으면 단 높이만큼 떨어진다).
                    # 관절 이동이라 9단에서는 내려가는 길에 툴 끝이 옆으로 최대 0.11m 흔들리지만 테두리 아래로는 내려가지 않는다
                    deep = over[2] - RELEASE_AT > 0.01
                    if deep:
                        yield from arm.reach(frame((0, 0, -1), (0, 1, 0), (*over[:2], RELEASE_AT)))
                    yield from arm.release()
                    yield from arm.wait(0.4)
                    landed = within(world(rotors)[n : n + 1, :3, 3], DROP, CRATE_SIZE[:2], 0.3)[0]
                    result = "성공" if landed else "놓침" if slipped else "떨어뜨림"  # 놓는 상자에 들어갔는가로 판정한다. 놓침 = 들어 올리다가, 떨어뜨림 = 옮기다가
                    if not landed:
                        skip.append(top[:3, 3])  # 같은 자리에 그대로 있으면 다시 집지 않는다(움직였으면 한 번 더 본다). 없으면 놓치는 로터를 끝없이 다시 집는다
                    last = top[:3, 3]
                    if deep:  # 옮기는 높이로 다시 올라간다. 낮은 데서 바로 더미 쪽으로 가면 더미 옆을 칠 수 있다
                        yield from arm.reach(frame((0, 0, -1), (0, 1, 0), over))
                log.append((len(log), round(arm.clock(), 1), c, n, round(off[0] * 1000, 3), round(off[1] * 1000, 3), round(np.degrees(off[2]), 2), round(np.degrees(off[3]), 2), round(exposed, 3), round(score, 3), int(aligned), round(np.degrees(lean)), round(width * 1000, 2), result))
                events.append(("pick", c, round(began, 3), round(arm.clock(), 3), 0, 0, result))
                if k == 0 and behind:  # 첫 집기 동작 동안 계산하고 남은 몫만 비전 시간으로 센다
                    scan_event[5] = round(think - behind + max(0.0, behind - (arm.clock() - began)), 3)
                say(f"[{arm.clock():7.1f}s] 집기 {len(log)}: 상자 {c} 로터 {n} -> {result}  (추정 오차 옆 {off[0] * 1000:.2f} mm, yaw {np.degrees(off[3]):.1f}도, 벌림 {width * 1000:.2f} mm{f', 툴 기울임 {np.degrees(lean):.0f}도' if lean else ''})")
                if result != "성공":
                    break  # 무언가 움직였을 수 있다. 다시 찍는다


def raised(target, height):
    """같은 방향으로, 툴 끝의 높이만 height로 바꾼 자세."""
    return pose((0, 0, height - target[2, 3])) @ target


def lower(target):
    """위에서 target까지 곧게 내려간다. 마지막 SLOW만 천천히. 막힌 동작의 수를 돌려준다."""
    blocked = not (yield from arm.movel(raised(target, target[2, 3] + SLOW), speed=SPEED))
    return blocked + (not (yield from arm.movel(target, speed=CREEP)))


def attach(c):
    """상자 c를 지금 자리 그대로 손목(J6 링크)에 고정 관절로 붙인다."""
    rel = np.linalg.inv(world(hand)[0]) @ world(crates)[c]
    x, y, z, w = Rotation.from_matrix(rel[:3, :3]).as_quat()
    joint = UsdPhysics.FixedJoint.Define(stage, f"/World/Hold/h{c:02d}")
    joint.CreateBody0Rel().SetTargets([wrist_path])
    joint.CreateBody1Rel().SetTargets([crate_paths[c]])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*rel[:3, 3].tolist()))
    joint.CreateLocalRot0Attr(Gf.Quatf(float(w), float(x), float(y), float(z)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    joint.CreateExcludeFromArticulationAttr(True)  # 아티큘레이션의 관절이 아니라 팔과 상자를 잇는 바깥 구속이다
    arm.holding = True  # 든 채로는 관절 속도를 arm.carry로 줄인다


def detach(c):
    stage.RemovePrim(f"/World/Hold/h{c:02d}")
    arm.holding = False


def moving(ids):
    """빈 상자 ids를 상자 그리퍼로 빈 상자 팔레트에 옮겨 쌓는다(stack.py와 같은 동작)."""
    level = ids[0] // len(STACK)
    # 옮기는 동안의 핑거 끝 높이: 든 상자의 밑면이 두 팔레트에서 가장 높은 더미(이 단을 다 놓은 뒤까지 쳐서)보다 MARGIN 위에 온다
    high = PALLET_SIZE[2] + max(level + 1, args.levels - level) * TALL + MARGIN + TALL - GRAB
    for c in ids:
        began, take, put = arm.clock(), hold(START[c], PALLET), pose((0, 0, GAP)) @ hold(GOAL[c], EMPTY)
        blocked = not (yield from arm.reach(raised(take, high)))
        blocked += yield from lower(take)
        attach(c)
        yield from arm.wait(0.2)  # 무는 시간(가정)
        blocked += not (yield from arm.movel(raised(take, high), speed=SPEED))
        blocked += not (yield from arm.reach(raised(put, high)))
        blocked += yield from lower(put)
        detach(c)
        yield from arm.wait(0.3)
        blocked += not (yield from arm.movel(raised(put, high), speed=SPEED))
        events.append(("move", c, round(began, 3), round(arm.clock(), 3), 0, 0, blocked))
        say(f"[{arm.clock():7.1f}s] 상자 {c}({level + 1}단 {c % len(STACK) + 1}번)를 빈 상자 팔레트에 옮겼다: {arm.clock() - began:.1f}s" + (f", 막힌 동작 {blocked}번" if blocked else ""))


def change(to, over):
    """거치대에서 툴을 바꿔 단다: 지금 툴을 제 슬롯에 곧게 내려 걸고 풀고, 다른 슬롯 위로 옮겨 곧게 내려 잠근다.

    over: 지금 들어오는 더미의 꼭대기 높이. 거치대에 드나드는 높이(툴 끝 0.64 m)보다 높으면 거치대 위 그 높이(+MARGIN)를 거쳐 드나든다.
    빈 상자 팔레트에서 거치대로 돌 때 바닥 회전축이 들어오는 더미 쪽을 지나서, 낮게 돌면 꼭대기 상자를 친다(12-11 9단에서 겪음. tools/worktime.py로 계산하면 툴 끝이 테두리 39 mm 아래를 지난다)
    """
    began, now = arm.clock(), next(tool for tool in TOOLS if tool != to)
    rise = over + MARGIN - back(seat(now, TOOLS[now]), STAND_LIFT)[2, 3]
    if rise > 0:
        yield from arm.reach(pose((0, 0, rise)) @ back(seat(now, TOOLS[now]), STAND_LIFT))
    for tool, before, after in ((now, TOOLS[now], SPLIT), (to, SPLIT, TOOLS[to])):  # 손목에 달린 툴의 길이: 내려가기 전, 풀거나 잠근 뒤
        yield from arm.reach(back(seat(tool, before), STAND_LIFT))
        yield from lower(seat(tool, before))
        wear(tool, tool == to)
        arm.use(after)
        yield from arm.wait(LOCK)
        yield from arm.movel(back(seat(tool, after), STAND_LIFT), speed=SPEED)
    if rise > 0:  # 다음 이동(첫 상자 위, 다음 단 스캔)도 더미 위로 돈다
        yield from arm.movel(pose((0, 0, rise)) @ back(seat(to, TOOLS[to]), STAND_LIFT), speed=SPEED)
    events.append(("change", -1, round(began, 3), round(arm.clock(), 3), 0, 0, f"{now}->{to}"))
    say(f"[{arm.clock():7.1f}s] 툴 교체 {now} -> {to}: {arm.clock() - began:.1f}s")


def process():
    yield from arm.wait(1.5)  # 로터와 상자가 가라앉기를 기다린다
    for level in reversed(range(args.levels)):  # 위 단부터
        ids = [c for c in ORDER if c // len(STACK) == level]
        yield from picking([c for c in ids if c in FILLED])
        if not args.swap or len(log) >= args.picks:
            break
        yield from change("crate", PALLET_SIZE[2] + (level + 1) * TALL)  # 이 단은 아직 들어오는 더미 위에 있다
        yield from moving(ids)
        yield from change("rotor", PALLET_SIZE[2] + level * TALL)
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
        crate = START[FILLED[int(rng.integers(args.crates))]]
        jitter = pose((*rng.uniform(-0.03, 0.03, 2), rng.uniform(-0.08, 0.08)), Rotation.from_euler("xyz", (*rng.uniform(-5, 5, 2), rng.uniform(-10, 10)), degrees=True).as_matrix())
        seen_from = scan(crate)[1] @ jitter
        eye.look(seen_from)
        shot = yield from eye.shoot()
        count = data.add(shot, degrade(shot["depth"], shot["rgb"], rng, (args.noise / 1000) or SIGMA), seen_from, world(rotors))
        print(f"[DATA] {shot_number + 1}/{args.frames}: {layers}층, 보이는 로터 {count}개", flush=True)


for folder in (args.capture, ROOT / "logs", args.video and args.video.parent):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
wrong = pose(Rotation.random(random_state=rng).apply((args.err_mm / 1000, 0, 0)))  # 카메라 위치를 틀리게 아는 만큼(툴에 고정된 오차)
program = collecting() if args.dataset else process()
timeline = omni.timeline.get_timeline_interface()
print(f"[SIM] READY: {args.levels}단 상자 {len(START)}개(로터가 든 것 {args.crates}개), 로터 {len(paths)}개", flush=True)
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
        if args.video and frames % (2 * args.fast) == 0:  # 초당 30장이면 시뮬레이션 시간 그대로의 속도
            record()
        if frames % 600 == 0:
            print(f"[SIM] t={frames * DT:.0f}s  실시간 대비 {frames * DT / (time.time() - started):.2f}배", flush=True)
    moved = [row[1] for row in events if row[0] == "move"]
    if moved:  # 옮겨 쌓은 상자가 겨눈 자리(GOAL)에서 얼마나 벗어났는가
        final = world(crates)
        off = [np.linalg.norm(final[c][:2, 3] - GOAL[c][:2, 3]) * 1000 for c in moved]
        tilt = [np.degrees(np.arccos(np.clip(final[c][2, 2], -1, 1))) for c in moved]
        print(f"[SIM] 옮겨 쌓은 상자 {len(moved)}개: 겨눈 자리에서 옆으로 평균 {np.mean(off):.1f} mm, 최대 {max(off):.1f} mm, 기울기 최대 {max(tilt):.2f}도", flush=True)
except Exception:  # 아래에서 앱을 닫으면 프로세스가 트레이스백을 찍기 전에 끝난다. 여기서 직접 남긴다
    print("[SIM] 오류로 멈춤:\n" + traceback.format_exc(), flush=True)
finally:
    if log:
        with open(ROOT / "logs/picks.csv", "w", newline="") as file:
            csv.writer(file).writerows([("pick", "t_s", "crate", "rotor", "err_xy_mm", "err_z_mm", "err_tilt_deg", "err_yaw_deg", "exposed", "score", "aligned", "lean_deg", "width_mm", "result"), *log])
        good = sum(row[-1] == "성공" for row in log)
        print(f"[SIM] 끝. 집기 {len(log)}회 중 성공 {good}회 ({good / len(log):.0%}). 추정 오차 평균 옆 {np.mean([r[4] for r in log]):.2f} mm, 최대 {np.max([r[4] for r in log]):.2f} mm. 결과 {sorted({r[-1]: [x[-1] for x in log].count(r[-1]) for r in log}.items())}", flush=True)
    if events:
        with open(ROOT / "logs/events.csv", "w", newline="") as file:
            csv.writer(file).writerows([("kind", "crate", "t0_s", "t1_s", "shoot_s", "vision_s", "note"), *events])
        spent = {kind: [row[3] - row[2] for row in events if row[0] == kind] for kind in ("scan", "pick", "change", "move")}
        swapped = sum(CAPTURE - row[4] + row[5] for row in events if row[0] == "scan" and row[4])  # 시뮬의 촬영을 실제 촬영(가정)과 비전 계산(실측)으로 바꾼 몫
        print("[SIM] 동작 시간(시뮬): " + ", ".join(f"{kind} {len(t)}번 {sum(t):.0f}s(평균 {np.mean(t):.2f}s)" for kind, t in spent.items() if t), flush=True)
        print(f"[SIM] 작업 시간 {sum(map(sum, spent.values())) + swapped:.0f}s = 동작 {sum(map(sum, spent.values())):.0f}s + 촬영 {CAPTURE}s(가정)와 비전 계산(실측)으로 바꾼 몫 {swapped:+.0f}s", flush=True)
    print(f"[SIM] 시뮬레이션 {frames * DT:.0f}s, 실제 {time.time() - started:.0f}s", flush=True)
    if film:
        film.stdin.close()
        print(f"[SIM] 녹화 {args.video} (ffmpeg 종료 코드 {film.wait()})", flush=True)
        args.video.with_suffix(".csv").write_text("t_s\n" + "\n".join(map(str, stamps)) + "\n")
    for _ in range(5):
        app.update()
    app_utils.stop()
    app.close()
