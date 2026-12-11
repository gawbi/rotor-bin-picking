"""빈 상자 옮겨 쌓기 (Isaac Sim 6.2): 들어오는 팔레트에 쌓인 빈 상자를 상자 그리퍼로 한 단씩 빈 상자 팔레트에 옮겨 쌓는다.

    한 단 2 x 3을 시계방향 1 -> 6으로, 위 단부터 내려서 아래 단부터 쌓는다(layout.py의 STACK, TO_EMPTY, hold).
    몇 단까지 쌓아도 되는지 보는 장면이다: 팔을 얼마나 뻗는지, 막히거나 못 닿는 곳이 있는지, 쌓은 더미가 얼마나 어긋나는지를 잰다.

실행: ~/isaacsim62_env/bin/python stack.py --headless --levels 7 --video logs/video/stack7.mp4
결과: 터미널의 요약, logs/stack<단 수>.csv(상자마다 한 줄), --video를 주면 그 mp4(4배속)와 마지막 화면 png.

shortcut: 무는 동작이 없다. 핑거는 열린 채이고 상자는 고정 관절로 손목에 붙였다 뗀다. 벽을 무는 마찰과 한쪽 벽으로 들 때 상자가 처지는 것은 보지 않는다. 그리퍼를 실제로 여닫게 만들 때 바꾼다
shortcut: 툴 교체가 없다. 로봇 USD의 로터 그리퍼를 감추고 상자 그리퍼의 겉모습과 충돌체를 같은 링크에 덧붙였다. 툴 교체 장면을 만들 때 arm.py로 옮긴다
셀을 꾸미는 부분(look, place, 바닥, 펜스, 녹화)은 sim.py와 같다. 두 장면을 합칠 때 한곳으로 모은다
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
parser.add_argument("--levels", type=int, default=6, help="들어오는 팔레트에 쌓인 단 수(한 단 6개)")
parser.add_argument("--err-mm", type=float, default=3.0, metavar="MM", help="가정: 놓을 때마다 옆으로(x, y 따로) 이만큼까지 어긋난다")
parser.add_argument("--crates", type=int, help="이만큼만 옮기고 끝낸다(시험용)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--video", type=Path, help="셀 화면을 이 mp4 파일로 녹화한다(4배속, 아래에 진행 상황 한 줄)")
args = parser.parse_args()

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# Kit이 뜬 뒤에만 임포트할 수 있다.
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import trimesh  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.core.rendering_manager import ViewportManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from omni.kit.viewport.utility import get_active_viewport  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from arm import FINGERS, Arm, Unreachable  # noqa: E402
from kinematics import frame, pose, quat_to_rot, rot  # noqa: E402
from layout import ASSETS, CRATE_SIZE, CRATE_TCP, CRATE_TOOL, GRAB, GRIPPER, PALLET, PALLET_SIZE, ROOT, STACK, TO_EMPTY, fence, hold  # noqa: E402

DT, PHYSICS_DT = 1.0 / 60.0, 1.0 / 240.0  # 로봇 프로그램의 주기, 물리 주기(sim.py와 같다)
TALL = CRATE_SIZE[2]
MARGIN = 0.05  # 옮기는 상자의 밑면과 가장 높은 더미 사이
GAP = 0.003  # 놓기 직전 상자 밑면과 아래 상자 사이. 여기서 떼어 떨어뜨린다
SLOW, SPEED, CREEP = 0.05, 0.5, 0.1  # 곧게 오르내릴 때: 마지막 SLOW(m)만 CREEP(m/s)으로 가고 나머지는 SPEED로 간다. 가정값이라 걸린 시간은 견주는 데만 쓴다
CRATE_MASS, CRATE_FRICTION = 1.2, 0.3  # 가정: 빈 상자의 무게(kg)와 상자끼리의 마찰계수(재 보기 전)
FAST = 4  # 녹화 배속
EMPTY = (TO_EMPTY @ pose((*PALLET, 0)))[:2, 3]  # 빈 상자 팔레트의 가운데
rng = np.random.default_rng(args.seed)
assert (ASSETS / "crate.usd").exists(), "에셋이 없습니다. 먼저 build_assets.py를 돌립니다."

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")


def look(name, color, metallic=0.0, roughness=0.5):
    material = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def place(path, asset, at, paint):
    """assets/<asset>.usd를 월드 자세 at에 놓는다. PhysX가 강체 자세를 translate + orient로 쓰므로 처음부터 그 형식으로 둔다."""
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(ASSETS / f"{asset}.usd"))
    x, y, z, w = Rotation.from_matrix(at[:3, :3]).as_quat()
    UsdGeom.Xformable(prim).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*at[:3, 3].tolist()))
    UsdGeom.Xformable(prim).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(paint)
    return prim


# ── 셀 ────────────────────────────────────────────────────────────────────────
UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/World/Ground").GetPrim())
UsdGeom.Plane(stage.GetPrimAtPath("/World/Ground")).CreateAxisAttr("Z")
UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()
floor = UsdGeom.Cube.Define(stage, "/World/Floor")
floor.CreateSizeAttr(1.0)
floor.AddTranslateOp().Set(Gf.Vec3d(0.5, 0, -0.01))
floor.AddScaleOp().Set(Gf.Vec3f(8, 8, 0.02))
UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(look("concrete", (0.42, 0.42, 0.4), 0.0, 0.8))
UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(300)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(800)
sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))
yellow, blue = look("yellow", (0.95, 0.72, 0.05)), look("pallet", (0.1, 0.2, 0.45))
place("/World/Pedestal", "robot_base", np.eye(4), look("paint", (0.3, 0.32, 0.35), 0.3))
place("/World/Pallet", "pallet", pose((*PALLET, 0)), blue)
place("/World/Empty", "pallet", pose((*EMPTY, 0)), blue)
for k, (kind, x, y, yaw) in enumerate(fence()):
    place(f"/World/Fence/p{k:02d}", kind, pose((x, y, 0), rot((0, 0, 1), yaw)), yellow)

# ── 상자: 강체. 번호 n = 단 x 6 + 자리(시계방향 0~5) ──────────────────────────
START = [pose((0, 0, level * TALL)) @ slot for level in range(args.levels) for slot in STACK]
GOAL = [TO_EMPTY @ pose((0, 0, (args.levels - 1 - level) * TALL)) @ slot for level in range(args.levels) for slot in STACK]  # 맨 위 단이 맨 아래로 간다
paths = [f"/World/Crates/c{n:02d}" for n in range(len(START))]
plastic = UsdShade.Material.Define(stage, "/World/Looks/plastic")
friction = UsdPhysics.MaterialAPI.Apply(plastic.GetPrim())
friction.CreateStaticFrictionAttr(CRATE_FRICTION)
friction.CreateDynamicFrictionAttr(CRATE_FRICTION)
friction.CreateRestitutionAttr(0.0)
UsdGeom.Scope.Define(stage, "/World/Crates")
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Crates")).Bind(plastic, UsdShade.Tokens.weakerThanDescendants, "physics")
for path, at in zip(paths, START):
    crate = place(path, "crate", at, yellow)
    UsdPhysics.RigidBodyAPI.Apply(crate)
    UsdPhysics.MassAPI.Apply(crate).CreateMassAttr(CRATE_MASS)
    PhysxSchema.PhysxRigidBodyAPI.Apply(crate).CreateSolverPositionIterationCountAttr(16)

# ── 로봇: 로터 그리퍼를 감추고 상자 그리퍼를 덧붙인다 ──────────────────────────
arm = Arm(stage, tcp=CRATE_TCP)
# 대기 자세: 두 팔레트 사이의 더미가 없는 자리에서, 가장 높은 더미보다 위. layout.py의 HOME(핑거 끝 0.95 m)은 9단부터 더미 속이다
arm.home = arm.q = arm.solve(frame((0, 0, -1), (0, 1, 0), (0.5, -0.5, PALLET_SIZE[2] + args.levels * TALL + MARGIN + TALL - GRAB)))
app.update()
while is_stage_loading():
    app.update()
arm.finish_stage(stage, lambda prim: None)
link = next(prim for prim in Usd.PrimRange(stage.GetPrimAtPath(arm.path)) if prim.GetName() == "J6_link")
for prim in link.GetChildren():
    if prim.GetName().startswith("tn__") or prim.GetName() in FINGERS:  # 로터 그리퍼의 부품들(브라켓과 익스텐션은 상자 그리퍼 STL에 다시 들어 있다)
        UsdGeom.Imageable(prim).MakeInvisible()
for name in FINGERS:  # 로터 그리퍼의 조와 핀은 상자 벽이 들어올 자리에 있다
    for prim in Usd.PrimRange(link.GetChild(name)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
mount = arm.chain.tail @ pose((-CRATE_TCP, 0, 0)) @ GRIPPER  # 그리퍼 CAD 좌표(m) -> J6 링크 좌표
assert np.allclose(np.abs(mount[:3, :3]).max(axis=0), 1), "축이 맞바뀌기만 해야 아래의 상자 충돌체를 돌리지 않고 넣을 수 있다"
shape = trimesh.load(CRATE_TOOL, force="mesh", process=False)
assert np.allclose(shape.bounds, ((-90, -83.5, -5), (106, 83.5, 437)), atol=0.5), shape.bounds  # 아래 충돌체 치수와 CRATE_TCP가 이 파일을 잰 값이다
shape.update_faces(np.argsort(shape.area_faces)[-60_000:])  # shortcut: build_assets.py의 lite()와 같다. 63만 면 중 넓은 면만 그린다
points = shape.triangles.reshape(-1, 3) / 1000 @ mount[:3, :3].T + mount[:3, 3]
skin = UsdGeom.Mesh.Define(stage, link.GetPath().AppendChild("crate_tool"))
skin.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
skin.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(points) // 3, 3, np.int32)))
skin.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
skin.CreateSubdivisionSchemeAttr("none")
skin.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.3, 0.32)])
# 충돌체(CAD 좌표 mm: x, y, z 범위). 브라켓부터 플랜지까지는 로봇 USD의 원기둥이 이미 덮는다. 두 핑거 사이(y -6.5 ~ 25.5)가 벽이 들어오는 자리다
for name, *box in (("body", (-31, 31), (-80.4, 80.4), (287, 353)), ("plate", (-90, 90), (-83.5, 83.5), (353, 369)), ("hook", (-90, 90), (-35.5, -6.5), (369, 437)), ("panel", (-90, 90), (25.5, 35.5), (369, 437))):
    low, high = np.array(box).T / 1000
    block = UsdGeom.Cube.Define(stage, link.GetPath().AppendChild(f"crate_tool_{name}"))
    block.CreateSizeAttr(1.0)
    block.AddTranslateOp().Set(Gf.Vec3d(*(mount @ (*(low + high) / 2, 1))[:3].tolist()))
    block.AddScaleOp().Set(Gf.Vec3f(*np.abs(mount[:3, :3] @ (high - low)).tolist()))
    block.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(block.GetPrim())

scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr("TGS")
ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=np.array((2.0, -1.95, 3.3)), target=np.array((0.5, -0.5, 0.55)))  # 두 팔레트 사이의 펜스 구석 위에서
if args.video:
    import omni.replicator.core as rep

    screen = rep.AnnotatorRegistry.get_annotator("rgb")
    screen.attach([get_active_viewport().render_product_path])
    font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 24)
SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
app_utils.play()
app.update()

crates = RigidPrim(paths)
arm.connect()
frames = 0
arm.dt, arm.clock = DT, lambda: frames * DT
for _ in range(10):  # 관절을 home으로 옮긴 것이 링크 위치에 반영되려면 물리가 몇 걸음 돌아야 한다
    app.update()
wrist_path = next(p for p in arm.art.link_paths[0] if p.endswith("/J6_link"))
wrist = RigidPrim(wrist_path)
arm.check("J6_link", wrist.get_world_poses()[0].numpy()[0])
shoulder, forearm = arm.chain.upto("J2_link"), arm.chain.upto("J5_link")
stretch = lambda q: np.linalg.norm(forearm.fk(q)[:3, 3] - shoulder.fk(q)[:3, 3]) / (0.84 + np.hypot(0.215, 0.89))  # noqa: E731  layout.py 자체 검사와 같은 식


def world(prims):
    """강체들의 지금 월드 자세(N x 4 x 4)."""
    positions, quats = (a.numpy() for a in prims.get_world_poses())
    return np.array([pose(p, quat_to_rot(q)) for p, q in zip(positions, quats)])


def attach(n):
    """상자 n을 지금 자리 그대로 손목(J6 링크)에 고정 관절로 붙인다."""
    rel = np.linalg.inv(world(wrist)[0]) @ world(crates)[n]
    x, y, z, w = Rotation.from_matrix(rel[:3, :3]).as_quat()
    joint = UsdPhysics.FixedJoint.Define(stage, f"/World/Hold/h{n:02d}")
    joint.CreateBody0Rel().SetTargets([wrist_path])
    joint.CreateBody1Rel().SetTargets([paths[n]])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*rel[:3, 3].tolist()))
    joint.CreateLocalRot0Attr(Gf.Quatf(float(w), float(x), float(y), float(z)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    joint.CreateExcludeFromArticulationAttr(True)  # 아티큘레이션의 관절이 아니라 팔과 상자를 잇는 바깥 구속이다
    arm.holding = True  # 든 채로는 관절 속도를 절반으로 줄인다(arm.py의 CARRY_SPEED)


def detach(n):
    stage.RemovePrim(f"/World/Hold/h{n:02d}")
    arm.holding = False


# ── 녹화 (sim.py의 record와 같다. Zivid 화면이 없고 배속이 있다) ───────────────
caption, film, still = "", None, None


def say(text):
    global caption
    caption = text
    print(text, flush=True)


def record():
    global film, still
    image = np.array(screen.get_data())[..., :3]
    if image.ndim != 3 or image.shape[0] < 100:
        return  # 첫 프레임이 아직 오지 않았다
    image = np.ascontiguousarray(image[: image.shape[0] // 2 * 2, : image.shape[1] // 2 * 2])  # H.264는 짝수 크기만 받는다
    if film is None:
        film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{image.shape[1]}x{image.shape[0]}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(args.video)], stdin=subprocess.PIPE)
        film.size = image.shape
    if image.shape != film.size:
        return
    strip = Image.new("RGB", (image.shape[1], 44), (20, 20, 20))
    ImageDraw.Draw(strip).text((14, 7), f"{args.levels}단, {FAST}배속  {caption}", font=font, fill=(255, 255, 255))
    image[-44:] = np.asarray(strip)
    film.stdin.write(image.tobytes())
    still = image


# ── 로봇 프로그램 ─────────────────────────────────────────────────────────────
rows, most, now = [], 0.0, None  # 상자마다의 기록, 지금 상자를 옮기는 동안의 신장률 최댓값(아래 루프가 프레임마다 올린다), 지금 옮기는 상자


def raised(target, height):
    """같은 방향으로, 핑거 끝의 높이만 height로 바꾼 자세."""
    return pose((0, 0, height - target[2, 3])) @ target


def lower(target, high):
    """high 높이에서 target까지 곧게 내려간다. 막힌 동작의 수를 돌려준다."""
    blocked = not (yield from arm.movel(raised(target, min(high, target[2, 3] + SLOW)), speed=SPEED))
    return blocked + (not (yield from arm.movel(target, speed=CREEP)))


def stacking():
    global most, now
    yield from arm.wait(1.0)
    for level in reversed(range(args.levels)):  # 위 단부터 내린다
        # 옮기는 동안의 핑거 끝 높이: 든 상자의 밑면이 두 팔레트에서 가장 높은 더미(이 상자를 놓은 뒤까지 쳐서)보다 MARGIN 위에 온다
        high = PALLET_SIZE[2] + max(level + 1, args.levels - level) * TALL + MARGIN + TALL - GRAB
        for slot in range(len(STACK)):
            if len(rows) == args.crates:
                return
            n = now = level * len(STACK) + slot
            take = hold(START[n], PALLET)
            put = pose((*rng.uniform(-1, 1, 2) * args.err_mm / 1000, GAP)) @ hold(GOAL[n], EMPTY)
            most, began = 0.0, arm.clock()
            blocked = not (yield from arm.reach(raised(take, high)))
            blocked += yield from lower(take, high)
            attach(n)
            yield from arm.wait(0.2)
            blocked += not (yield from arm.movel(raised(take, high), speed=SPEED))
            blocked += not (yield from arm.reach(raised(put, high)))
            blocked += yield from lower(put, high)
            detach(n)
            yield from arm.wait(0.3)
            blocked += not (yield from arm.movel(raised(put, high), speed=SPEED))
            rows.append([n, level + 1, slot + 1, args.levels - level, round(arm.clock() - began, 1), round(most, 3), int(blocked)])
            say(f"[{arm.clock():6.1f}s] {level + 1}단 {slot + 1}번 -> 빈 팔레트 {args.levels - level}단: 신장률 최대 {most:.0%}" + (f", 막힌 동작 {blocked}번" if blocked else ""))
    now = None
    yield from arm.movej(arm.home)
    yield from arm.wait(2.0)  # 더미가 가라앉기를 기다린다


for folder in (ROOT / "logs", args.video and args.video.parent):
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
program = stacking()
timeline = omni.timeline.get_timeline_interface()
print(f"[SIM] READY: {args.levels}단, 상자 {len(paths)}개", flush=True)
started, stopped = time.time(), ""
try:
    while app.is_running():
        app.update()
        if not timeline.is_playing():
            continue
        frames += 1
        try:
            next(program)
        except StopIteration:
            break
        except Unreachable as error:
            stopped = f"{now // len(STACK) + 1}단 {now % len(STACK) + 1}번에서 멈춤: {error}"
            break
        most = max(most, stretch(arm.q))
        if args.video and frames % (2 * FAST) == 0:
            record()
        if frames % 3600 == 0:
            print(f"[SIM] t={frames * DT:.0f}s  실시간 대비 {frames * DT / (time.time() - started):.2f}배", flush=True)
    # 결과: 옮긴 상자가 겨눈 자리(GOAL)에서 얼마나 벗어났는가
    final = world(crates)
    for row in rows:
        n = row[0]
        row += [round(float(np.linalg.norm(final[n][:2, 3] - GOAL[n][:2, 3])) * 1000, 1), round(float((final[n][2, 3] - GOAL[n][2, 3]) * 1000), 1), round(float(np.degrees(np.arccos(np.clip(final[n][2, 2], -1, 1)))), 2)]
    with open(ROOT / f"logs/stack{args.levels}.csv", "w", newline="") as file:
        csv.writer(file).writerows([("crate", "from_level", "slot", "to_level", "cycle_s", "stretch_max", "blocked", "off_xy_mm", "off_z_mm", "tilt_deg"), *rows])
    if rows:
        table = np.array(rows, float)
        fallen = int(((table[:, 7] > 15) | (np.abs(table[:, 8]) > 15) | (table[:, 9] > 3)).sum())  # 겨눈 자리에서 15 mm 넘게 벗어났거나 3도 넘게 기울었다
        print(f"[SIM] {args.levels}단 결과: 상자 {len(rows)}/{len(paths)}개 옮김. 신장률 최대 {table[:, 5].max():.0%}, 막힌 동작 {int(table[:, 6].sum())}번, 상자 하나에 평균 {table[:, 4].mean():.1f}s", flush=True)
        print(f"[SIM] 쌓인 더미: 겨눈 자리에서 옆으로 평균 {table[:, 7].mean():.1f} mm, 최대 {table[:, 7].max():.1f} mm (놓는 오차 가정 ±{args.err_mm} mm), 기울기 최대 {table[:, 9].max():.2f}도, 무너지거나 밀린 상자 {fallen}개", flush=True)
    if stopped:
        print(f"[SIM] {stopped}", flush=True)
except Exception:  # 아래에서 앱을 닫으면 프로세스가 트레이스백을 찍기 전에 끝난다. 여기서 직접 남긴다
    print("[SIM] 오류로 멈춤:\n" + traceback.format_exc(), flush=True)
finally:
    print(f"[SIM] 시뮬레이션 {frames * DT:.0f}s, 실제 {time.time() - started:.0f}s", flush=True)
    if film:
        film.stdin.close()
        Image.fromarray(still).save(args.video.with_suffix(".png"))
        print(f"[SIM] 녹화 {args.video} (ffmpeg 종료 코드 {film.wait()})", flush=True)
    for _ in range(5):
        app.update()
    app_utils.stop()
    app.close()
