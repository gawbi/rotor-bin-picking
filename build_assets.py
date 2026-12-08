"""STL과 URDF를 Isaac Sim용 USD로 바꾼다. assets/ 가 없을 때 한 번만 돌리면 된다.

실행: ~/isaacsim62_env/bin/python build_assets.py

만드는 것 (모두 m, Z가 위, 원점은 밑면 가운데):
    assets/pallet.usd, robot_base.usd, fence.usd, door.usd   과제 STL. 충돌체는 겉을 감싼 상자 하나
    assets/crate.usd            노란 상자. 충돌체는 바닥과 벽 넷
    assets/rotor.usd            로터(강체). 충돌체는 육각 구멍을 둘러싼 볼록 기둥 여섯 개라서 핀이 실제로 구멍에 들어간다
    assets/m20_25_18d/          M-20iD/25 + 로터 그리퍼. 조 두 개는 직선 관절이고 팔과 한 아티큘레이션이다(관절 8개)
"""

import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

from kinematics import _origin as read_origin  # noqa: E402
from kinematics import pose  # noqa: E402
from layout import ASSETS, CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, CRATE_STL, GRIPPER, GRIPPER_PARTS, HEX_FLATS, PROPS, ROBOT, ROBOT_URDF, ROTOR_MASS, ROTOR_R, ROTOR_STL, ROTOR_T, STROKE  # noqa: E402

app_utils.enable_extension("isaacsim.asset.importer.urdf")
app.update()
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

Y_UP = np.array(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)), float)  # 과제 STL은 Y가 위다: (x, y, z) -> (x, -z, y)
MESHES = ASSETS / "meshes"


def lite(mesh, limit):
    """shortcut: 면이 limit보다 많으면 넓은 면부터 limit개만 남긴다(도어 189만 면, 툴체인저 57만 면은 거의 다 자잘한 손잡이와 커넥터다).

    빠진 자리는 구멍으로 보인다. 겉모습이 거슬리면 제대로 된 단순화(fast_simplification)로 바꾼다
    """
    if len(mesh.faces) > limit:
        mesh.update_faces(np.argsort(mesh.area_faces)[-limit:])
    return mesh


def new(name):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}").GetPrim()
    stage.SetDefaultPrim(root)
    return stage, root


def save(stage, name, size):
    """저장하고, 겉 크기(충돌체 포함)가 size(m)인지 다시 읽어 확인한다."""
    path = ASSETS / f"{name}.usd"
    stage.GetRootLayer().Export(str(path))
    saved = Usd.Stage.Open(str(path))  # 변수에 잡아 두지 않으면 스테이지가 바로 닫혀 프림이 무효가 된다
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide"]).ComputeWorldBound(saved.GetDefaultPrim()).ComputeAlignedRange()
    got = np.array(box.GetSize())
    assert np.allclose(got, size, atol=0.001) and abs(box.GetMin()[2]) < 1e-4, f"{name}: 크기 {got.round(4)} (기대 {size}), 밑면 z {box.GetMin()[2]:.4f}"
    print(f"[BUILD] {path.name}  {got.round(4).tolist()} m", flush=True)


def visual(stage, path, mesh, color):
    """삼각형을 꼭짓점을 나누지 않은 채로 넣는다. 그래야 모서리가 둥글게 뭉개지지 않는다."""
    geom = UsdGeom.Mesh.Define(stage, path)
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.triangles.reshape(-1, 3), np.float32)))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(3 * len(mesh.faces), dtype=np.int32)))
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def block(stage, path, size, center):
    """보이지 않는 상자 충돌체."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in center)))
    cube.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in size)))
    cube.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def prism(stage, path, ring, height):
    """볼록 다각형 ring(n x 2)을 height만큼 세운 기둥 충돌체. 접촉 여유는 1mm로 둔다(핀을 구멍에 넣는 ~/my_lite6_lab/real2sim/pick_sim.py에서 쓰던 값)."""
    n = len(ring)
    points = np.vstack((np.column_stack((ring, np.zeros(n))), np.column_stack((ring, np.full(n, height)))))
    faces = [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    geom = UsdGeom.Mesh.Define(stage, path)
    geom.CreatePointsAttr([Gf.Vec3f(*(float(v) for v in point)) for point in points])
    geom.CreateFaceVertexCountsAttr([len(face) for face in faces])
    geom.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    geom.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("convexHull")
    offsets = PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim())
    offsets.CreateContactOffsetAttr(0.001)
    offsets.CreateRestOffsetAttr(0.0)


# ── 과제 STL 4종 ──────────────────────────────────────────────────────────────
shutil.rmtree(MESHES, ignore_errors=True)
MESHES.mkdir(parents=True)
for name, (path, size_mm) in PROPS.items():
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.apply_transform(Y_UP)
    mesh.apply_scale(0.001)
    mesh.apply_translation(-np.array((*mesh.bounds.mean(axis=0)[:2], mesh.bounds[0][2])))
    size = mesh.extents
    assert np.allclose(size * 1000, size_mm, atol=0.5), f"{path.name}: {size * 1000} mm가 과제 표 {size_mm}와 다르다"
    stage, root = new(name)
    visual(stage, f"/{name}/visual", lite(mesh, 120_000), (0.55, 0.57, 0.6))
    block(stage, f"/{name}/collider", size, (0, 0, size[2] / 2))
    save(stage, name, size)

# ── 노란 상자 ─────────────────────────────────────────────────────────────────
mesh = trimesh.load(CRATE_STL, force="mesh", process=False)
mesh.apply_scale(0.001)
assert np.allclose(mesh.extents, CRATE_SIZE, atol=0.0005) and abs(mesh.bounds[0][2]) < 1e-6, mesh.bounds
# shortcut: 이 STL의 테두리에는 안쪽으로 7.5~16mm 튀어나온 두께 2.8mm의 턱이 있다(입구 340 x 200, 바닥 355 x 227).
# 금형에서 빠지지 않는 모양이고 실물 사진(IMG_1017)의 입구(짧은 변 약 219mm)와도 맞지 않아 모델링 잔재로 보고, 턱의 안쪽 끝을 벽까지 밀어 없앤다.
# 실물 상자에 정말 턱이 있다면 이 세 줄을 지우고 충돌체에도 턱을 넣어야 한다(턱 밑에 들어간 로터는 곧게 뺄 수 없다).
wall = np.array((0.1775, 0.116))  # 턱 바로 밑에서 잰 안쪽 벽의 반폭
lip = (mesh.vertices[:, 2] > CRATE_FLOOR + 0.090) & (np.abs(mesh.vertices[:, :2]) < wall - 1e-5).all(axis=1)
assert lip.sum() > 8, "턱의 꼭짓점을 찾지 못했다(STL이 바뀌었는가)"
mesh.vertices[lip, :2] = np.sign(mesh.vertices[lip, :2]) * np.minimum(np.abs(mesh.vertices[lip, :2]) * wall / (0.170, 0.100), wall)  # 입구를 벽까지 넓힌다
stage, root = new("crate")
visual(stage, "/crate/visual", mesh, (0.95, 0.72, 0.05))
(sx, sy, sz), (ix, iy) = CRATE_SIZE, CRATE_INNER
block(stage, "/crate/floor", (sx, sy, CRATE_FLOOR), (0, 0, CRATE_FLOOR / 2))
for side in (-1, 1):
    block(stage, f"/crate/wall_x{side + 1}", ((sx - ix) / 2, sy, sz), (side * (sx + ix) / 4, 0, sz / 2))
    block(stage, f"/crate/wall_y{side + 1}", (sx, (sy - iy) / 2, sz), (0, side * (sy + iy) / 4, sz / 2))
save(stage, "crate", CRATE_SIZE)

# ── 로터 ──────────────────────────────────────────────────────────────────────
mesh = trimesh.load(ROTOR_STL, force="mesh", process=False)
mesh.apply_scale(0.001)
assert abs(mesh.extents[2] - ROTOR_T) < 1e-5 and mesh.extents[:2].max() <= 2 * ROTOR_R, mesh.extents
stage, root = new("rotor")
UsdPhysics.RigidBodyAPI.Apply(root)
UsdPhysics.MassAPI.Apply(root).CreateMassAttr(ROTOR_MASS)
body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
body.CreateSolverPositionIterationCountAttr(16)
body.CreateMaxDepenetrationVelocityAttr(1.0)  # 겹친 채 시작해도 튕겨 나가지 않고 천천히 밀려난다
visual(stage, "/rotor/visual", mesh, (0.45, 0.46, 0.48))
corner = HEX_FLATS / 2 / np.cos(np.pi / 6)
for i in range(6):  # 육각의 변 하나와 바깥 원호로 된 조각. CAD처럼 육각의 꼭짓점이 90 + 60i도에 있다. 바깥은 돌기 끝을 잇는 원이다
    a = np.radians(90 + 60 * i + np.linspace(0, 60, 7))
    arc = np.column_stack((np.cos(a), np.sin(a)))
    prism(stage, f"/rotor/wedge{i}", np.vstack((corner * arc[0], ROTOR_R * arc, corner * arc[-1])), ROTOR_T)
save(stage, "rotor", (2 * ROTOR_R, 2 * ROTOR_R, ROTOR_T))


# ── 로봇 + 그리퍼 ─────────────────────────────────────────────────────────────
def origin(T):
    """4x4 -> URDF origin 속성(xyz, rpy). pitch가 ±90도(짐벌락)여도 같은 회전이 되는 값을 준다(~/화낙로봇/gripper.py와 같다)."""
    R = T[:3, :3]
    if abs(R[2, 0]) > 1 - 1e-9:
        rpy = (np.arctan2(-R[2, 0] * R[0, 1], R[1, 1]), -np.sign(R[2, 0]) * np.pi / 2, 0.0)
    else:
        rpy = (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(R[2, 0]), np.arctan2(R[1, 0], R[0, 0]))
    return {"xyz": " ".join(f"{v:.10g}" for v in T[:3, 3]), "rpy": " ".join(f"{v:.10g}" for v in rpy)}


def shape(link, at, color=None, **geometry):
    """링크에 모양 하나를 덧붙인다. color를 주면 보이는 모양, 없으면 충돌체. geometry는 mesh=파일 | box=(크기) | cylinder=(반지름, 길이)."""
    part = ET.SubElement(link, "visual" if color else "collision")
    ET.SubElement(part, "origin", **origin(at))
    kind, value = next(iter(geometry.items()))
    attributes = {"mesh": lambda: {"filename": str(value), "scale": "0.001 0.001 0.001"}, "box": lambda: {"size": " ".join(map(str, value))}, "cylinder": lambda: {"radius": str(value[0]), "length": str(value[1])}}[kind]()
    ET.SubElement(ET.SubElement(part, "geometry"), kind, **attributes)
    if color:
        ET.SubElement(ET.SubElement(part, "material", name=f"tool_{len(link)}"), "color", rgba=color)


tree = ET.parse(ROBOT_URDF)
robot = tree.getroot()
for mesh in tree.iter("mesh"):  # 원본 폴더의 메시를 그대로 가리킨다
    mesh.set("filename", str(ROBOT_URDF.parent / mesh.get("filename")))
# 그리퍼는 flange(좌표계만 있는 링크)가 아니라 그것이 붙은 실제로 움직이는 링크에 직접 달고, 자세는 여기서 미리 곱해 넣는다.
# 고정 관절로 이어 놓고 변환기(merge_fixed_joints)에 합치게 하면 pitch 90도에서 방향이 틀어진다(~/화낙로봇/gripper.py에서 겪은 문제).
wrist, mount = "flange", GRIPPER
while (joint := next(j for j in robot.findall("joint") if j.find("child").get("link") == wrist)).get("type") == "fixed":
    mount, wrist = read_origin(joint) @ mount, joint.find("parent").get("link")
last = next(link for link in robot.findall("link") if link.get("name") == wrist)
parts = {p.name.split("_")[0]: p for p in sorted(GRIPPER_PARTS.glob("*.stl"))}  # "00" ~ "09"
assert len(parts) == 10, sorted(parts)
for number, path in parts.items():  # 면이 많은 부품은 줄여서 쓴다. 변환기가 메시를 USD로 옮기므로 이 파일은 변환할 때만 필요하다
    lite(trimesh.load(path, force="mesh", process=False), 20_000).export(MESHES / path.name)
for number in ("00", "01", "02", "03", "04", "05"):  # 카메라 브라켓, 익스텐션, 툴체인저 둘, 플랜지, 그리퍼 본체
    shape(last, mount, color="0.25 0.45 0.8 1" if number == "01" else "0.3 0.3 0.32 1", mesh=MESHES / parts[number].name)
shape(last, mount @ pose((0, 0, 0.1425)), cylinder=(0.054, 0.295))  # 브라켓부터 플랜지까지(CAD의 Z -5 ~ 290mm)
shape(last, mount @ pose((0, 0, 0.32525)), box=(0.066, 0.030, 0.0705))  # 그리퍼 본체(Z 290 ~ 360.5mm)
half_pin = np.array(((0, -4.04), (3.5, -2.02), (3.5, 2.02), (0, 4.04)))  # 닫으면 맞변 7mm 육각이 되는 핀의 반쪽(mm)
for name, sign, jaw, tip in (("finger_plus", 1, "06", "08"), ("finger_minus", -1, "07", "09")):
    link = ET.SubElement(robot, "link", name=name)
    inertial = ET.SubElement(link, "inertial")  # 너무 가벼운 링크는 PhysX에서 접촉을 파고든다. 조와 손끝을 합친 무게쯤으로 둔다
    ET.SubElement(inertial, "origin", xyz=f"{sign * 0.012} 0 0.39", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="0.2")
    ET.SubElement(inertial, "inertia", ixx="1e-4", ixy="0", ixz="0", iyy="1e-4", iyz="0", izz="1e-4")
    for number in (jaw, tip):
        shape(link, np.eye(4), color="0.6 0.62 0.65 1", mesh=MESHES / parts[number].name)
    shape(link, pose((sign * 0.01975, 0, 0.366)), box=(0.0235, 0.012, 0.028))  # 조
    shape(link, pose((sign * 0.012, 0, 0.39125)), box=(0.024, 0.016, 0.0575))  # 손끝 몸통(핀 위쪽)
    # 핀은 따로 볼록 껍질로 둔다. 몸통과 하나로 감싸면 핀 둘레가 채워져 구멍에 들어가지 않는다
    pin = trimesh.convex.convex_hull(np.array([(sign * x, y, z) for x, y in half_pin for z in (420.0, 440.0)]))
    pin.export(MESHES / f"pin_{name}.stl")
    shape(link, np.eye(4), mesh=MESHES / f"pin_{name}.stl")
    joint = ET.SubElement(robot, "joint", name=name, type="prismatic")
    ET.SubElement(joint, "origin", **origin(mount))
    ET.SubElement(joint, "parent", link=wrist)
    ET.SubElement(joint, "child", link=name)
    ET.SubElement(joint, "axis", xyz=f"{sign} 0 0")  # 두 조 모두 값이 커지면 벌어진다
    ET.SubElement(joint, "limit", lower="0", upper=str(STROKE), velocity="0.05", effort="200")

out = ASSETS / ROBOT
shutil.rmtree(out, ignore_errors=True)  # 남아 있으면 변환기가 덮어쓰지 않고 <이름>_1 폴더를 새로 만든다
out.mkdir(parents=True)
urdf = out / f"{ROBOT}.urdf"
tree.write(urdf, encoding="utf-8", xml_declaration=True)
usd = URDFImporter(URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out), merge_fixed_joints=True, fix_base=True, joint_target_type="position")).import_urdf()
print(f"[BUILD] {ROBOT} -> {usd}", flush=True)
app.close()
