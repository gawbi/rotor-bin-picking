"""깊이 영상 한 장에서 로터들의 6D 자세를 찾는다. 학습 없이 CAD 윗면 모양에 맞춰 본다 (numpy, scipy, cv2, trimesh).

    find(depth, K, eye, crate) -> [(윗면 좌표 4x4(월드), 노출 비율, 점수), ...]     집을 수 있는 것만 돌려준다

1. 깊이 -> 상자 좌표의 점군 -> 1mm 칸 높이 지도.
2. 구멍 후보: 반지름 9mm 원판으로 닫기(closing)한 지도보다 6mm 넘게 꺼진 덩어리 가운데, 안에 들어가는 원이 육각 구멍만 한 것.
   주변 최고 높이와 비교하면 안 된다. 로터를 집어낸 빈자리는 통째로 한 층 낮아서, 그 안에 보이는 아래층 로터의 구멍이 묻힌다.
3. 후보 둘레 고리(반지름 8.5~16.5mm)의 점으로 평면을 맞춘다 -> 법선(기울기)과 높이.
4. 점마다 "윗면에 있다/없다"를 매기고, CAD 윗면 모양을 돌리고 밀어 가며 그 표지와 가장 잘 맞는 yaw와 중심을 찾는다.
   높이 지도로 다시 만들지 않고 점에서 바로 CAD 모양을 찾아보므로, 화소가 성긴 곳에서도 빈칸 때문에 흔들리지 않는다.
5. 버린다: 점수가 낮다(로터 모양이 아니다), 위에 무언가 덮였다, 너무 기울었다(세워진 것).

자체 검사: python vision.py   (CAD로 합성한 깊이 영상에서 정답과 비교한다. 30초쯤 걸린다)
"""

import time

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from kinematics import pose, rot
from layout import CRATE_FLOOR, CRATE_INNER, CRATE_SIZE, ROTOR_R, ROTOR_STL, ROTOR_T

CELL = 0.001  # 높이 지도의 칸
PIT = 0.006  # 닫기한 지도보다 이만큼 넘게 낮으면 꺼진 곳이다(구멍 깊이는 14mm)
HOLE = (0.0045, 0.009)  # 꺼진 덩어리 안에 들어가는 원의 반지름. 육각 구멍은 6.2mm, 로터 셋 사이의 틈은 3.5mm
RING = (0.0085, 0.0165)  # 평면을 맞추는 고리. 구멍(7.2mm까지)과 돌기 골(17.8mm부터) 사이
ON = 0.0015  # 평면에서 이 안에 있는 점은 윗면에 있다
REACH = 0.017  # 모양을 맞춰 볼 때 쓰는 점의 범위(중심에서)
MIN_SCORE, MIN_EXPOSED, MAX_TILT = 0.5, 0.8, np.radians(15)
RES = 1e-4  # CAD 윗면 그림의 칸


def _face():
    """CAD의 윗면을 위에서 본 그림(True가 살이 있는 곳)과 그 넓이. 그림의 가운데가 로터 중심이고 [행, 열] = [y, x]다."""
    mesh = trimesh.load(ROTOR_STL, force="mesh", process=False)
    top = (mesh.face_normals[:, 2] > 0.99) & (mesh.triangles_center[:, 2] > ROTOR_T * 1000 - 0.01)
    half = int(0.02 / RES)
    image = np.zeros((2 * half + 1, 2 * half + 1), np.uint8)
    for triangle in mesh.triangles[top][:, :, :2] / 1000:  # 한꺼번에 칠하면 맞닿은 변에서 짝홀 규칙으로 구멍이 난다
        cv2.fillConvexPoly(image, np.round(triangle / RES + half).astype(np.int32), 1)
    return image.astype(bool), half, mesh.area_faces[top].sum() * 1e-6


FACE, HALF, FACE_AREA = _face()


def _on_face(xy, angles, shifts):
    """윗면 평면 위의 점들(N x 2)이, angle만큼 돌리고 shift만큼 민 CAD 윗면의 살 위에 있는가. (각 A x 이동 S x 점 N)"""
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    p = xy[None] - shifts[:, None]
    x, y = c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1]
    cell = lambda a: np.clip(np.round(a / RES).astype(int) + HALF, 0, 2 * HALF)  # noqa: E731
    return FACE[cell(y), cell(x)]


def _match(xy, on, angles, shifts):
    """점들의 표지 on(윗면에 있다)과 CAD 윗면이 얼마나 맞는가: 상관계수 (각 A x 이동 S)."""
    face = _on_face(xy, angles, shifts)
    f, o = face - face.mean(-1, keepdims=True), on - on.mean()
    return (f * o).sum(-1) / np.sqrt((f * f).sum(-1) * (o * o).sum() + 1e-12)


def find(depth, K, eye, crate, timing=None):
    """depth: 광축 방향 거리(m, H x W. 못 잰 화소는 0이나 nan). K: 3x3. eye: 카메라 광학 좌표(x 오른쪽, y 아래, z 앞)의 월드 자세. crate: 상자의 월드 자세.

    timing: 리스트를 주면 평면까지 맞춘 후보마다 (상자 좌표의 높이 m, CAD 겹쳐 맞추기에 든 시간 s, 받아들였는가)를 채운다.
    sim.py --pipeline이 "첫 로터만 맞추고 나머지는 이동 중에" 계산할 때의 시간을 여기서 나눈다. 결과는 timing과 관계없이 같다.
    """
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    far = depth[v, u]
    points = np.column_stack(((u - K[0, 2]) * far / K[0, 0], (v - K[1, 2]) * far / K[1, 1], far))
    to_crate = np.linalg.inv(crate) @ eye
    points = points @ to_crate[:3, :3].T + to_crate[:3, 3]
    half = np.array(CRATE_INNER) / 2 - 0.001
    keep = (np.abs(points[:, :2]) < half).all(axis=1) & (points[:, 2] > CRATE_FLOOR - 0.005) & (points[:, 2] < CRATE_SIZE[2] + 0.03)
    points, far = points[keep], far[keep]
    if len(points) < 1000:
        return []

    shape = np.ceil(2 * half[::-1] / CELL).astype(int)
    cell = np.minimum(((points[:, 1::-1] + half[::-1]) / CELL).astype(int), shape - 1)
    order = np.argsort(points[:, 2])  # 낮은 점부터 써서 칸마다 가장 높은 점이 남는다
    height = np.full(shape, CRATE_FLOOR - 0.005)  # 점이 없는 칸(가려진 구멍 바닥)은 낮은 곳으로 친다
    height[cell[order, 0], cell[order, 1]] = points[order, 2]
    disc = np.hypot(*np.mgrid[-9:10, -9:10]) <= 9
    pits = (ndimage.grey_closing(height, footprint=disc) - height > PIT).astype(np.uint8)
    inner = cv2.distanceTransform(pits, cv2.DIST_L2, 5) * CELL
    count, blobs = cv2.connectedComponents(pits)
    names = np.arange(1, count)
    centers, radii = ndimage.maximum_position(inner, blobs, names), ndimage.maximum(inner, blobs, names)

    tree, found = cKDTree(points[:, :2]), []
    for (row, column), radius in zip(centers, np.atleast_1d(radii)):
        if not HOLE[0] < radius < HOLE[1]:
            continue
        center = (np.array((column, row)) + 0.5) * CELL - half
        near = tree.query_ball_point(center, ROTOR_R + 0.002)
        local, distance = points[near] - (*center, 0), np.linalg.norm(points[near, :2] - center, axis=1)
        ring = local[(distance > RING[0]) & (distance < RING[1])]
        if len(ring) < 50:
            continue
        # 평면 z = ax + by + c. 가운데 높이 근처의 점으로 한 번, 거기서 1mm 안의 점으로 한 번 더 맞춘다(덮은 것과 틈을 뺀다)
        design = np.column_stack((ring[:, :2], np.ones(len(ring))))
        use = np.abs(ring[:, 2] - np.median(ring[:, 2])) < 0.003
        for _ in range(2):
            a, b, c = np.linalg.lstsq(design[use], ring[use, 2], rcond=None)[0]
            use = np.abs(design @ (a, b, c) - ring[:, 2]) < 0.001
            if use.sum() < 50:
                break
        normal = np.array((-a, -b, 1.0)) / np.sqrt(a * a + b * b + 1)
        if use.sum() < 50 or np.arccos(normal[2]) > MAX_TILT:
            continue
        x_axis = np.array((1.0, 0.0, a)) / np.hypot(1, a)  # 상자의 X 방향을 평면에 눕힌 것
        plane = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
        local = (local - (0, 0, c)) @ plane  # 평면 좌표: (x, y, 평면에서의 높이)
        local = local[np.hypot(local[:, 0], local[:, 1]) < REACH]
        everything, covered = local[:, :2], local[:, 2] > ON
        # 모양을 맞출 때 빼는 점 둘. 평면보다 위의 점: 이 로터를 덮은 다른 것이다(그 테두리가 가짜 윤곽이 된다. 노출 비율을 셀 때만 쓴다).
        # 로터 두께 안에 있는 점: 구멍의 벽이다. 비스듬히 보면 벽이 여러 화소에 찍히는데 전부 테두리 한 줄에 몰려서,
        # 넣으면 중심이 화면 바깥쪽으로 끌려간다(상자 끝에서 0.3mm, 실측).
        began = time.perf_counter()
        fair = ~covered & ~((local[:, 2] < -ON) & (local[:, 2] > 0.001 - ROTOR_T))
        xy, on = everything[fair], local[fair, 2] > -ON

        def tune(angles, shift, reach, pitch):
            """angles 가운데 가장 맞는 yaw를 고르고, 그 yaw에서 중심을 ±reach칸(칸은 pitch) 밀어 본다."""
            yaw = angles[np.argmax(_match(xy, on, angles, shift[None])[:, 0])]
            shifts = shift + np.mgrid[-reach : reach + 1, -reach : reach + 1].reshape(2, -1).T * pitch
            scores = _match(xy, on, np.array((yaw,)), shifts)[0]
            return yaw, shifts[np.argmax(scores)], scores.max()

        # 윗면에는 주기가 다른 무늬가 둘 있다: 열쇠 구멍과 슬릿 10개(36도)와 육각 구멍(60도). 넓이는 열쇠 구멍 쪽이 여덟 배라서
        # 한꺼번에 맞추면 열쇠 구멍만 맞고 육각은 틀린 36도의 배수에 걸린다. 그래서 36도 안에서 위상과 중심을 먼저 잡고,
        # 36도씩 돌린 다섯 후보 가운데 하나를 육각 구멍 둘레의 점만으로 고른다(~/my_lite6_lab/real2sim/part_yaw.py와 같은 순서).
        shift = np.zeros(2)
        for _ in range(2):
            yaw, shift, _ = tune(np.radians(np.arange(0, 36, 3.0)), shift, 6, 0.00025)
        hexagon = np.hypot(*(xy - shift).T) < 0.009
        turns = yaw + np.radians(36) * np.arange(5)
        shifts = shift + np.mgrid[-3:4, -3:4].reshape(2, -1).T * 0.00025  # 육각이 어긋난 채 잡은 중심은 0.5mm쯤 밀려 있어서 같이 다시 찾는다
        turn, best = np.unravel_index(np.argmax(scores := _match(xy[hexagon], on[hexagon], turns, shifts)), (5, len(shifts)))
        yaw, shift, score = tune(turns[turn] + np.radians(np.arange(-3, 3.01, 0.5)), shifts[best], 4, 0.0001)
        face = _on_face(everything, np.array((yaw,)), shift[None])[0, 0]
        expected = FACE_AREA * (K[0, 0] / np.median(far[near])) ** 2  # 다 보인다면 윗면에 떨어질 점의 수
        exposed = (~covered)[face].mean() if face.sum() > 0.5 * expected else 0.0
        accepted = score >= MIN_SCORE and exposed >= MIN_EXPOSED
        if timing is not None:
            timing.append((float(c), time.perf_counter() - began, accepted))
        if not accepted:
            continue
        top = pose((*center, c), plane) @ pose((*shift, 0), rot((0, 0, 1), yaw))
        found.append((crate @ top, float(exposed), float(score)))
    return found


def errors(found, truth):
    """찾은 윗면 좌표와 정답 윗면 좌표의 차이: (옆으로 m, 법선 방향 m, 기울기 rad, yaw rad). yaw는 60도 주기로 본다(육각 구멍)."""
    move = np.linalg.inv(truth) @ found
    yaw = np.arctan2(move[1, 0], move[0, 0])
    period = np.pi / 3
    return np.hypot(move[0, 3], move[1, 3]), abs(move[2, 3]), np.arccos(np.clip(move[2, 2], -1, 1)), abs((yaw + period / 2) % period - period / 2)


if __name__ == "__main__":
    from layout import STACK, EYE_K, EYE_SIZE, PITCH, nest, scan, top_of

    rng = np.random.default_rng(1)
    crate = STACK[1]
    eye = scan(crate)[1]
    rotors = [pose(spot[:3], rot((0, 0, 1), spot[3])) for spot in nest(2, rng)]
    gone = set(51 + rng.choice(51, 10, replace=False))  # 위층에서 열 개를 집어냈다: 빈자리로 아래층이 보인다
    kept = [i for i in range(102) if i not in gone]
    upper = [i for i in kept if i >= 51]
    under = upper[20], next(i for i in upper if np.allclose(rotors[i][:2, 3] - rotors[upper[20]][:2, 3], (PITCH, 0), atol=0.002))
    scene = [rotors[i] for i in kept]
    lifted = rotors[min(gone)] @ pose((0, 0, 0.004), rot((0.6, 0.8, 0), np.radians(8)))  # 빈자리 하나에는 8도 기운 로터
    middle = (rotors[under[0]][:3, 3] + rotors[under[1]][:3, 3]) / 2
    stacked = pose(middle + (0, 0, ROTOR_T + 0.0005), rot((0, 0, 1), 0.4))  # 이웃한 두 로터에 걸쳐 얹힌 로터: 밑의 둘은 덮여서 집으면 안 된다
    scene += [lifted, stacked]
    must = [i for i in upper if i not in under]  # 반드시 찾아야 하는 것: 덮이지 않은 위층 + 기운 것 + 얹힌 것
    truth = [crate @ top_of(T) for T in [rotors[i] for i in must] + [lifted, stacked]]  # 월드 좌표

    mesh = trimesh.load(ROTOR_STL, force="mesh")
    mesh.apply_scale(0.001)
    floor = trimesh.Trimesh(np.array(((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))) * 0.3 + (0, 0, CRATE_FLOOR), ((0, 1, 2), (0, 2, 3)))
    world = trimesh.util.concatenate([mesh.copy().apply_transform(crate @ T) for T in scene] + [floor.apply_transform(crate)])
    # 상자 안쪽이 찍히는 화소만 광선을 쏜다
    corners = np.array([(sx * CRATE_INNER[0] / 2, sy * CRATE_INNER[1] / 2, z, 1) for sx in (-1, 1) for sy in (-1, 1) for z in (CRATE_FLOOR, CRATE_SIZE[2])])
    seen = (np.linalg.inv(eye) @ crate @ corners.T)[:3]
    pixel = EYE_K @ (seen / seen[2])
    u0, v0 = np.floor(pixel[:2].min(axis=1)).astype(int)
    u1, v1 = np.ceil(pixel[:2].max(axis=1)).astype(int)
    u, v = (a.ravel() for a in np.meshgrid(np.arange(u0, u1), np.arange(v0, v1)))
    rays = np.column_stack(((u - EYE_K[0, 2]) / EYE_K[0, 0], (v - EYE_K[1, 2]) / EYE_K[1, 1], np.ones(len(u)))) @ eye[:3, :3].T
    depth = np.zeros(EYE_SIZE[::-1])
    for start in range(0, len(u), 40000):
        part = slice(start, start + 40000)
        hit, ray, _ = world.ray.intersects_location(np.tile(eye[:3, 3], (len(u[part]), 1)), rays[part], multiple_hits=False)
        depth[v[part][ray], u[part][ray]] = (hit - eye[:3, 3]) @ eye[:3, 2]

    noisy = depth + rng.normal(0, 0.00015, depth.shape) * (depth > 0)  # 깊이 노이즈 0.15mm, 화소 3% 결손, 지름 6mm쯤의 결손 20곳
    noisy[rng.random(depth.shape) < 0.03] = 0
    for _ in range(20):
        cv2.circle(noisy, (int(rng.integers(u0, u1)), int(rng.integers(v0, v1))), 6, 0.0, -1)
    for name, image in (("깨끗한 깊이", depth), ("노이즈와 결손", noisy)):
        found = find(image, EYE_K, eye, crate)
        tops = np.array([T[:3, 3] for T, _, _ in found])
        pairs = [(np.linalg.norm(tops - t[:3, 3], axis=1).argmin(), t) for t in truth]
        missed = sum(np.linalg.norm(tops[i] - t[:3, 3]) > 0.005 for i, t in pairs)
        assert missed == 0, f"{name}: 찾아야 할 {len(truth)}개 중 {missed}개를 놓쳤다"
        for n in under:  # 덮인 둘은 나오면 안 된다
            assert np.linalg.norm(tops - (crate @ top_of(rotors[n]))[:3, 3], axis=1).min() > 0.005, f"{name}: 덮인 로터 {n}을 집으려 한다"
        everything = [crate @ top_of(T) for T in scene]  # 찾은 것은 무엇이든(빈자리로 보이는 아래층 포함) 실제 로터와 맞아야 한다
        worst = np.max([errors(T, min(everything, key=lambda t: np.linalg.norm(t[:3, 3] - T[:3, 3]))) for T, _, _ in found], axis=0)
        assert worst[0] < 0.001 and worst[1] < 0.001 and worst[2] < np.radians(2) and worst[3] < np.radians(3), f"{name}: 최대 오차 {worst}"
        mean = np.mean([errors(found[i][0], t) for i, t in pairs], axis=0)
        print(f"{name}: 찾아야 할 {len(truth)}개 모두 찾음(전체 {len(found)}개). 최대 오차 옆 {worst[0] * 1000:.2f} mm, 높이 {worst[1] * 1000:.2f} mm, 기울기 {np.degrees(worst[2]):.2f}도, yaw {np.degrees(worst[3]):.2f}도 / 평균 옆 {mean[0] * 1000:.2f} mm, yaw {np.degrees(mean[3]):.2f}도")
    print("vision 통과")
