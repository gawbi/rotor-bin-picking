"""URDF 직렬 체인의 정기구학·야코비안·역기구학 (numpy만 쓴다. Isaac Sim 없이 돈다).

팔의 모든 움직임은 여기서 미리 풀어 관절 경로로 만든 뒤 시뮬레이터에 넘긴다(arm.py).
움직이기 전에 "닿는가"를 알 수 있고, 시뮬레이터 없이 test_kinematics.py로 검증할 수 있다.

자세는 4x4 동차변환(base 기준), 관절각은 rad, 길이는 m.
"""

import xml.etree.ElementTree as ET

import numpy as np


def rot(axis, angle):
    """단위 축 둘레로 angle만큼 도는 3x3 회전(로드리게스)."""
    x, y, z = axis
    k = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def rotvec(r):
    """3x3 회전 -> 회전벡터(축 x 각). rot()의 역."""
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:  # 180도 근처: 반대칭 부분이 0이 되므로 대칭 부분에서 축을 꺼낸다
        axis = np.sqrt(np.clip((np.diag(r) + 1) / 2, 0, None))
        i = int(np.argmax(axis))
        axis = np.sign(r[i] + r[:, i] + 1e-12) * axis  # i번째 성분을 양수로 두고 나머지 부호를 맞춘다
        return angle * axis / np.linalg.norm(axis)
    return angle / (2 * np.sin(angle)) * np.array((r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]))


def quat_to_rot(q):
    """쿼터니언 (w, x, y, z) -> 3x3 회전."""
    w, x, y, z = q
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
        )
    )


def pose(position, rotation=None):
    t = np.eye(4)
    t[:3, 3] = position
    if rotation is not None:
        t[:3, :3] = rotation
    return t


def frame(x_axis, y_hint, position=(0, 0, 0)):
    """X축이 x_axis를 향하고 Y축이 y_hint에 가장 가까운 직교 좌표계. 툴 자세를 말로 적을 때 쓴다."""
    x = np.asarray(x_axis, float) / np.linalg.norm(x_axis)
    y = np.asarray(y_hint, float) - np.dot(y_hint, x) * x
    y /= np.linalg.norm(y)
    return pose(position, np.column_stack((x, y, np.cross(x, y))))


def interpolate(a, b, t):
    """자세 a에서 b로 t(0..1)만큼: 위치는 직선, 방향은 최단 회전."""
    out = pose(a[:3, 3] + (b[:3, 3] - a[:3, 3]) * t)
    v = rotvec(a[:3, :3].T @ b[:3, :3])
    angle = np.linalg.norm(v)
    out[:3, :3] = a[:3, :3] @ (rot(v / angle, angle * t) if angle > 1e-9 else np.eye(3))
    return out


def _origin(joint):
    o = joint.find("origin")
    xyz = np.array(o.get("xyz", "0 0 0").split(), float) if o is not None else np.zeros(3)
    r, p, y = np.array(o.get("rpy", "0 0 0").split(), float) if o is not None else np.zeros(3)
    return pose(xyz, rot((0, 0, 1), y) @ rot((0, 1, 0), p) @ rot((1, 0, 0), r))


class Chain:
    """URDF의 base 링크에서 tip 링크까지의 직렬 체인. tool은 tip 기준 고정 오프셋(4x4)."""

    def __init__(self, urdf_path, base, tip, tool=None):
        self.urdf, self.base = urdf_path, base
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
        path, link = [], tip
        while link != base:
            assert link in joints, f"{urdf_path}: {base} -> {tip} 로 가는 길에 {link} 의 부모 관절이 없다"
            path.append(joints[link])
            link = joints[link].find("parent").get("link")
        # 고정 관절은 다음 가동 관절의 원점(또는 tool)에 접어 넣는다.
        self.names, self.origins, self.axes, lower, upper, speed, prismatic = [], [], [], [], [], [], []
        pending = np.eye(4)
        for j in reversed(path):
            pending = pending @ _origin(j)
            if j.get("type") == "fixed":
                continue
            assert j.get("type") in ("revolute", "prismatic"), f"{j.get('name')}: {j.get('type')} 관절은 다루지 않는다"
            axis = np.array(j.find("axis").get("xyz").split(), float)
            limit = j.find("limit")
            self.names.append(j.get("name"))
            self.origins.append(pending)
            self.axes.append(axis / np.linalg.norm(axis))
            prismatic.append(j.get("type") == "prismatic")
            lower.append(float(limit.get("lower")))
            upper.append(float(limit.get("upper")))
            speed.append(float(limit.get("velocity")))
            pending = np.eye(4)
        self.tail = pending @ (np.eye(4) if tool is None else tool)
        self.lower, self.upper, self.speed = np.array(lower), np.array(upper), np.array(speed)
        self.prismatic = prismatic
        self.n = len(self.names)

    def upto(self, link):
        """같은 URDF에서 같은 base부터 link까지의 체인(툴 없음). FK가 시뮬레이터와 맞는지 볼 때 쓴다."""
        return Chain(self.urdf, self.base, link)

    def fk(self, q, jacobian=False):
        """툴 자세(base 기준). jacobian=True면 (자세, 6xN 야코비안: 위 3행 선속도, 아래 3행 각속도)."""
        t = np.eye(4)
        origins, axes = [], []
        for origin, axis, prismatic, angle in zip(self.origins, self.axes, self.prismatic, q):
            t = t @ origin
            origins.append(t[:3, 3].copy())
            axes.append(t[:3, :3] @ axis)
            t = t @ (pose(axis * angle) if prismatic else pose((0, 0, 0), rot(axis, angle)))
        t = t @ self.tail
        if not jacobian:
            return t
        jac = np.zeros((6, self.n))
        for i, (o, a) in enumerate(zip(origins, axes)):
            jac[:, i] = np.concatenate((a, np.zeros(3)) if self.prismatic[i] else (np.cross(a, t[:3, 3] - o), a))
        return t, jac

    def ik(self, target, seed, tol=(2e-4, 2e-3), iterations=60):
        """target 자세가 되는 관절각. seed에서 출발해 같은 가지(팔꿈치·손목 방향)에 머문다. 못 풀면 None.

        감쇠 최소제곱. 감쇠는 오차가 줄면 같이 줄여서, 특이점 근처에서는 안정적이고 끝에서는 정확하다.
        """
        q = np.array(seed, float)
        for _ in range(iterations):
            t, jac = self.fk(q, jacobian=True)
            error = np.concatenate((target[:3, 3] - t[:3, 3], t[:3, :3] @ rotvec(t[:3, :3].T @ target[:3, :3])))
            if np.linalg.norm(error[:3]) < tol[0] and np.linalg.norm(error[3:]) < tol[1]:
                return q
            damping = 1e-4 + 0.05 * min(1.0, np.linalg.norm(error))
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), error)
            step *= min(1.0, 0.4 / (np.abs(step).max() + 1e-12))  # 한 번에 0.4rad 넘게 뛰지 않는다
            q = np.clip(q + step, self.lower, self.upper)
        return None

    def line(self, start_q, target, step=0.02):
        """start_q의 툴 자세에서 target까지 직선으로 가는 관절 경로(K x N). 도중에 못 푸는 점이 있으면 None.

        step(m)마다 한 점씩 풀고, 방향은 6도마다 한 점이 되게 나눈다. 점 사이는 관절 보간으로 잇는다.
        """
        a = self.fk(start_q)
        distance = np.linalg.norm(target[:3, 3] - a[:3, 3])
        turn = np.linalg.norm(rotvec(a[:3, :3].T @ target[:3, :3]))
        count = max(1, int(np.ceil(max(distance / step, turn / 0.1))))
        path = [np.array(start_q, float)]
        for i in range(1, count + 1):
            q = self.ik(interpolate(a, target, i / count), path[-1])
            if q is None or np.abs(q - path[-1]).max() > 0.5:  # 가지가 바뀌면(관절이 휙 도는 해) 직선이 아니다
                return None
            path.append(q)
        return np.array(path)
