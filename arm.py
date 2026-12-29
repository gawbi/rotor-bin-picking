"""M-20iD/25 + 로터 그리퍼. 움직임은 kinematics.py로 미리 풀어 관절 경로로 만든 뒤 따라간다.

팔 부분은 ~/화낙로봇/arm.py에서 가져왔다(서보 주기 보간, 5차 곡선, 도착 판정). 그리퍼는 새로 썼다: 조를 벌려 구멍 안쪽을 잡는다.
프로그램은 제너레이터로 쓴다. 명령마다 `yield from`으로 끝날 때까지 기다린다:

    yield from arm.reach(target)                    # 툴이 target(월드 4x4)이 되는 곳으로 관절 이동
    arrived = yield from arm.movel(target, 0.05)    # 툴을 직선으로. 무언가에 막혀 못 갔으면 False
    width = yield from arm.grip()                   # 조를 벌려 잡고, 조 하나가 벌어진 거리(m)를 돌려받는다
    yield from arm.release()
"""

import numpy as np

from layout import ASSETS, BASE, GRASP, GRIP_FORCE, HALF_TURN, HOME, ROBOT, STROKE, TCP, back, chain, solve

FINGERS = ["finger_plus", "finger_minus"]
FINGER_GAINS = (1e5, 1e3)  # 조의 강성 N/m, 감쇠 N·s/m
FINGER_SPEED = 0.02  # 조 하나가 움직이는 속도 m/s
OPEN_FORCE = 100.0  # 쥐고 있지 않을 때 조의 힘 한계 N. 낮으면 무언가에 스칠 때 조가 밀려난다
HOLD = 0.0008  # 쥔 채 붙들 때 목표를 멈춘 자리보다 이만큼 더 벌려 둔다. 구동력이 힘 한계에 걸리기에 충분하고, 놓쳐도 이만큼만 더 벌어진다
CARRY_SPEED = 0.5  # 쥐고 옮길 때의 관절 속도 한계(비율). 기본값이고 sim.py의 --carry로 바꾼다
SETTLE = 0.012  # 이동이 끝났다고 보는 관절 오차 rad(~/화낙로봇에서 잰 값: 정상일 때 9mrad까지, 막히면 60mrad 넘게)


class Unreachable(RuntimeError):
    """가려는 자세에 닿지 못한다(작업 영역 밖이거나 직선 경로 중간에 특이점)."""


def smooth(t):
    """0..1 -> 0..1. 시작과 끝에서 속도와 가속도가 0인 5차 곡선."""
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (10 - 15 * t + 6 * t * t)


def joint_time(fitted, a, b, speed):
    """관절 이동 a -> b에 걸리는 명령 시간(s). 5차 곡선의 최고 속도(평균의 1.875배)가 관절마다 속도 한계의 speed배가 되게 한다."""
    return max(1.875 * np.max(np.abs(np.asarray(b) - a) / (fitted.speed * speed)), 0.3)


def line_time(fitted, path, speed, turn=1.5, floor=0.3):
    """직선 경로(관절 K x 6)를 speed(m/s), turn(rad/s)으로 가는 명령 시간(s). 특이점 근처처럼 관절이 빨리 돌아야 하면 저절로 느려진다.

    floor: 명령 하나의 최소 시간. 이어 가는 접점의 짧은 쪽은 0으로 둔다(sim.py --blend, tools/remaining.py의 이어 가기 모델과 같다)."""
    start, end = fitted.fk(path[0]), fitted.fk(path[-1])
    distance = np.linalg.norm(end[:3, 3] - start[:3, 3])
    angle = np.arccos(np.clip((np.trace(start[:3, :3].T @ end[:3, :3]) - 1) / 2, -1, 1))
    joints = np.max(np.abs(np.diff(path, axis=0)) / fitted.speed) * (len(path) - 1)
    return max(1.875 * max(distance / speed, angle / turn, joints), floor)


class Arm:
    def __init__(self, stage, path="/World/Robot", tcp=TCP):
        """tcp는 로봇 플랜지 면에서 툴 끝까지. 툴을 바꿔 달면 use()로 바꾼다."""
        from pxr import Gf, UsdGeom  # Kit이 뜬 뒤에만 임포트할 수 있다. 위의 시간 계산은 Kit 없이 쓴다(tools/worktime.py)

        self.path, self.chain, self.base = path, chain(tcp), BASE
        self.joints = self.chain.names + FINGERS
        UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*BASE[:3, 3]))
        robot = stage.DefinePrim(path + "/robot")
        robot.GetReferences().AddReference(str(ASSETS / ROBOT / ROBOT / f"{ROBOT}.usda"))
        robot.GetVariantSet("Physics").SetVariantSelection("physx")
        self.home = self.q = solve(self.chain, np.linalg.inv(BASE) @ HOME)
        self.velocity = np.zeros(6)
        self.lead = 0.0  # 이 프레임에서 아직 보내지 않은 구간(s). substep()이 줄여 간다
        self.width = 0.0  # 지금 명령하고 있는 조 하나의 벌림(0 = 닫힘: 두 반쪽이 맞변 7mm 육각 핀이 된다)
        self.holding = False
        self.carry = CARRY_SPEED
        self.dt = 1 / 60
        self.clock = lambda: 0.0  # 경고에 찍을 시뮬레이션 시간. sim.py가 넣어 준다
        self.art = None

    # ── 씬 준비 ──────────────────────────────────────────────────────────────
    def finish_stage(self, stage, grip_material):
        """에셋이 로드된 뒤 한 번. 손끝의 충돌체에 로터와 같은 접촉 여유(1mm)와 마찰 재질을 준다."""
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

        robot = stage.GetPrimAtPath(self.path + "/robot")
        for prim in Usd.PrimRange(robot):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                self.root = str(prim.GetPath())
                PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
            if prim.GetName().startswith("pin_finger"):
                prim.SetInstanceable(False)  # 핀의 충돌체는 인스턴스 안에 있어서, 풀어야 속성을 줄 수 있다
        links = [prim for prim in Usd.PrimRange(robot) if prim.GetName() in FINGERS and prim.IsA(UsdGeom.Xform)]
        assert len(links) == 2, [str(prim.GetPath()) for prim in links]
        for link in links:
            grip_material(link)
            for prim in Usd.PrimRange(link):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    offsets = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    offsets.CreateContactOffsetAttr(0.001)
                    offsets.CreateRestOffsetAttr(0.0)

    def connect(self):
        """Play 이후 한 번: 물리 뷰를 잡고, 게인을 주고, home 자세로 옮긴다."""
        from isaacsim.core.experimental.prims import Articulation  # Kit이 뜬 뒤에만 임포트할 수 있다
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

        self.art = Articulation(self.root)
        SimulationManager.register_callback(self.substep, SimulationEvent.PHYSICS_PRE_STEP)
        names = self.art.dof_names
        assert sorted(names) == sorted(self.joints), f"관절이 URDF와 다르다 {names}"
        self.order = [names.index(n) for n in self.joints]
        stiffness, damping = np.zeros(8), np.zeros(8)
        stiffness[self.order] = [1e6] * 3 + [1e5] * 3 + [FINGER_GAINS[0]] * 2  # 손목 세 축은 큰 관절의 1/10
        damping[self.order] = [2e4] * 3 + [2e3] * 3 + [FINGER_GAINS[1]] * 2
        self.art.set_dof_gains(stiffness[None], damping[None])
        self.art.set_solver_iteration_counts([64], [1])  # TGS에서 속도 반복은 1이면 된다. 많으면 쥔 것이 미끄러진다
        # 실제 제어기의 중력 보상에 해당한다. 켜 두면 PD만으로는 팔을 뻗었을 때 끝이 몇 mm 처진다.
        self.art.set_link_enabled_gravities(np.zeros((1, self.art.num_links), dtype=bool))
        self.art.set_dof_positions(self._targets()[None])
        self._send()
        self.finger_force(OPEN_FORCE)

    def check(self, link, link_world):
        """URDF로 푼 FK가 시뮬레이터와 맞는지. link는 URDF 링크 이름, link_world는 그 링크의 실제 월드 위치."""
        expected = (self.base @ self.chain.upto(link).fk(self.measured()[0]))[:3, 3]
        error = np.linalg.norm(expected - link_world)
        print(f"[ARM] 기구학 확인: {link} 위치 오차 {error * 1000:.2f} mm", flush=True)
        assert error < 2e-3, f"URDF와 USD가 다르다. {link} 위치 오차 {error * 1000:.1f} mm"

    def _targets(self):
        out = np.zeros(8)
        out[self.order] = [*self.q, self.width, self.width]
        return out

    def _send(self):
        velocity = np.zeros(8)
        velocity[self.order[:6]] = self.velocity  # 속도 목표를 같이 줘야 프레임 사이에서 끊기지 않고 따라온다
        self.art.set_dof_position_targets(self._targets()[None])
        self.art.set_dof_velocity_targets(velocity[None])
        self.lead = self.dt

    def substep(self, dt, _context=None):
        """물리 걸음 직전마다: 위치 목표를 이 프레임의 끝 자세(self.q)까지 일정한 속도로 나눠 보낸다(서보 주기의 보간).

        프레임마다 한 번만 보내면 목표가 계단처럼 뛰어 팔 속도가 60Hz로 출렁이고, 쥔 것이 그때마다 조금씩 밀린다.
        """
        if self.lead > 0.0 and self.velocity.any():
            self.lead = max(0.0, self.lead - dt)
            target = self._targets()
            target[self.order[:6]] -= self.velocity * self.lead
            self.art.set_dof_position_targets(target[None])

    def finger_force(self, newtons):
        effort = self.art.get_dof_max_efforts().numpy()[0]
        effort[self.order[6:]] = newtons
        self.art.set_dof_max_efforts(effort[None])

    # ── 상태 ────────────────────────────────────────────────────────────────
    def measured(self):
        """지금 실제 (팔 관절각 6개, 조 하나의 벌림 m: 두 조의 평균)."""
        q = self.art.get_dof_positions().numpy()[0][self.order]
        # NaN은 어떤 비교도 거짓이라 "잡았는가", "도착했는가" 검사를 전부 통과해 버린다. 여기서 멈춘다.
        assert np.isfinite(q).all(), "물리가 발산했다(관절값 NaN). 접촉이나 게인을 확인한다"
        return q[:6], float(q[6:].mean())

    def use(self, tcp):
        """툴을 바꿔 달았다: 이제부터 툴 끝은 플랜지에서 tcp(m)다. 관절각은 그대로다."""
        self.chain = chain(tcp)

    def tool(self, q=None):
        """툴 자세(월드). q를 주지 않으면 명령 중인 자세."""
        return self.base @ self.chain.fk(self.q if q is None else q)

    def solve(self, target):
        """월드 자세 target이 되는 관절각. 지금 자세와 시드에서 풀어, 가장 적게 움직이는 해를 고른다."""
        q = solve(self.chain, np.linalg.inv(self.base) @ target, self.q)
        if q is None:
            raise Unreachable(f"{np.round(target[:3, 3], 3)} 에 닿지 못한다")
        return q

    def prefer(self, target, clearance):
        """조 두 개는 대칭이라 툴 축 둘레로 반 바퀴 돌려 잡아도 같다. 둘 중 지금 자세에서 덜 움직이는 쪽을 돌려준다.

        물러난 자세에 닿고, 거기서 target까지 직선으로 들어갈 수 있는 쪽만 친다. 둘 다 안 되면 None.
        """
        options = []
        for option in (target, target @ HALF_TURN):
            q = solve(self.chain, np.linalg.inv(self.base) @ back(option, clearance), self.q)
            if q is not None and self.chain.line(q, np.linalg.inv(self.base) @ option) is not None:
                options.append((q, option))
        return min(options, key=lambda found: np.abs(found[0] - self.q).max())[1] if options else None

    # ── 명령 (제너레이터) ────────────────────────────────────────────────────
    def wait(self, seconds):
        t = 0.0
        while t < seconds:
            t += self.dt
            self._send()
            yield

    def _follow(self, path, duration, blend=0.0):
        """관절 경로(K x 6)를 duration초에 걸쳐 따라가고, 실제 관절이 따라올 때까지 기다린다. 도착했으면 True.

        blend > 0이면 다음 명령으로 이어 간다(CNT): 명령 시간의 끝 blend 비율을 건너뛰고 도착 판정을 기다리지 않는다.
        5차 곡선이라 끝 5%에서 가는 거리는 경로의 0.12%뿐이다. 자유 공간의 접점에만 쓴다(넣기 앞뒤, 쥐기와 놓기 앞에는 쓰지 않는다).
        """
        last = len(path) - 1
        t = 0.0
        while t < duration * (1.0 - blend):
            t += self.dt
            s = smooth(t / duration) * last
            i = min(int(s), last - 1)
            q = path[i] + (path[i + 1] - path[i]) * (s - i)
            self.velocity, self.q = (q - self.q) / self.dt, q
            self._send()
            yield
        if blend > 0.0:  # 지금 명령 자세(self.q)에서 다음 명령이 시작한다
            self.velocity = np.zeros(6)
            return True
        self.q, self.velocity = np.array(path[-1]), np.zeros(6)
        for _ in range(int(2.0 / self.dt)):
            self._send()
            if np.abs(self.measured()[0] - self.q).max() < SETTLE:
                return True
            yield
        error = np.abs(self.measured()[0] - self.q)
        print(f"[{self.clock():7.1f}s] [ARM] 경고: 목표 자세에 못 미쳤다(무언가에 막혔을 수 있다). 관절 오차 {np.round(error, 3)}, 목표 {np.round(self.q, 2)}", flush=True)
        return False

    def movej(self, q, speed=0.9, blend=0.0):
        """관절 보간 이동. speed는 각 관절 속도 한계에 대한 비율. blend는 _follow 참고."""
        q = np.array(q, float)
        if self.holding:  # 쥔 것이 핀에서 밀리지 않게 천천히 간다
            speed = min(speed, self.carry)
        return (yield from self._follow(np.array((self.q, q)), joint_time(self.chain, self.q, q, speed), blend))

    def movel(self, target, speed=0.4, turn=1.5, blend=0.0, floor=0.3):
        """툴을 월드 자세 target까지 직선으로. speed m/s, turn rad/s. blend는 _follow, floor는 line_time 참고."""
        local = np.linalg.inv(self.base) @ target
        path = self.chain.line(self.q, local)
        if path is None:
            raise Unreachable(f"{np.round(target[:3, 3], 3)} 까지 직선으로 갈 수 없다")
        return (yield from self._follow(path, line_time(self.chain, path, speed, turn, floor), blend))

    def reach(self, target, speed=0.9, blend=0.0):
        """툴이 월드 자세 target이 되는 곳으로 관절 이동."""
        return (yield from self.movej(self.solve(target), speed, blend))

    def _slew(self, width):
        """명령 벌림을 width 쪽으로 한 프레임만큼 옮긴다. 다 왔으면 True."""
        step = FINGER_SPEED * self.dt
        self.width += float(np.clip(width - self.width, -step, step))
        return abs(width - self.width) < 1e-9

    def release(self):
        """조를 닫는다(쥔 것을 놓는다)."""
        self.finger_force(OPEN_FORCE)
        self.holding = False
        for _ in range(int(2.0 / self.dt)):
            arrived = self._slew(0.0)
            self._send()
            yield
            if arrived and self.measured()[1] < 0.0005:
                return

    def grip(self, force=GRIP_FORCE):
        """조를 force(N)로 벌린다. 조가 멈추면 끝나고, 조 하나가 벌어진 거리(m)를 돌려준다.

        구멍 안이면 핀의 변이 구멍의 변에 닿는 곳(2.5~2.7mm)에서 멈추고, 아무것도 없으면 끝(STROKE)까지 간다.
        쥔 뒤에는 목표를 멈춘 자리보다 HOLD만큼 더 벌려 두어 힘 한계에 걸린 채로 붙든다.
        shortcut: 두 조를 묶는 기구(실물은 한 구동기가 두 조를 같이 민다)는 넣지 않았다. 두 조에 같은 목표를 같은 속도로 주므로
        닿기 전까지는 대칭으로 움직여 로터가 툴 축에 맞춰지고, 쥔 뒤에는 로터가 조 방향으로 HOLD만큼까지 밀릴 수 있다. 놓는 자리의 정밀도가 필요해지면 mimic 제약을 건다
        """
        self.finger_force(force)
        previous, still = None, 0
        for _ in range(int(2.0 / self.dt)):
            self._slew(STROKE)
            self._send()
            yield
            width = self.measured()[1]
            still = still + 1 if previous is not None and abs(width - previous) < 1e-5 else 0
            previous = width
            if still >= 6 and (self.width - width > 0.0005 or width > STROKE - 0.0005):  # 막혀서 섰거나 끝까지 갔다
                break
        self.holding = previous < STROKE - 0.0008
        if self.holding:
            # 두 조가 따로 움직여서 한쪽만 벌어진 채 설 수 있다(툴을 기울여 넣었을 때 0과 3.5mm). 평균에 맞추면 더 벌어진 조가 되돌아와 놓친다.
            # 얕게 걸린 로터는 들리면서 핀에 맞춰 돌아누워 조가 더 벌어진다. 목표가 그보다 작으면 조가 목표에 닿아 힘이 풀리므로 GRASP보다 작게 두지 않는다
            widest = float(self.art.get_dof_positions().numpy()[0][self.order[6:]].max())
            self.width = min(max(widest, GRASP) + HOLD, STROKE)
        else:  # 빈손이면 힘 한계를 되돌린다
            self.finger_force(OPEN_FORCE)
            self.width = previous
        self._send()
        return previous
