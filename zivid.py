"""손목의 Zivid 2+ M60을 흉내 낸 카메라: 프로젝터 조명으로 찍은 컬러, 깊이, 물체 번호. 그리고 구조광 카메라다운 잡음과 결손, 데이터셋 저장.

    eye = Zivid(stage)                 # Play 전에
    eye.look(pose)                     # 카메라 광학 좌표(x 오른쪽, y 아래, z 앞)의 월드 자세
    shot = yield from eye.shoot()      # {"rgb": HxWx3, "depth": HxW (m), "ids": HxW, "paths": {번호: 프림 경로}}
    depth = degrade(shot["depth"], shot["rgb"], rng)     # 실물처럼 망가뜨린 깊이. 못 잰 화소는 0

잡음과 조명의 숫자는 사양서와 구조광의 원리에서 온 가정이다. 실물 Zivid 촬영본(.zdf)을 받으면 그것에 맞춰 고친다.
자체 검사: python zivid.py   (잡음 모델만. Isaac Sim 없이 돈다)
"""

import json
import re
import shutil

import cv2
import numpy as np
from scipy import ndimage

from layout import EYE_BASELINE, EYE_F, EYE_K, EYE_SIZE, ROTOR_STL

SIGMA = 0.00008  # 가정: 0.6m에서 깊이 잡음의 표준편차(사양서의 point precision 수준)
LOST = 0.01  # 가정: 이유 없이 빠지는 화소의 비율
STALE = 10  # 렌더를 켠 뒤 버리는 프레임 수. 카메라를 옮긴 직후의 프레임은 앞 장면이 섞여 있다
FLIP = np.diag((1.0, -1.0, -1.0, 1.0))  # 광학 좌표(y 아래, z 앞) <-> USD 카메라 좌표(y 위, -z를 본다)


def degrade(depth, rgb, rng, sigma=SIGMA, lost=LOST):
    """깨끗한 깊이(m)를 구조광 카메라가 준 것처럼 바꾼다. 못 잰 화소는 0이다.

    1. 프로젝터 그림자: 프로젝터는 카메라에서 화면 가로로 EYE_BASELINE만큼 떨어져 있다. 카메라에는 보여도 프로젝터의 빛이 닿지 않는 곳
       (구멍 안쪽, 벽 옆)은 무늬가 없어 잴 수 없다. 같은 행에서 프로젝터가 볼 때 더 가까운 점에 가린 화소를 지운다.
    2. 깊이 경계: 한 화소에 앞뒤 면이 섞이는 곳은 카메라의 필터가 지운다.
    3. 번쩍임: 프로젝터 빛이 정반사되어 하얗게 날아간 화소는 무늬를 읽지 못한다.
    4. 이유 없는 결손(lost 비율), 그리고 거리의 제곱에 비례하는 잡음(sigma는 0.6m에서의 표준편차).
    """
    height, width = depth.shape
    seen = depth > 0
    rows = np.broadcast_to(np.arange(height)[:, None], depth.shape)
    column = np.round(np.arange(width)[None] - EYE_F * EYE_BASELINE / np.where(seen, depth, 1.0)).astype(int)  # 프로젝터 화면에서의 가로 자리
    column -= column[seen].min()
    nearest = np.full((height, column[seen].max() + 1), np.inf)
    order = np.argsort(-depth[seen])  # 먼 점부터 써서 자리마다 가장 가까운 점이 남는다
    nearest[rows[seen][order], column[seen][order]] = depth[seen][order]
    shadow = np.zeros_like(seen)
    shadow[seen] = depth[seen] > nearest[rows[seen], column[seen]] + 0.002
    edge = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(np.where(seen, depth, np.inf), 3) > 0.004
    glare = rgb[..., :3].min(axis=-1) >= 250
    out = depth + rng.normal(0, sigma, depth.shape) * (depth / 0.6) ** 2
    out[~seen | shadow | edge | glare | (rng.random(depth.shape) < lost)] = 0
    return out.astype(np.float32)


class Zivid:
    def __init__(self, stage, path="/World/Zivid"):
        import omni.replicator.core as rep  # Kit이 뜬 뒤에만 임포트할 수 있다
        from pxr import Gf, UsdGeom, UsdLux

        self.matrix = Gf.Matrix4d
        self.at = UsdGeom.Xform.Define(stage, path).AddTransformOp()
        camera = UsdGeom.Camera.Define(stage, path + "/camera")
        aperture = 20.955
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(aperture * EYE_SIZE[1] / EYE_SIZE[0])
        camera.CreateFocalLengthAttr(aperture * EYE_F / EYE_SIZE[0])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 5.0))
        # 프로젝터: Zivid의 컬러 영상은 프로젝터를 플래시처럼 켜고 찍는다. 그래서 금속 면에 정반사 얼룩이 생기고 구멍 안쪽은 어둡다
        lamp = UsdLux.RectLight.Define(stage, path + "/projector")
        lamp.AddTranslateOp().Set(Gf.Vec3d(EYE_BASELINE, 0, 0))
        lamp.CreateWidthAttr(0.02)
        lamp.CreateHeightAttr(0.02)
        self.lamp = lamp.CreateIntensityAttr(1.5e5)
        self.product = rep.create.render_product(path + "/camera", EYE_SIZE)
        self.outputs = {name: rep.AnnotatorRegistry.get_annotator(name) for name in ("rgb", "distance_to_image_plane", "instance_id_segmentation")}
        for output in self.outputs.values():
            output.attach([getattr(self.product, "path", self.product)])
        self._render(False)

    def _render(self, on):
        texture = getattr(self.product, "hydra_texture", None)
        if texture is not None:  # 찍을 때만 렌더한다. 늘 켜 두면 프레임마다 한 장씩 더 그린다
            texture.set_updates_enabled(on)

    def look(self, eye):
        self.at.Set(self.matrix(*(eye @ FLIP).T.ravel().tolist()))  # USD는 행벡터 규약이다

    def shoot(self):
        """한 장 찍는다. 제너레이터: 새 프레임이 들어올 때까지 기다린다(렌더를 켠 직후의 프레임은 앞 장면이므로 버린다)."""
        self._render(True)
        depth = np.zeros(0)
        for frame in range(120):
            yield
            depth = np.array(self.outputs["distance_to_image_plane"].get_data(), np.float32)
            if frame >= STALE and depth.shape == EYE_SIZE[::-1] and np.isfinite(depth).any():
                break
        assert depth.shape == EYE_SIZE[::-1], f"카메라가 영상을 주지 않았다(받은 모양 {depth.shape})"
        rgb, ids = np.array(self.outputs["rgb"].get_data())[..., :3], self.outputs["instance_id_segmentation"].get_data()
        self._render(False)
        return {"rgb": rgb, "depth": np.where(np.isfinite(depth), depth, 0), "ids": np.array(ids["data"]), "paths": ids["info"]["idToLabels"]}


class Dataset:
    """BOP와 비슷한 꼴로 한 장씩 쌓는다: rgb/, depth/(잡음과 결손을 넣은 것), depth_clean/, mask/, scene_gt.json, scene_camera.json.

    깊이 PNG는 16비트이고 0.1mm 단위다(depth_scale 0.1을 곱하면 mm). mask의 화소 값 k는 scene_gt의 그 장 목록에서 k번째(1부터) 로터다.
    BOP의 인스턴스별 마스크 파일(mask_visib/000000_000003.png)과 달리 한 장에 번호로 담았다. 필요하면 번호별로 쪼개면 된다.
    모델 좌표는 models/obj_000001.stl(mm, 원점은 밑면 가운데)이다.
    """

    def __init__(self, folder):
        self.folder, self.gt, self.camera = folder, {}, {}
        for name in ("rgb", "depth", "depth_clean", "mask", "models"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        shutil.copy(ROTOR_STL, folder / "models/obj_000001.stl")

    def add(self, shot, noisy, eye, rotors):
        """shot: Zivid.shoot()의 결과. noisy: degrade()한 깊이. eye: 카메라 자세(월드). rotors: 로터 자세들(월드, N x 4 x 4. 순서는 프림 이름 r_0000, r_0001, ...)."""
        name = f"{len(self.gt):06d}"
        number = np.full(max([int(shot["ids"].max()), *map(int, shot["paths"])]) + 1, -1)  # 렌더러의 물체 번호 -> 로터 번호
        for key, path in shot["paths"].items():
            if match := re.search(r"/r_(\d+)", path):
                number[int(key)] = int(match.group(1))
        rotor = number[shot["ids"]]
        visible, pixels = np.unique(rotor[rotor >= 0], return_counts=True)
        mask, to_eye = np.zeros(rotor.shape, np.uint16), np.linalg.inv(eye)
        self.gt[name] = []
        for k, (n, count) in enumerate(zip(visible, pixels), start=1):
            mask[rotor == n] = k
            pose = to_eye @ rotors[n]
            self.gt[name].append({"obj_id": 1, "cam_R_m2c": pose[:3, :3].ravel().tolist(), "cam_t_m2c": (pose[:3, 3] * 1000).tolist(), "px_count_visib": int(count)})
        self.camera[name] = {"cam_K": EYE_K.ravel().tolist(), "depth_scale": 0.1, "cam_R_w2c": to_eye[:3, :3].ravel().tolist(), "cam_t_w2c": (to_eye[:3, 3] * 1000).tolist()}
        cv2.imwrite(str(self.folder / "rgb" / f"{name}.png"), shot["rgb"][..., ::-1])
        cv2.imwrite(str(self.folder / "depth" / f"{name}.png"), np.round(noisy * 10000).astype(np.uint16))
        cv2.imwrite(str(self.folder / "depth_clean" / f"{name}.png"), np.round(shot["depth"] * 10000).astype(np.uint16))
        cv2.imwrite(str(self.folder / "mask" / f"{name}.png"), mask)
        for file, content in (("scene_gt.json", self.gt), ("scene_camera.json", self.camera)):  # 장마다 다시 쓴다. 도중에 멈춰도 그때까지가 남는다
            (self.folder / file).write_text(json.dumps(content))
        return len(visible)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    depth = np.full(EYE_SIZE[::-1], 0.60, np.float32)
    depth[400:600, 500:700] = 0.586  # 바닥보다 14mm 높은 판(로터 한 장 두께)
    rgb = np.full((*depth.shape, 3), 120, np.uint8)
    rgb[100:110, 100:110] = 255  # 번쩍임
    out = degrade(depth, rgb, rng, lost=0.0)
    gone = out == 0
    # 프로젝터는 카메라의 오른쪽(+x)에 있다. 판의 왼쪽 바닥에는 빛이 닿지 않고 오른쪽 바닥에는 닿는다
    width = EYE_F * EYE_BASELINE * (1 / 0.586 - 1 / 0.60)  # 그림자 폭(화소)
    assert gone[450:550, 500 - int(width) + 2 : 498].all(), "판 왼쪽에 그림자가 없다"
    assert not gone[450:550, 703 : 703 + int(width)].any(), "판 오른쪽 바닥이 지워졌다"
    assert gone[100:110, 100:110].all() and gone[400, 520:680].all(), "번쩍임이나 깊이 경계가 남았다"
    flat = out[650:1000, 100:1100]
    assert not (flat == 0).any() and abs(flat.std() - SIGMA) < 0.1 * SIGMA, f"잡음 {flat.std()}"
    assert abs((degrade(depth, rgb, rng) == 0)[650:1000, 100:1100].mean() - LOST) < 0.002
    print(f"zivid 통과: 14mm 단차의 그림자 폭 {width:.1f}화소({width * 0.6 / EYE_F * 1000:.1f} mm), 잡음 {flat.std() * 1e6:.0f} µm")
