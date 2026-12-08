"""Camera model of the competition data for gaussian-splatting rendering.

The trained model lives in the raw COLMAP world frame: 3DGS trains its cameras
with getWorld2View2(R, T) at default translate=0 / scale=1 (scene/cameras.py),
so render cameras must use the raw world-to-camera transform as well.

The competition camera is SIMPLE_RADIAL (pinhole + radial lens distortion) and, on the HNI
scenes, a lens whose image circle does not cover the frame corners. 3DGS can rasterise neither:
`Lens` images it as a pinhole render on a padded canvas, a distortion warp and a vignette.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

from vai_nvs.preprocess_colmap import IMAGE_SUFFIXES, read_first_camera
from vai_nvs.test_poses import TestPose

_DISTORTED_MODELS = {2, 3, 4}  # SIMPLE_RADIAL (f,cx,cy,k), RADIAL (f,cx,cy,k1,k2), OPENCV (fx,fy,cx,cy,k1,k2,p1,p2)


@dataclass
class Camera:
    """Attribute contract of gaussian_splatting.scene.cameras.MiniCam as read by
    gaussian_renderer.render(). Matrices are stored transposed (row-vector
    convention), exactly like 3DGS does."""

    image_width: int
    image_height: int
    FoVx: float
    FoVy: float
    znear: float
    zfar: float
    world_view_transform: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor
    image_name: str = ""  # read by render() only with use_trained_exp (per-image exposure)


def focal2fov(focal: float, pixels: int) -> float:
    return float(2.0 * np.arctan(pixels / (2.0 * focal)))


def projection_matrix(
    znear: float, zfar: float, fx: float, fy: float, cx: float, cy: float, width: int, height: int
) -> np.ndarray:
    """Pinhole intrinsics to the 3DGS clip-space projection (z_sign=+1, w=z,
    y down, NDC in [-1,1] with ndc2Pix(v) = ((v+1)*S-1)/2).

    x_ndc = (2fx/W) x/z + (2cx/W - 1); same for y. Reduces to
    utils.graphics_utils.getProjectionMatrix when cx=W/2, cy=H/2.
    """
    p = np.zeros((4, 4), dtype=np.float32)
    p[0, 0] = 2.0 * fx / width
    p[1, 1] = 2.0 * fy / height
    p[0, 2] = 2.0 * cx / width - 1.0
    p[1, 2] = 2.0 * cy / height - 1.0
    p[2, 2] = zfar / (zfar - znear)
    p[2, 3] = -(zfar * znear) / (zfar - znear)
    p[3, 2] = 1.0
    return p


def camera_from_w2c(
    w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float, width: int, height: int,
    image_name: str = "", znear: float = 0.01, zfar: float = 100.0, device: str = "cuda",
) -> Camera:
    """Pinhole render camera for a 4x4 COLMAP world-to-camera matrix (x_cam = R x_world + t)."""
    w2c = np.asarray(w2c, dtype=np.float32)
    proj = projection_matrix(znear, zfar, fx, fy, cx, cy, width, height)
    return Camera(
        image_width=width,
        image_height=height,
        FoVx=focal2fov(fx, width),
        FoVy=focal2fov(fy, height),
        znear=znear,
        zfar=zfar,
        world_view_transform=torch.from_numpy(w2c).T.contiguous().to(device),
        full_proj_transform=torch.from_numpy((proj @ w2c).T.copy()).to(device),
        camera_center=torch.from_numpy(np.linalg.inv(w2c)[:3, 3].copy()).to(device),
        image_name=image_name,
    )


def build_camera(pose: TestPose, znear: float = 0.01, zfar: float = 100.0, device: str = "cuda") -> Camera:
    return camera_from_w2c(pose.world_to_camera, pose.fx, pose.fy, pose.cx, pose.cy, pose.width, pose.height,
                           pose.image_name, znear, zfar, device)


def photo_paths(image_dir: Path | str) -> list:
    return sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def fit_vignette(photos, cx: float, cy: float, width: int, height: int,
                 dark: float = 32.0) -> Optional[Tuple[float, float, float, float]]:
    """Mechanical vignetting = soft cut-off of the lens' image circle: V(p) = sigmoid((R - |p - o|) / s).

    photos: all photos of the camera (paths or binary file objects). Estimated from their mean at 1/4
    resolution (scene content averages out): ratio of the mean to its smooth interior trend (quadratic
    in log luminance, r < 0.75), fitted on the outer band r > 0.7 (r = distance to the principal point /
    half-diagonal). Returns (ox, oy, R, s) in full-resolution pixels, or None unless at least two frame
    corners are darker than `dark`/255 in EVERY photo, so content brightness gradients cannot fake a
    cut-off (HCM scenes). HNI0131 / HNI0265 (same drone): o - pp = (+4, -14) / (+3, -12) px,
    R = 794 / 796 px, s = 7.7 px; it cross-validates (odd vs even photos) 10x better than V = 1.
    """
    acc = top = None
    for photo in photos:
        with Image.open(photo) as im:
            im.draft("L", (width // 4, height // 4))  # JPEG decodes at 1/4 scale directly
            y = np.asarray(im.convert("L"), dtype=np.float32)
        acc = y.copy() if acc is None else acc + y
        top = y.copy() if top is None else np.maximum(top, y)
    if (top[[0, 0, -1, -1], [0, -1, 0, -1]] < dark).sum() < 2:
        return None
    mean = acc / len(photos)
    sh, sw = mean.shape
    ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xs, ys = (xs + 0.5) * width / sw - 0.5, (ys + 0.5) * height / sh - 0.5  # full-resolution pixel coordinates
    half_diag = math.hypot(cx, cy)
    X, Y = (xs - cx) / half_diag, (ys - cy) / half_diag
    r = np.hypot(X, Y)
    u, v = (xs - cx) / cx, (ys - cy) / cy
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    coef, *_ = np.linalg.lstsq(A[r < 0.75], np.log(np.maximum(mean[r < 0.75], 1.0)), rcond=None)
    band = r > 0.7
    ratio = torch.from_numpy(np.clip(mean / np.exp(A @ coef), 0.0, 1.5)[band])
    Xb, Yb = torch.from_numpy(X[band]), torch.from_numpy(Y[band])
    p = torch.tensor([0.0, 0.0, 1.0, -3.0], requires_grad=True)  # o_x, o_y, R in half-diagonals; log s
    opt = torch.optim.Adam([p], lr=0.01)
    for _ in range(1500):
        loss = ((torch.sigmoid((p[2] - torch.hypot(Xb - p[0], Yb - p[1])) / p[3].exp()) - ratio) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    ox, oy, radius, log_s = p.detach().tolist()
    return cx + ox * half_diag, cy + oy * half_diag, radius * half_diag, math.exp(log_s) * half_diag


@dataclass
class Lens:
    """The competition camera: pinhole (f, cx, cy) + COLMAP radial distortion
    x_d = x_u (1 + k1 r_u^2 + k2 r_u^4) in normalised coordinates + mechanical vignetting.

    Its image (`image`) = pinhole render on a canvas padded by pad_x / pad_y px per side (same
    focal, principal point shifted by the pad), warped by the distortion, times the vignette.
    The pad matters for barrel distortion (k < 0), whose frame sees beyond the pinhole frame
    (HNI0131/HNI0265, k=-0.115: 87 x 65 px; without it 11.9% of pixels would be edge-smeared).
    The vignette (fit_vignette; None = 1) reproduces the always-black frame corners of those scenes,
    so neither the score loses them nor lens training asks the Gaussians to (dark floaters).
    The same operator renders test views, held-out views and, with TrainConfig.lens_distortion,
    the training prediction compared with raw photos. Ablations (TrainConfig.lens_*): no vignette,
    no canvas pad, another grid_sample interpolation, k = 0 (raw photos treated as pinhole).

    Pixel convention (COLMAP, and 3DGS whose optical axis lands at pixel index cx - 0.5): pixel index
    i covers [i, i+1), so its centre has coordinate i + 0.5.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    pad_x: int
    pad_y: int
    grid: torch.Tensor  # (1, height, width, 2): output pixel -> padded canvas, grid_sample units
    vignette: Optional[torch.Tensor] = None  # (1, height, width) in [0, 1]; None = no vignetting
    mode: str = "bicubic"  # grid_sample interpolation

    @classmethod
    def from_scene(cls, raw_dir: Path | str, device: str = "cuda", vignette: bool = True, pad: bool = True,
                   interp: str = "bicubic", ignore_k: bool = False) -> "Lens":
        """Camera of a competition train/ folder: sparse/0/cameras.bin, vignette from images/.
        vignette=False: V = 1; pad=False: no canvas margin (barrel corners clamp to the frame border);
        interp: grid_sample mode; ignore_k: k1 = k2 = 0."""
        raw_dir = Path(raw_dir)
        cameras_bin = raw_dir / "sparse" / "0" / "cameras.bin"
        model_id, width, height, params = read_first_camera(cameras_bin)
        if model_id not in _DISTORTED_MODELS:
            raise ValueError(f"{cameras_bin}: camera model {model_id} is not SIMPLE_RADIAL/RADIAL/OPENCV")
        if model_id == 4:
            fx, fy, cx, cy, k1, k2, p1, p2 = params
        else:
            fx = fy = params[0]
            cx, cy, k1 = params[1:4]
            k2 = params[4] if model_id == 3 else 0.0
            p1 = p2 = 0.0
        if ignore_k:
            k1 = k2 = p1 = p2 = 0.0
        # invert the distortion per output pixel centre by fixed-point iteration: contraction ~|2k r^2|
        ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij")
        xd, yd = (xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy
        xu, yu = xd.clone(), yd.clone()
        for _ in range(20):
            r2 = xu * xu + yu * yu
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            dx = 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
            dy = p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
            xu, yu = (xd - dx) / rad, (yd - dy) / rad
        sx, sy = xu * fx + cx - 0.5, yu * fy + cy - 0.5  # source pixel INDEX in the unpadded pinhole frame
        if pad:  # +2 px keeps the bicubic support on the canvas
            pad_x = int(np.ceil(max(0.0, -sx.min().item(), sx.max().item() - (width - 1)))) + 2
            pad_y = int(np.ceil(max(0.0, -sy.min().item(), sy.max().item() - (height - 1)))) + 2
        else:
            pad_x = pad_y = 0
        gx = 2.0 * (sx + pad_x) / (width + 2 * pad_x - 1) - 1.0
        gy = 2.0 * (sy + pad_y) / (height + 2 * pad_y - 1) - 1.0
        vig = None
        circle = fit_vignette(photo_paths(raw_dir / "images"), cx, cy, width, height) if vignette else None
        if circle is not None:
            ox, oy, radius, soft = circle
            vig = torch.sigmoid((radius - torch.hypot(xs - ox, ys - oy)) / soft)[None].float().to(device)
        return cls(fx, fy, cx, cy, width, height, pad_x, pad_y, torch.stack([gx, gy], dim=-1)[None].float().to(device), vig, interp)

    def camera(self, w2c: np.ndarray, image_name: str = "", device: str = "cuda") -> Camera:
        """Pinhole camera of the padded canvas for a COLMAP world-to-camera matrix."""
        return camera_from_w2c(w2c, self.fx, self.fy, self.cx + self.pad_x, self.cy + self.pad_y,
                               self.width + 2 * self.pad_x, self.height + 2 * self.pad_y, image_name, device=device)

    def image(self, canvas: torch.Tensor) -> torch.Tensor:
        """(3, H+2pad_y, W+2pad_x) canvas render -> (3, H, W) image of this camera. Differentiable.
        Bicubic by default: bilinear blurs enough to cost ~0.03 LPIPS (measured on HCM0181)."""
        out = torch.nn.functional.grid_sample(canvas[None], self.grid, mode=self.mode, padding_mode="border", align_corners=True)[0]
        return out if self.vignette is None else out * self.vignette


def demo() -> None:
    """Self-check: (1) centred principal point reproduces stock 3DGS matrix;
    (2) off-centre cx projects the optical axis to pixel (cx, cy);
    (3) camera_center equals -R^T t;
    (4) Lens: pincushion keeps the principal point, pulls corners in, needs only the bicubic margin;
        barrel gets a pad keeping every sample on the canvas; pixel centres (index + 0.5) make a centred
        principal point map the frame symmetrically; k=0 is the identity; gradients flow;
    (5) vignette: a known image-circle cut-off is recovered from photos, none is invented without one;
    (6) ablations: ignore_k = identity, pad=False = no margin, vignette=False, bilinear identity."""
    import struct
    import tempfile

    znear, zfar, w, h, fx, fy = 0.01, 100.0, 1920, 1080, 1000.0, 1000.0
    ours = projection_matrix(znear, zfar, fx, fy, w / 2, h / 2, w, h)
    tan_x, tan_y = w / (2 * fx), h / (2 * fy)
    stock = np.zeros((4, 4), dtype=np.float32)
    stock[0, 0] = 1 / tan_x
    stock[1, 1] = 1 / tan_y
    stock[3, 2] = 1.0
    stock[2, 2] = zfar / (zfar - znear)
    stock[2, 3] = -(zfar * znear) / (zfar - znear)
    assert np.allclose(ours, stock, atol=1e-6), f"{ours}\nvs\n{stock}"

    cx, cy = 1200.0, 300.0
    p = projection_matrix(znear, zfar, fx, fy, cx, cy, w, h)
    clip = p @ np.array([0.0, 0.0, 5.0, 1.0])  # point on optical axis
    ndc = clip[:2] / clip[3]
    pix = ((ndc + 1) * np.array([w, h]) - 1) / 2  # 3DGS ndc2Pix
    assert np.allclose(pix, [cx - 0.5, cy - 0.5], atol=1e-3), pix

    q = np.array([np.cos(0.3), 0.0, np.sin(0.3), 0.0])
    pose = TestPose("x", *q, 1.0, -2.0, 3.0, fx, fy, w / 2, h / 2, w, h)
    cam = build_camera(pose, device="cpu")
    r = pose.world_to_camera[:3, :3]
    assert np.allclose(cam.camera_center.numpy(), -r.T @ pose.tvec, atol=1e-5)
    assert np.allclose(cam.world_view_transform.numpy().T, pose.world_to_camera, atol=1e-6)

    def scene(k: float, w: int, h: int, f: float, photos) -> Path:  # SIMPLE_RADIAL train/ folder
        root = Path(tempfile.mkdtemp())
        (root / "sparse" / "0").mkdir(parents=True)
        (root / "images").mkdir()
        (root / "sparse" / "0" / "cameras.bin").write_bytes(
            struct.pack("<Qii", 1, 1, 2) + struct.pack("<QQ", w, h) + struct.pack("<4d", f, w / 2, h / 2, k))
        for i, photo in enumerate(photos):
            Image.fromarray(photo).save(root / "images" / f"{i:02d}.png")
        return root

    def lens(k: float, **kw) -> Lens:  # 20x10 camera, f=10, principal point (10, 5), plain grey photos
        return Lens.from_scene(scene(k, 20, 10, 10.0, [np.full((10, 20, 3), 128, np.uint8)] * 2), device="cpu", **kw)

    def source_px(ln: Lens, row: int, col: int):  # output pixel -> source pixel in the unpadded frame
        gx, gy = ln.grid[0, row, col].tolist()
        return (gx + 1) / 2 * (ln.width + 2 * ln.pad_x - 1) - ln.pad_x, (gy + 1) / 2 * (ln.height + 2 * ln.pad_y - 1) - ln.pad_y

    pin = lens(0.05)
    assert pin.grid.shape == (1, 10, 20, 2) and (pin.pad_x, pin.pad_y) == (2, 2)  # sources inside the frame
    assert pin.vignette is None  # bright corners: no cut-off
    sx, sy = source_px(pin, 5, 10)
    assert abs(sx - 10) < 1e-3 and abs(sy - 5) < 1e-3, (sx, sy)  # pixel (10, 5) centre is 0.5 px off the principal point
    assert 0 < source_px(pin, 0, 0)[0] < 10  # corner pulled towards the centre
    canvas_cam = pin.camera(pose.world_to_camera, device="cpu")
    assert (canvas_cam.image_width, canvas_cam.image_height) == (24, 14)
    assert np.allclose(canvas_cam.world_view_transform.numpy().T, pose.world_to_camera, atol=1e-6)

    barrel = lens(-0.1)
    assert source_px(barrel, 0, 0)[0] < 0 and barrel.pad_x > 2  # corner sees beyond the pinhole frame
    assert barrel.grid.abs().max() <= 1.0  # ... but every sample lands on the padded canvas
    (lx, ty), (rx, by) = source_px(barrel, 0, 0), source_px(barrel, 9, 19)
    assert abs(lx + rx - 19) < 1e-4 and abs(ty + by - 9) < 1e-4, (lx, rx, ty, by)  # symmetric about index 9.5 / 4.5

    ident = lens(0.0)
    img = torch.rand(3, 10, 20)
    canvas = torch.nn.functional.pad(img[None], (ident.pad_x,) * 2 + (ident.pad_y,) * 2, mode="replicate")[0].requires_grad_(True)
    out = ident.image(canvas)
    assert torch.allclose(out, img, atol=1e-5)
    out.sum().backward()  # lens_distortion trains through the warp: each output pixel routes gradient 1 back
    assert abs(canvas.grad.sum().item() - out.numel()) < 1e-3
    assert torch.allclose(lens(0.0, interp="bilinear").image(canvas.detach()), img, atol=1e-5)

    no_k = lens(-0.1, ignore_k=True)
    assert np.allclose(source_px(no_k, 0, 0), (0.0, 0.0), atol=1e-4) and no_k.pad_x == 2
    no_pad = lens(-0.1, pad=False)
    assert (no_pad.pad_x, no_pad.pad_y) == (0, 0) and no_pad.grid.abs().max() > 1.0  # corners clamp to the border

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:240, 0:320]
    true_v = 1.0 / (1.0 + np.exp(-(180.0 - np.hypot(xx - 166.0, yy - 112.0)) / 4.0))  # o = pp + (6, -8), R=180, s=4
    photos = [(rng.uniform(60, 200, (240, 320, 1)) * true_v[..., None]).repeat(3, 2).astype(np.uint8) for _ in range(8)]
    ox, oy, radius, soft = fit_vignette(photo_paths(scene(0.0, 320, 240, 300.0, photos) / "images"), 160.0, 120.0, 320, 240)
    assert abs(ox - 166) < 2 and abs(oy - 112) < 2 and abs(radius - 180) < 2 and soft < 6, (ox, oy, radius, soft)
    vig = Lens.from_scene(scene(0.0, 320, 240, 300.0, photos), device="cpu")
    assert vig.vignette[0, 120, 160] > 0.99 and vig.vignette[0, 0, 0] < 0.05
    assert Lens.from_scene(scene(0.0, 320, 240, 300.0, photos), device="cpu", vignette=False).vignette is None
    flat = vig.image(torch.ones(3, 240 + 2 * vig.pad_y, 320 + 2 * vig.pad_x))
    assert flat[:, 0, 0].max() < 0.05 and flat[:, 120, 160].min() > 0.99  # the camera images the black corners
    no_cut = [np.full((240, 320, 3), 128, np.uint8), rng.uniform(60, 200, (240, 320, 3)).astype(np.uint8)]
    assert fit_vignette(photo_paths(scene(0.0, 320, 240, 300.0, no_cut) / "images"), 160.0, 120.0, 320, 240) is None

    # OPENCV (model_id=4): forward(inverse(corner)) recovers the corner pixel centre
    ocv = Path(tempfile.mkdtemp())
    (ocv / "sparse" / "0").mkdir(parents=True)
    (ocv / "images").mkdir()
    fx_, fy_, cx_, cy_, k1_, k2_, p1_, p2_ = 12.0, 11.5, 10.0, 5.0, -0.065, 0.032, 0.001, -0.0005
    (ocv / "sparse" / "0" / "cameras.bin").write_bytes(
        struct.pack("<QiiQQ8d", 1, 1, 4, 20, 10, fx_, fy_, cx_, cy_, k1_, k2_, p1_, p2_))
    Image.fromarray(np.full((10, 20, 3), 128, np.uint8)).save(ocv / "images" / "00.png")
    ocv_lens = Lens.from_scene(ocv, device="cpu")
    ux, uy = source_px(ocv_lens, 0, 0)
    xu, yu = (ux + 0.5 - cx_) / fx_, (uy + 0.5 - cy_) / fy_
    r2 = xu * xu + yu * yu
    rad = 1.0 + k1_ * r2 + k2_ * r2 * r2
    xd = xu * rad + 2 * p1_ * xu * yu + p2_ * (r2 + 2 * xu * xu)
    yd = yu * rad + p1_ * (r2 + 2 * yu * yu) + 2 * p2_ * xu * yu
    assert abs(xd * fx_ + cx_ - 0.5) < 1e-4 and abs(yd * fy_ + cy_ - 0.5) < 1e-4
    print("cameras.demo: OK")
