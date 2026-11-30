"""Monocular depth prior for the upstream depth-L1 term (TrainConfig.depths).

Writes, inside an undistorted source folder (output of preprocess_colmap.prepare_train_dir):
  depths/<stem>.png            16-bit inverse depth (Depth Anything V2, min-max normalised per image)
  sparse/0/depth_params.json   per-image scale/offset aligning mono inverse depth to COLMAP inverse
                               depth at the SfM track points (median / mean-abs-dev, same estimator as
                               upstream utils/make_depth_scale.py)
Upstream Scene loading then applies scale/offset and marks images whose scale is far from the
median as unreliable (cameras.py), so a bad mono prediction only disables the term for that view.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def align_scale_offset(inv_colmap: np.ndarray, inv_mono: np.ndarray) -> Dict[str, float]:
    """Robust affine fit inv_colmap ~= scale * inv_mono + offset (median / mean absolute deviation)."""
    if len(inv_colmap) <= 10 or (inv_colmap.max() - inv_colmap.min()) <= 1e-3:
        return {"scale": 0.0, "offset": 0.0}
    t_c, t_m = float(np.median(inv_colmap)), float(np.median(inv_mono))
    s_c, s_m = float(np.mean(np.abs(inv_colmap - t_c))), float(np.mean(np.abs(inv_mono - t_m)))
    if s_m <= 0:
        return {"scale": 0.0, "offset": 0.0}
    scale = s_c / s_m
    return {"scale": scale, "offset": t_c - t_m * scale}


def sample_at(invmap: np.ndarray, xys: np.ndarray, cam_w: int, cam_h: int) -> np.ndarray:
    """Nearest-pixel lookup of image-plane points (x, y in camera pixels) in a map that may have
    a different resolution than the camera."""
    s = invmap.shape[0] / cam_h
    x = np.clip(np.round(xys[:, 0] * s).astype(int), 0, invmap.shape[1] - 1)
    y = np.clip(np.round(xys[:, 1] * s).astype(int), 0, invmap.shape[0] - 1)
    return invmap[y, x]


def depth_params_for_image(image_meta, cam, points3d_xyz: Dict[int, np.ndarray], invmono: np.ndarray, qvec2rotmat) -> Dict[str, float]:
    # prepare_train_dir drops points3D that lose their tracks but images.txt keeps the stale ids
    ids = image_meta.point3D_ids
    keep = np.array([i >= 0 and i in points3d_xyz for i in ids], dtype=bool)
    pts = np.array([points3d_xyz[i] for i in ids[keep]]) if keep.any() else np.zeros((0, 3))
    if len(pts) == 0:
        return {"scale": 0.0, "offset": 0.0}
    xys = image_meta.xys[keep]
    cam_pts = pts @ qvec2rotmat(image_meta.qvec).T + image_meta.tvec
    inside = (xys[:, 0] >= 0) & (xys[:, 1] >= 0) & (xys[:, 0] < cam.width) & (xys[:, 1] < cam.height) & (cam_pts[:, 2] > 0)
    inv_colmap = 1.0 / cam_pts[inside, 2]
    inv_mono = sample_at(invmono, xys[inside], cam.width, cam.height)
    return align_scale_offset(inv_colmap, inv_mono)


def predict_inverse_depths(image_dir: Path, depth_dir: Path, model_id: str = DEFAULT_MODEL, device: int = 0) -> int:
    """Run the HF depth-estimation pipeline on every image lacking a depth png. Returns count written."""
    import torch
    import torch.nn.functional as F
    from transformers import pipeline as hf_pipeline

    todo = [p for p in sorted(image_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES and not (depth_dir / f"{p.stem}.png").is_file()]
    if not todo:
        return 0
    depth_dir.mkdir(parents=True, exist_ok=True)
    estimator = hf_pipeline("depth-estimation", model=model_id, device=device)
    for p in todo:
        img = Image.open(p).convert("RGB")
        pred = estimator(img)["predicted_depth"]  # relative inverse depth, larger = closer
        pred = F.interpolate(pred.reshape(1, 1, *pred.shape[-2:]).float(), size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0]
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        Image.fromarray((pred.cpu().numpy() * 65535.0).round().astype(np.uint16)).save(depth_dir / f"{p.stem}.png")
    del estimator
    torch.cuda.empty_cache()
    return len(todo)


def write_depth_params(gs_repo: Path | str, source_dir: Path, depth_dir: Path) -> Path:
    gs_repo = str(Path(gs_repo).resolve())
    if gs_repo not in sys.path:
        sys.path.insert(0, gs_repo)
    from utils.read_write_model import qvec2rotmat, read_model

    cameras, images, points3d = read_model(str(source_dir / "sparse" / "0"), ext=".bin")
    xyz = {pid: p.xyz for pid, p in points3d.items()}
    params = {}
    for meta in images.values():
        stem = Path(meta.name).stem
        invmono = np.asarray(Image.open(depth_dir / f"{stem}.png")).astype(np.float32) / 65536.0
        params[stem] = depth_params_for_image(meta, cameras[meta.camera_id], xyz, invmono, qvec2rotmat)
    out = source_dir / "sparse" / "0" / "depth_params.json"
    out.write_text(json.dumps(params, indent=2), encoding="utf-8")
    usable = sum(p["scale"] > 0 for p in params.values())
    print(f"  depth prior: {usable}/{len(params)} images aligned -> {out}")
    return out


def make_depth_prior(gs_repo: Path | str, source_dir: Path | str, model_id: str = DEFAULT_MODEL, device: Optional[int] = 0) -> Path:
    """Idempotent: writes depths/ and sparse/0/depth_params.json for an undistorted source folder."""
    source_dir = Path(source_dir)
    depth_dir = source_dir / "depths"
    params = source_dir / "sparse" / "0" / "depth_params.json"
    n_new = predict_inverse_depths(source_dir / "images", depth_dir, model_id, device)
    if n_new or not params.is_file():
        write_depth_params(gs_repo, source_dir, depth_dir)
    return depth_dir


def demo() -> None:
    """Self-check: affine alignment recovers a known scale/offset; sampling handles resolution mismatch."""
    rng = np.random.default_rng(0)
    inv_mono = rng.uniform(0.1, 1.0, 200)
    inv_colmap = 3.0 * inv_mono + 0.5
    fit = align_scale_offset(inv_colmap, inv_mono)
    assert abs(fit["scale"] - 3.0) < 1e-6 and abs(fit["offset"] - 0.5) < 1e-6, fit
    assert align_scale_offset(inv_colmap[:5], inv_mono[:5]) == {"scale": 0.0, "offset": 0.0}

    invmap = np.arange(20 * 40, dtype=np.float32).reshape(20, 40)  # half-res map of a 80x40 camera
    vals = sample_at(invmap, np.array([[0.0, 0.0], [78.0, 38.0]]), cam_w=80, cam_h=40)
    assert vals[0] == invmap[0, 0] and vals[1] == invmap[19, 39], vals

    from types import SimpleNamespace as NS
    img = NS(point3D_ids=np.array([5, -1, 999]), xys=np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
             qvec=np.array([1.0, 0, 0, 0]), tvec=np.zeros(3))
    fit = depth_params_for_image(img, NS(width=80, height=40), {5: np.array([0.0, 0.0, 2.0])}, invmap,
                                 lambda q: np.eye(3))  # id 999 was dropped by the track filter -> ignored
    assert fit == {"scale": 0.0, "offset": 0.0}, fit  # one point: too few to fit, but no KeyError
    print("depth_prior.demo: OK")


if __name__ == "__main__":
    demo()
