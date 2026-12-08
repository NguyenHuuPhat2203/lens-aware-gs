"""Render every row of test_poses.csv with a model trained by vai_nvs.train."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from vai_nvs.cameras import build_camera
from vai_nvs.test_poses import load_test_poses
from vai_nvs.train import TrainConfig, add_gs_repo_to_path, apply_exposure, load_config, make_lens, nearest_index


def load_gaussians(gs_repo: Path | str, model_path: Path | str, iteration: int = -1):
    """Load only the point cloud (no train images, no Scene). Returns (gaussians, pipe, background, cfg).
    antialiasing comes from train_config.json: it must match training (AA changes opacity compensation)."""
    add_gs_repo_to_path(gs_repo)
    from scene.gaussian_model import GaussianModel
    from utils.system_utils import searchForMaxIteration

    model_path = Path(model_path)
    cfg = load_config(model_path)
    if iteration == -1:
        iteration = searchForMaxIteration(str(model_path / "point_cloud"))
    gaussians = GaussianModel(cfg.sh_degree)
    gaussians.load_ply(str(model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"))

    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=cfg.antialiasing)
    bg = torch.tensor([1.0] * 3 if cfg.white_background else [0.0] * 3, dtype=torch.float32, device="cuda")
    return gaussians, pipe, bg, cfg


def load_train_exposures(model_path: Path | str) -> Tuple[List[str], np.ndarray, Dict[str, torch.Tensor]]:
    """(train image names, their camera centres, learned exposure per name) from cameras.json / exposure.json."""
    model_path = Path(model_path)
    cams = json.loads((model_path / "cameras.json").read_text(encoding="utf-8"))
    exposures = json.loads((model_path / "exposure.json").read_text(encoding="utf-8"))
    names = [c["img_name"] for c in cams]
    centers = np.array([c["position"] for c in cams], dtype=np.float64)
    return names, centers, {n: torch.tensor(exposures[n], dtype=torch.float32, device="cuda") for n in names}


def render_test_poses(
    gs_repo: Path | str,
    model_path: Path | str,
    test_poses_csv: Path | str,
    output_dir: Path | str,
    iteration: int = -1,
    save_extension: Optional[str] = None,
    raw_dir: Optional[Path | str] = None,
) -> List[Path]:
    """Render all poses; file names follow image_name in the CSV unless save_extension
    (e.g. '.png') overrides the extension. iteration=-1 loads the latest checkpoint.
    raw_dir = the scene's ORIGINAL competition train/ folder: renders go through its camera
    (train.make_lens: radial distortion + vignetting, with the run's lens_* ablations) so they align with
    the GT photos (~+2 dB on SIMPLE_RADIAL data). Models trained with train_test_exp get the exposure of the
    nearest train camera."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gaussians, pipe, bg, cfg = load_gaussians(gs_repo, model_path, iteration)
    from gaussian_renderer import render

    exposure_of = None
    if cfg.train_test_exp:
        names, centers, exposures = load_train_exposures(model_path)
        exposure_of = lambda pose: exposures[names[nearest_index(centers, pose.camera_center)]]  # noqa: E731
    lens = make_lens(raw_dir, cfg) if raw_dir else None

    poses = load_test_poses(test_poses_csv)
    saved: List[Path] = []
    with torch.no_grad():
        for pose in tqdm(poses, desc=f"Render {Path(model_path).name}"):
            if lens is None:
                cam = build_camera(pose)
            else:
                assert (pose.width, pose.height) == (lens.width, lens.height) and np.allclose(
                    (pose.fx, pose.fy, pose.cx, pose.cy), (lens.fx, lens.fy, lens.cx, lens.cy), atol=1e-3
                ), f"{pose.image_name}: test pose intrinsics != scene camera {raw_dir}"
                cam = lens.camera(pose.world_to_camera)
            rgb = render(cam, gaussians, pipe, bg)["render"]
            if exposure_of is not None:
                rgb = apply_exposure(rgb, exposure_of(pose))
            if lens is not None:
                rgb = lens.image(rgb)
            rgb_uint8 = (rgb.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

            out_name = pose.image_name
            if save_extension is not None:
                out_name = f"{Path(out_name).stem}{save_extension}"
            out_path = output_dir / out_name
            if out_path.suffix.lower() in (".jpg", ".jpeg"):
                Image.fromarray(rgb_uint8).save(out_path, quality=95)
            else:
                Image.fromarray(rgb_uint8).save(out_path)
            saved.append(out_path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Render test_poses.csv with a trained 3DGS model")
    parser.add_argument("--gs_repo", type=Path, required=True)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--test_poses", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=-1, help="-1 = latest checkpoint")
    parser.add_argument("--save_extension", type=str, default=None, help="e.g. .png; default keeps CSV names")
    parser.add_argument("--raw_dir", type=Path, default=None,
                        help="original competition train/ folder (sparse/0/cameras.bin, images/): renders go through its camera")
    args = parser.parse_args()
    paths = render_test_poses(args.gs_repo, args.model_path, args.test_poses, args.output_dir, args.iteration,
                              args.save_extension, raw_dir=args.raw_dir)
    print(f"Saved {len(paths)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
