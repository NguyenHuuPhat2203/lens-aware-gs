"""Training loop on top of the upstream gaussian-splatting modules (Scene, GaussianModel, render).

Upstream train.py minus viewer/tensorboard, plus one knob per ablation
(every default reproduces upstream behaviour):

  lambda_lpips, lpips_from_iter, lpips_crop   perceptual term (Score weights LPIPS 0.4; upstream has none)
  lambda_scale                                anisotropy penalty  mean(log s_max - log s_min)
  densify_grad_threshold, densify_until_iter  upstream knobs, exposed
  max_gaussians                               budget: after each upstream densify step the dimmest
                                              Gaussians are pruned back to it (T4 VRAM); 0 = unlimited
  depths                                      upstream monocular depth L1; files from vai_nvs.depth_prior
  train_test_exp                              upstream per-image exposure affine (eval=False here, so no
                                              half-image masking); test views use the nearest train view's
  lens_distortion                             loss on the RAW photos through the competition camera (cameras.Lens:
                                              padded pinhole render + distortion warp + vignette = the test-time
                                              operator) instead of COLMAP's bilinear-undistorted copies, whose
                                              resampling alone costs LPIPS 0.049 / 33% of the high frequencies (HCM0181)
  lens_vignette, lens_pad, lens_interp,       ablations of that operator (need lens_distortion): V = 1, no canvas
  lens_ignore_k                               margin, grid_sample mode, k = 0 (raw photos treated as pinhole)
  undistort_interp                            pinhole baseline images: colmap image_undistorter (bilinear) or the
                                              same model re-resampled with OpenCV bilinear / lanczos
  holdout_blocks, holdout_block_len           contiguous blocks of train views kept out of training and
                                              scored like the test set (raw photo vs lens render) at the end
                                              -> model/train_summary.json + holdout_per_image.csv (no test GT needed)

Outputs in model_path: train_config.json, cameras.json, input.ply (Scene), point_cloud/iteration_N/,
exposure.json (Scene.save), holdout.txt, holdout_per_image.csv, train_summary.json (written last: it exists
iff the run finished; holds the software/hardware environment under "env").
With --checkpoint_every N also checkpoint.pth every N iterations (params, Adam state, densification stats,
exposure); a run started on a model_path holding one continues from it and deletes it when done.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from vai_nvs.cameras import Lens
from vai_nvs.metrics import write_csv

_LOG_EVERY = 500
CHECKPOINT_NAME = "checkpoint.pth"
CHECKPOINT_SAVED = "checkpoint saved: "  # log line prefix; vai_nvs.pipeline hands the path to its upload hook


@dataclass
class TrainConfig:
    iterations: int = 30_000
    sh_degree: int = 3
    white_background: bool = False
    antialiasing: bool = True
    optimizer_type: str = "default"  # "sparse_adam" needs the accelerated rasterizer
    resolution: int = -1  # upstream -r: -1 = auto (cap 1600px wide), 1/2/4/8 = downscale
    lambda_dssim: float = 0.2
    lambda_lpips: float = 0.0
    lpips_from_iter: int = 15_000
    lpips_crop: int = 512  # 0 = full image (VRAM!)
    lambda_scale: float = 0.0
    densify_grad_threshold: float = 2e-4
    densify_until_iter: int = 15_000
    max_gaussians: int = 0  # 0 = unlimited
    depths: bool = False
    depth_l1_weight_init: float = 1.0
    depth_l1_weight_final: float = 0.01
    train_test_exp: bool = False
    lens_distortion: bool = False
    lens_vignette: bool = True
    lens_pad: bool = True
    lens_interp: str = "bicubic"
    lens_ignore_k: bool = False
    undistort_interp: str = "colmap"  # preprocess_colmap.UNDISTORT_INTERPS
    holdout_blocks: int = 0
    holdout_block_len: int = 6
    data_device: str = "cpu"  # "cuda" keeps 960x540 train images in VRAM (~0.5-1.7 GB) to avoid per-iter PCIe copies
    seed: int = 0


_DEFAULTS = TrainConfig()


def add_config_args(parser: ArgumentParser) -> None:
    for f in fields(TrainConfig):
        default = getattr(_DEFAULTS, f.name)
        if isinstance(default, bool):
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=type(default), default=default)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})


def config_to_argv(cfg: TrainConfig) -> List[str]:
    argv: List[str] = []
    for f in fields(TrainConfig):
        v = getattr(cfg, f.name)
        if isinstance(v, bool):
            argv.append(f"--{f.name}" if v else f"--no-{f.name}")
        else:
            argv += [f"--{f.name}", str(v)]
    return argv


def load_config(model_path: Path | str) -> TrainConfig:
    return TrainConfig(**json.loads((Path(model_path) / "train_config.json").read_text(encoding="utf-8")))


def add_gs_repo_to_path(gs_repo: Path | str) -> None:
    gs_repo = str(Path(gs_repo).resolve())
    if gs_repo not in sys.path:
        sys.path.insert(0, gs_repo)


def environment(gs_repo: Path | str) -> Dict[str, str]:
    """Software / hardware of this run (train_summary.json "env")."""
    import platform
    import subprocess

    try:
        commit = subprocess.run(["git", "-C", str(gs_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "python": platform.python_version(),
        "gaussian_splatting_commit": commit,
    }


def make_lens(raw_dir: Path | str, cfg: TrainConfig, device: str = "cuda") -> Lens:
    """The camera operator a run trains, validates and renders with."""
    return Lens.from_scene(raw_dir, device, vignette=cfg.lens_vignette, pad=cfg.lens_pad, interp=cfg.lens_interp,
                           ignore_k=cfg.lens_ignore_k)


def check_config(cfg: TrainConfig) -> None:
    """Refuse combinations that would silently mean something else than their name."""
    lens_ablation = (cfg.lens_vignette, cfg.lens_pad, cfg.lens_interp, cfg.lens_ignore_k) != (True, True, "bicubic", False)
    if lens_ablation and not cfg.lens_distortion:
        raise SystemExit("lens_* ablations need lens_distortion (a pinhole baseline is always scored through the full camera)")
    if cfg.lens_distortion and cfg.undistort_interp != "colmap":
        raise SystemExit("undistort_interp only changes the undistorted images, which lens_distortion does not train on")
    if cfg.lens_distortion and cfg.depths:
        raise SystemExit("lens_distortion + depths: the depth maps live in the undistorted frame")


def split_holdout(names: Sequence[str], blocks: int, block_len: int) -> Tuple[List[str], List[str]]:
    """Hold out `blocks` evenly spaced runs of `block_len` consecutive names (sorted order), which
    mimics how the competition cuts test frames out of the flight sequence."""
    names = sorted(names)
    held: List[str] = []
    if blocks > 0 and block_len > 0:
        n = len(names)
        for b in range(blocks):
            start = int((b + 0.5) * n / blocks) - block_len // 2
            start = max(0, min(start, n - block_len))
            held += names[start : start + block_len]
    held_set = set(held)
    return [n for n in names if n not in held_set], held


def nearest_index(centers: np.ndarray, query: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(centers - query[None], axis=1)))


def apply_exposure(image: torch.Tensor, exposure: torch.Tensor) -> torch.Tensor:
    """Upstream affine exposure: (H,W,3) @ A[:3,:3] + b, on a (3,H,W) image."""
    return (torch.matmul(image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3, None, None]).clamp(0, 1)


def lpips_crop_loss(fn, image: torch.Tensor, gt: torch.Tensor, crop: int) -> torch.Tensor:
    _, h, w = image.shape
    if crop and crop < min(h, w):
        y, x = random.randint(0, h - crop), random.randint(0, w - crop)
        image, gt = image[:, y : y + crop, x : x + crop], gt[:, y : y + crop, x : x + crop]
    return fn(image[None], gt[None], normalize=True).mean()


def _upstream_params(cfg: TrainConfig, source_dir: Path, model_path: Path):
    """Build upstream ModelParams / OptimizationParams / PipelineParams from TrainConfig so every
    upstream default we do not override (learning rates, intervals) stays exactly upstream."""
    from arguments import ModelParams, OptimizationParams, PipelineParams

    parser = ArgumentParser()
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    argv = [
        "-s", str(source_dir), "-m", str(model_path), "-r", str(cfg.resolution),
        "--iterations", str(cfg.iterations), "--sh_degree", str(cfg.sh_degree),
        "--optimizer_type", cfg.optimizer_type, "--lambda_dssim", str(cfg.lambda_dssim),
        "--densify_grad_threshold", str(cfg.densify_grad_threshold),
        "--densify_until_iter", str(cfg.densify_until_iter),
        "--depth_l1_weight_init", str(cfg.depth_l1_weight_init),
        "--depth_l1_weight_final", str(cfg.depth_l1_weight_final),
        # lens_distortion trains from raw_views, not upstream cam.original_image, so only put upstream images
        # on cuda for pinhole runs (saves ~1.7 GB VRAM on T4). Numerically identical either way.
        "--data_device", "cpu" if cfg.lens_distortion else cfg.data_device,
    ]
    argv += ["--white_background"] if cfg.white_background else []
    argv += ["--antialiasing"] if cfg.antialiasing else []
    argv += ["--train_test_exp"] if cfg.train_test_exp else []
    argv += ["--depths", "depths"] if cfg.depths else []
    args = parser.parse_args(argv)
    return lp.extract(args), op.extract(args), pp.extract(args)


def _enforce_budget(gaussians, max_gaussians: int) -> None:
    """Prune the lowest-opacity Gaussians so N <= max_gaussians. Runs AFTER upstream densify_and_prune,
    so clone/split keep working under the budget: skipping densification once the cap is hit leaves big
    high-gradient floaters unsplit forever (held-out PSNR 10-15 instead of 24 on HCM0181).
    ponytail: plain opacity ranking; switch to opacity x screen-area importance (Taming-3DGS) if the
    budget is hit early and quality suffers."""
    n = gaussians.get_xyz.shape[0]
    if n <= max_gaussians:
        return
    idx = torch.topk(gaussians.get_opacity.squeeze(1), n - max_gaussians, largest=False).indices
    mask = torch.zeros(n, dtype=torch.bool, device=gaussians.get_xyz.device)
    mask[idx] = True
    gaussians.tmp_radii = torch.zeros(n, device=gaussians.get_xyz.device)  # prune_points slices it
    gaussians.prune_points(mask)
    gaussians.tmp_radii = None


def load_raw_views(lens: Lens, raw_dir: Path, cams, device: str = "cpu") -> Dict[str, Tuple[object, torch.Tensor]]:
    """{image_name: (lens canvas camera at the upstream camera's pose, raw photo as uint8 (3,H,W) on `device`)}.
    Upstream cams hold COLMAP's undistorted (bilinear-resampled) copies; these are the originals."""
    views = {}
    for cam in cams:
        raw = torch.from_numpy(np.asarray(Image.open(raw_dir / "images" / cam.image_name).convert("RGB"))).permute(2, 0, 1).contiguous()
        assert raw.shape[1:] == (lens.height, lens.width), f"{cam.image_name}: {tuple(raw.shape[1:])} != camera {lens.height}x{lens.width}"
        views[cam.image_name] = (lens.camera(cam.world_view_transform.T.cpu().numpy(), cam.image_name), raw.to(device))
    return views


def evaluate_views(render_fn, gaussians, pipe, background, lens: Lens, views, exposure_of: Optional[Dict[str, torch.Tensor]]) -> Tuple[Dict, List[Dict]]:
    """(mean metrics, per-image rows) over views = load_raw_views(...), scored exactly like the test set:
    lens render against the raw photo. exposure_of maps an image_name to the exposure to apply
    (nearest train view), None = no exposure."""
    from vai_nvs.metrics import image_row, mean_row

    rows = []
    with torch.no_grad():
        for name, (cam, raw) in views.items():
            image = render_fn(cam, gaussians, pipe, background)["render"]
            if exposure_of is not None:
                image = apply_exposure(image, exposure_of[name])
            rows.append(image_row(name, lens.image(image).clamp(0, 1), raw.cuda().float() / 255.0))
    mean = mean_row(rows)
    out: Dict = {k: mean[k] for k in ("psnr", "ssim", "lpips", "score")}
    out["n"] = len(rows)
    # summaries without this key scored COLMAP-undistorted images; '+vignette' = the camera images black corners
    out["domain"] = "raw" if lens.vignette is None else "raw+vignette"
    return out, rows


def _save_checkpoint(path: Path, gaussians, iteration: int, cfg: TrainConfig, train_time_s: float, peak_vram_gb: float) -> None:
    """State to continue this optimisation: upstream capture() (params, Adam moments, densification
    stats) + the exposure affines and their Adam state, ~0.7 KB per Gaussian (4.3 GB at 6M).
    Written to a temp file then renamed, so a kill mid-write keeps the previous checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "iteration": iteration,
        "config": asdict(cfg),
        "gaussians": gaussians.capture(),
        "exposure": gaussians._exposure.detach(),
        "exposure_optimizer": gaussians.exposure_optimizer.state_dict(),
        "train_time_s": train_time_s,
        "peak_vram_gb": peak_vram_gb,
    }, tmp)
    os.replace(tmp, path)


def _restore_checkpoint(path: Path, gaussians, opt, cfg: TrainConfig) -> Tuple[int, float, float]:
    """Load a _save_checkpoint file into a freshly set-up GaussianModel; returns (first iteration to run,
    train time so far, peak VRAM so far). Refuses a checkpoint of another TrainConfig: continuing it
    would silently mix two runs."""
    # upstream capture() carries numpy scalars: spatial_lr_scale (= cameras_extent, float32 from float32 camera
    # centres) and the Adam lrs (float64 numpy lr schedules). Allow exactly those; anything executable stays refused.
    numpy_scalars = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(numpy_scalars):
        ckpt = torch.load(path, weights_only=True)  # tensors return to their saved device (Adam 'step' stays on CPU)
    # fields added after the checkpoint was written take their defaults (= behaviour before they existed)
    saved, now = {**asdict(TrainConfig()), **ckpt["config"]}, asdict(cfg)
    if saved != now:
        diff = {k: (saved.get(k), now.get(k)) for k in saved.keys() | now.keys() if saved.get(k) != now.get(k)}
        raise SystemExit(f"{path} is from a run with another TrainConfig (checkpoint, now): {diff}; "
                         "delete it (and its synced copy) to start over")
    gaussians.restore(ckpt["gaussians"], opt)  # upstream: params + Adam state + densification stats
    with torch.no_grad():
        gaussians._exposure.copy_(ckpt["exposure"])  # in place: exposure_optimizer is bound to this Parameter
    gaussians.exposure_optimizer.load_state_dict(ckpt["exposure_optimizer"])
    return ckpt["iteration"] + 1, ckpt["train_time_s"], ckpt["peak_vram_gb"]


def train(gs_repo: Path | str, source_dir: Path | str, raw_dir: Path | str, model_path: Path | str, cfg: TrainConfig,
          checkpoint_every: int = 0) -> Dict:
    """source_dir: undistorted COLMAP folder (preprocess_colmap.prepare_train_dir); raw_dir: the original
    competition train/ folder (images/ + sparse/0/cameras.bin) the test set is shot with.
    checkpoint_every: save model_path/checkpoint.pth every N iterations (0 = never); see module doc."""
    add_gs_repo_to_path(gs_repo)
    from gaussian_renderer import render
    from scene import GaussianModel, Scene
    from utils.general_utils import get_expon_lr_func
    from utils.loss_utils import l1_loss, ssim

    try:
        from fused_ssim import fused_ssim
    except ImportError:
        fused_ssim = None
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401  (accelerated rasterizer)
        sparse_adam_available = True
    except ImportError:
        sparse_adam_available = False
    if cfg.optimizer_type == "sparse_adam" and not sparse_adam_available:
        raise SystemExit("optimizer_type=sparse_adam needs the accelerated rasterizer (3dgs_accel)")
    check_config(cfg)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.set_device(torch.device("cuda:0"))

    source_dir, raw_dir, model_path = Path(source_dir), Path(raw_dir), Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    (model_path / "train_summary.json").unlink(missing_ok=True)  # exists <=> this run finished
    (model_path / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    dataset, opt, pipe = _upstream_params(cfg, source_dir, model_path)

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)  # writes cameras.json + input.ply
    gaussians.training_setup(opt)
    ckpt_path = model_path / CHECKPOINT_NAME
    first_iter, prior_time, prior_peak = 1, 0.0, 0.0
    if ckpt_path.is_file():
        first_iter, prior_time, prior_peak = _restore_checkpoint(ckpt_path, gaussians, opt, cfg)
        print(f"resumed from {ckpt_path} at iteration {first_iter - 1} (N={gaussians.get_xyz.shape[0]:,})")

    all_cams = scene.getTrainCameras()
    by_name = {c.image_name: c for c in all_cams}
    train_names, holdout_names = split_holdout(list(by_name), cfg.holdout_blocks, cfg.holdout_block_len)
    train_cams = [by_name[n] for n in train_names]
    holdout_cams = [by_name[n] for n in holdout_names]
    (model_path / "holdout.txt").write_text("\n".join(holdout_names), encoding="utf-8")
    print(f"train views: {len(train_cams)}  held-out: {len(holdout_cams)}")
    lens = make_lens(raw_dir, cfg)
    print(f"camera: canvas pad {lens.pad_x}x{lens.pad_y} px, vignette {'on' if lens.vignette is not None else 'off'}")
    raw_views = load_raw_views(lens, raw_dir, holdout_cams + (train_cams if cfg.lens_distortion else []),
                               device=cfg.data_device if cfg.lens_distortion else "cpu")

    background = torch.tensor([1.0] * 3 if dataset.white_background else [0.0] * 3, device="cuda")
    use_sparse_adam = opt.optimizer_type == "sparse_adam" and sparse_adam_available
    depth_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)
    lpips_fn = None
    if cfg.lambda_lpips > 0:
        import lpips

        lpips_fn = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    stack: List = []
    ema_loss = 0.0
    t0 = time.time()
    for it in range(first_iter, opt.iterations + 1):
        gaussians.update_learning_rate(it)
        if it % 1000 == 0:
            gaussians.oneupSHdegree()
        if not stack:
            stack = train_cams.copy()
        cam = stack.pop(random.randint(0, len(stack) - 1))

        if cfg.lens_distortion:
            view_cam, raw = raw_views[cam.image_name]
            gt = raw.cuda().float() / 255.0
        else:
            view_cam, gt = cam, cam.original_image.cuda()
        pkg = render(view_cam, gaussians, pipe, background, use_trained_exp=cfg.train_test_exp, separate_sh=sparse_adam_available)
        image = lens.image(pkg["render"]) if cfg.lens_distortion else pkg["render"]
        viewspace, visibility, radii = pkg["viewspace_points"], pkg["visibility_filter"], pkg["radii"]

        ll1 = l1_loss(image, gt)
        ssim_v = fused_ssim(image[None], gt[None]) if fused_ssim else ssim(image, gt)
        loss = (1.0 - opt.lambda_dssim) * ll1 + opt.lambda_dssim * (1.0 - ssim_v)
        if lpips_fn is not None and it >= cfg.lpips_from_iter:
            loss = loss + cfg.lambda_lpips * lpips_crop_loss(lpips_fn, image, gt, cfg.lpips_crop)
        if cfg.lambda_scale > 0:
            log_s = torch.log(gaussians.get_scaling)
            loss = loss + cfg.lambda_scale * (log_s.max(dim=1).values - log_s.min(dim=1).values).mean()
        if depth_weight(it) > 0 and cam.depth_reliable:
            depth_err = torch.abs((pkg["depth"] - cam.invdepthmap.cuda()) * cam.depth_mask.cuda()).mean()
            loss = loss + depth_weight(it) * depth_err
        loss.backward()

        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            if it % _LOG_EVERY == 0 or it == opt.iterations:
                rate = (it - first_iter + 1) / (time.time() - t0)
                print(f"[{it}/{opt.iterations}] loss={ema_loss:.5f} N={gaussians.get_xyz.shape[0]:,} "
                      f"{rate:.1f}it/s eta={(opt.iterations - it) / rate / 60:.0f}min")

            if it < opt.densify_until_iter:
                gaussians.max_radii2D[visibility] = torch.max(gaussians.max_radii2D[visibility], radii[visibility])
                gaussians.add_densification_stats(viewspace, visibility)
                if it > opt.densify_from_iter and it % opt.densification_interval == 0:
                    size_threshold = 20 if it > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
                    if cfg.max_gaussians:
                        _enforce_budget(gaussians, cfg.max_gaussians)
                if it % opt.opacity_reset_interval == 0 or (dataset.white_background and it == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if it < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                if use_sparse_adam:
                    gaussians.optimizer.step(radii > 0, radii.shape[0])
                else:
                    gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if checkpoint_every and it % checkpoint_every == 0:
                    _save_checkpoint(ckpt_path, gaussians, it, cfg, prior_time + time.time() - t0,
                                     max(prior_peak, torch.cuda.max_memory_allocated() / 1e9))
                    print(f"{CHECKPOINT_SAVED}{ckpt_path}")

    train_time = prior_time + time.time() - t0
    print(f"\n[ITER {opt.iterations}] saving {gaussians.get_xyz.shape[0]} Gaussians")
    scene.save(opt.iterations)  # point_cloud/iteration_N + exposure.json

    summary: Dict = {
        "gaussians": int(gaussians.get_xyz.shape[0]),
        "train_time_s": round(train_time, 1),
        "peak_vram_gb": round(max(prior_peak, torch.cuda.max_memory_allocated() / 1e9), 2),
        "train_views": len(train_cams),
        "holdout_views": len(holdout_cams),
        "env": environment(gs_repo),
    }
    if first_iter > 1:
        summary["resumed_from"] = first_iter - 1  # this session continued a checkpoint (traceability)
    if holdout_cams:
        exposure_of = None
        if cfg.train_test_exp:
            centers = np.stack([c.camera_center.cpu().numpy() for c in train_cams])
            exposure_of = {
                h.image_name: gaussians.get_exposure_from_name(train_cams[nearest_index(centers, h.camera_center.cpu().numpy())].image_name)
                for h in holdout_cams
            }
        summary["holdout"], rows = evaluate_views(render, gaussians, pipe, background, lens, {n: raw_views[n] for n in holdout_names}, exposure_of)
        write_csv(model_path / "holdout_per_image.csv", rows)
        print("held-out:", summary["holdout"])
    (model_path / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ckpt_path.unlink(missing_ok=True)  # superseded by point_cloud/iteration_N
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3DGS on an undistorted COLMAP folder")
    parser.add_argument("--gs_repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="undistorted folder with images/ and sparse/0 (and depths/)")
    parser.add_argument("--raw_dir", type=Path, required=True, help="original competition train/ folder (images/, sparse/0/cameras.bin)")
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--checkpoint_every", type=int, default=0, help="save a resumable model_path/checkpoint.pth every N iterations (0 = off)")
    add_config_args(parser)
    args = parser.parse_args()
    train(args.gs_repo, args.source, args.raw_dir, args.model_path, config_from_args(args), args.checkpoint_every)


def demo() -> None:
    """Self-check (CPU): config <-> argv round-trip, held-out split shape, exposure affine identity,
    budget pruning, checkpoint save -> resume continues the uninterrupted optimisation exactly."""
    cfg = TrainConfig(lambda_lpips=0.1, depths=True, antialiasing=False, max_gaussians=2_000_000)
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    assert config_from_args(parser.parse_args(config_to_argv(cfg))) == cfg

    names = [f"f{i:03d}.jpg" for i in range(240)]
    train_n, held = split_holdout(names, blocks=4, block_len=6)
    assert len(held) == 24 and len(train_n) == 216 and len(set(held) & set(train_n)) == 0
    assert held[:6] == names[27:33], held[:6]  # block 0 centred at 30
    assert all(names.index(held[i + 1]) == names.index(held[i]) + 1 for i in range(5))  # contiguous
    assert split_holdout(names, 0, 6) == (names, [])

    img = torch.rand(3, 8, 8)
    assert torch.allclose(apply_exposure(img, torch.eye(3, 4)), img)
    assert nearest_index(np.array([[0, 0, 0], [1, 0, 0], [5, 0, 0.0]]), np.array([4.2, 0, 0])) == 2

    class Stub:  # minimal GaussianModel surface used by _enforce_budget
        def __init__(self):
            self.get_xyz = torch.zeros(5, 3)
            self.get_opacity = torch.tensor([[0.5], [0.001], [0.3], [0.9], [0.01]])

        def prune_points(self, mask):
            self.get_xyz = self.get_xyz[~mask]
            self.get_opacity = self.get_opacity[~mask]
            self.tmp_radii = self.tmp_radii[~mask]

    g = Stub()
    _enforce_budget(g, 3)
    assert g.get_xyz.shape[0] == 3 and torch.allclose(g.get_opacity.squeeze(1), torch.tensor([0.5, 0.3, 0.9]))  # two dimmest dropped
    _enforce_budget(g, 3)
    assert g.get_xyz.shape[0] == 3  # at budget: untouched

    class Model:  # upstream capture/restore/training_setup semantics, exposure_optimizer bound to _exposure
        def __init__(self):
            self._xyz = torch.nn.Parameter(torch.zeros(4, 3))
            self._exposure = torch.nn.Parameter(torch.eye(3, 4)[None].repeat(2, 1, 1))
            self.spatial_lr_scale = np.float32(2.5)  # upstream cameras_extent: numpy float32 (float32 camera centres)
            self.training_setup(None)

        def training_setup(self, _):  # upstream xyz lr = position_lr_init * spatial_lr_scale -> numpy float32
            self.optimizer = torch.optim.Adam([{"params": [self._xyz], "lr": 0.04 * self.spatial_lr_scale, "name": "xyz"}],
                                              lr=0.0, eps=1e-15)
            self.exposure_optimizer = torch.optim.Adam([self._exposure])

        def capture(self):
            return self._xyz, self.optimizer.state_dict(), self.spatial_lr_scale

        def restore(self, model_args, training_args):
            self._xyz, opt_dict, self.spatial_lr_scale = model_args
            self.training_setup(training_args)
            self.optimizer.load_state_dict(opt_dict)

        def step(self):
            for o in (self.optimizer, self.exposure_optimizer):  # upstream update_learning_rate: numpy float64 lrs
                o.param_groups[0]["lr"] = np.float64(0.1)
            (((self._xyz - 1) ** 2).sum() + (self._exposure ** 2).sum()).backward()
            for o in (self.optimizer, self.exposure_optimizer):
                o.step()
                o.zero_grad()

    import tempfile
    from dataclasses import replace

    trained = Model()
    for _ in range(3):
        trained.step()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / CHECKPOINT_NAME
        _save_checkpoint(path, trained, 300, cfg, 12.5, 3.4)
        assert [p.name for p in Path(tmp).iterdir()] == [CHECKPOINT_NAME]  # temp file renamed into place
        old = torch.load(path, weights_only=False)  # a checkpoint written before a TrainConfig field existed ...
        del old["config"]["undistort_interp"]
        torch.save(old, Path(tmp) / "old.pth")
        assert _restore_checkpoint(Path(tmp) / "old.pth", Model(), None, cfg)[0] == 301  # ... resumes (field = default)
        (Path(tmp) / "old.pth").unlink()
        resumed = Model()
        assert _restore_checkpoint(path, resumed, None, cfg) == (301, 12.5, 3.4)
        assert resumed.exposure_optimizer.param_groups[0]["params"][0] is resumed._exposure
        trained.step()
        resumed.step()  # Adam moments + exposure state restored: identical to the uninterrupted run
        assert torch.equal(resumed._xyz, trained._xyz) and torch.equal(resumed._exposure, trained._exposure)
        try:
            _restore_checkpoint(path, Model(), None, replace(cfg, seed=1))
            raise AssertionError("checkpoint of another TrainConfig was accepted")
        except SystemExit as e:
            assert "{'seed': (0, 1)}" in str(e), e
    for bad in (TrainConfig(lens_vignette=False), TrainConfig(lens_distortion=True, undistort_interp="lanczos")):
        try:
            check_config(bad)
            raise AssertionError(f"accepted {bad}")
        except SystemExit:
            pass
    check_config(TrainConfig(lens_distortion=True, lens_ignore_k=True))
    print("train.demo: OK")


if __name__ == "__main__":
    main()
