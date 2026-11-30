"""Competition metrics: Score = 0.4*(1-LPIPS) + 0.3*SSIM + 0.3*PSNR/psnr_max.

Images: numpy or torch, HWC or CHW, float in [0,1] or integer in [0,255].
SSIM uses the Wang et al. 2004 settings (11x11 Gaussian window, sigma=1.5),
which is also what 3DGS and the usual NVS evaluations report.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

ImageLike = Union[np.ndarray, torch.Tensor]

# ponytail: psnr_max=50 is a guess at the "normalization per competition rules"; make it
# a parameter everywhere so it can be corrected once the rules are known.
PSNR_MAX = 50.0


@dataclass
class Metrics:
    psnr: float
    ssim: float
    lpips: float
    psnr_norm: float
    score: float


def to_float_hwc(img: ImageLike) -> np.ndarray:
    """-> float32 HxWx3 in [0,1]. Integer dtypes are assumed to be 0..255."""
    arr = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr / 255.0
    arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return arr


def psnr(pred: ImageLike, gt: ImageLike) -> float:
    mse = float(np.mean((to_float_hwc(pred) - to_float_hwc(gt)) ** 2))
    return float("inf") if mse == 0.0 else float(-10.0 * np.log10(mse))


def psnr_normalized(psnr_val: float, psnr_max: float = PSNR_MAX) -> float:
    return float(np.clip(psnr_val / psnr_max, 0.0, 1.0))


def ssim(pred: ImageLike, gt: ImageLike) -> float:
    return float(
        structural_similarity(
            to_float_hwc(pred),
            to_float_hwc(gt),
            data_range=1.0,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


@lru_cache(maxsize=None)
def _lpips_model(net: str, device: str):
    import lpips as lpips_lib

    return lpips_lib.LPIPS(net=net).to(device).eval()


def lpips(pred: ImageLike, gt: ImageLike, net: str = "alex", device: str = "cuda") -> float:
    def to_tensor(x: ImageLike) -> torch.Tensor:
        t = torch.from_numpy(to_float_hwc(x)).permute(2, 0, 1).unsqueeze(0).to(device)
        return t * 2.0 - 1.0  # lpips expects [-1,1]

    with torch.no_grad():
        return float(_lpips_model(net, device)(to_tensor(pred), to_tensor(gt)).item())


def competition_score(
    pred: ImageLike, gt: ImageLike, psnr_max: float = PSNR_MAX, lpips_device: str = "cuda"
) -> Metrics:
    psnr_val = psnr(pred, gt)
    ssim_val = ssim(pred, gt)
    lpips_val = lpips(pred, gt, device=lpips_device)
    psnr_n = psnr_normalized(psnr_val, psnr_max)
    return Metrics(
        psnr=psnr_val,
        ssim=ssim_val,
        lpips=lpips_val,
        psnr_norm=psnr_n,
        score=0.4 * (1.0 - lpips_val) + 0.3 * ssim_val + 0.3 * psnr_n,
    )


def evaluate_scene(
    pred_dir: Path | str,
    gt_dir: Path | str,
    image_names: Sequence[str],
    psnr_max: float = PSNR_MAX,
    lpips_device: str = "cuda",
) -> Tuple[Metrics, List[Tuple[str, Metrics]]]:
    """Mean metrics over image_names (exact file names in both dirs). Raises if any
    pair is missing: a silently shrunken mean would overstate the score."""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    missing = [n for n in image_names if not (pred_dir / n).is_file() or not (gt_dir / n).is_file()]
    if missing or not image_names:
        raise FileNotFoundError(f"Missing pred/gt pairs under {pred_dir} / {gt_dir}: {missing[:5]}")

    per_image: List[Tuple[str, Metrics]] = []
    for name in image_names:
        pred = np.asarray(Image.open(pred_dir / name).convert("RGB"))
        gt = np.asarray(Image.open(gt_dir / name).convert("RGB"))
        per_image.append((name, competition_score(pred, gt, psnr_max, lpips_device)))

    def mean(attr: str, finite_only: bool = False) -> float:
        vals = [getattr(m, attr) for _, m in per_image]
        if finite_only:
            vals = [v for v in vals if np.isfinite(v)] or [float("inf")]
        return float(np.mean(vals))

    avg = Metrics(
        psnr=mean("psnr", finite_only=True),
        ssim=mean("ssim"),
        lpips=mean("lpips"),
        psnr_norm=mean("psnr_norm"),
        score=mean("score"),
    )
    return avg, per_image


def demo() -> None:
    """Self-check: identical images -> SSIM 1, PSNR inf -> psnr_norm 1; uint8 and
    float inputs agree; CHW and HWC agree."""
    rng = np.random.default_rng(0)
    img_u8 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img_f = img_u8.astype(np.float32) / 255.0
    assert abs(ssim(img_u8, img_u8) - 1.0) < 1e-6
    assert psnr(img_u8, img_u8) == float("inf") and psnr_normalized(float("inf")) == 1.0
    assert np.allclose(to_float_hwc(img_u8), img_f)
    assert np.allclose(to_float_hwc(np.transpose(img_f, (2, 0, 1))), img_f)
    noisy = np.clip(img_f + rng.normal(0, 0.05, img_f.shape), 0, 1).astype(np.float32)
    assert 0.0 < ssim(img_f, noisy) < 1.0 and 10.0 < psnr(img_f, noisy) < 40.0
    print("metrics.demo: OK")
