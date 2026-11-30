"""Competition metrics: Score = 0.4*(1-LPIPS) + 0.3*SSIM + 0.3*PSNR/psnr_max.

Images: numpy or torch, HWC or CHW, float in [0,1] or integer in [0,255].
SSIM uses the Wang et al. 2004 settings (11x11 Gaussian window, sigma=1.5),
which is also what 3DGS and the usual NVS evaluations report.

Per-image rows (image_row) add PSNR and LPIPS per radial band of the frame (b0 = centre ...
b3 = corners): lens effects live at the border, so a global mean can hide where a method wins or loses.

    python -m vai_nvs.metrics --run_dir outputs/<run> --data_root phase1   # (re-)score a run's test renders
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

ImageLike = Union[np.ndarray, torch.Tensor]

# ponytail: psnr_max=50 is a guess at the "normalization per competition rules"; make it
# a parameter everywhere so it can be corrected once the rules are known.
PSNR_MAX = 50.0
RADIAL_EDGES = (0.25, 0.5, 0.75)  # r = |pixel - image centre| / half-diagonal -> bands b0..b3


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


def psnr_from_mse(mse: float) -> float:
    return float("inf") if mse == 0.0 else float(-10.0 * np.log10(mse))


def psnr(pred: ImageLike, gt: ImageLike) -> float:
    return psnr_from_mse(float(np.mean((to_float_hwc(pred) - to_float_hwc(gt)) ** 2)))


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
def _lpips_model(net: str, device: str, spatial: bool = False):
    import lpips as lpips_lib

    return lpips_lib.LPIPS(net=net, spatial=spatial, verbose=False).to(device).eval()


def _lpips_input(x: ImageLike, device: str) -> torch.Tensor:
    return torch.from_numpy(to_float_hwc(x)).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0  # lpips expects [-1,1]


def lpips(pred: ImageLike, gt: ImageLike, net: str = "alex", device: str = "cuda") -> float:
    with torch.no_grad():
        return float(_lpips_model(net, device)(_lpips_input(pred, device), _lpips_input(gt, device)).item())


def lpips_map(pred: ImageLike, gt: ImageLike, net: str = "alex", device: str = "cuda") -> np.ndarray:
    """(H, W) spatial LPIPS (layer maps upsampled to the input size); its mean ~= lpips()."""
    with torch.no_grad():
        return _lpips_model(net, device, True)(_lpips_input(pred, device), _lpips_input(gt, device))[0, 0].cpu().numpy()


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


@lru_cache(maxsize=4)
def radial_bands(height: int, width: int) -> np.ndarray:
    """(H, W) band index 0..len(RADIAL_EDGES) of every pixel."""
    ys, xs = np.mgrid[0:height, 0:width]
    r = np.hypot(xs - (width - 1) / 2, ys - (height - 1) / 2) / np.hypot((width - 1) / 2, (height - 1) / 2)
    return np.digitize(r, RADIAL_EDGES)


def band_means(values: np.ndarray, bands: np.ndarray) -> List[float]:
    n = len(RADIAL_EDGES) + 1
    return (np.bincount(bands.ravel(), weights=values.ravel(), minlength=n) / np.bincount(bands.ravel(), minlength=n)).tolist()


def image_row(name: str, pred: ImageLike, gt: ImageLike, psnr_max: float = PSNR_MAX, device: str = "cuda") -> Dict:
    """One CSV row: competition metrics + psnr_b<i> / lpips_b<i> per radial band."""
    p, g = to_float_hwc(pred), to_float_hwc(gt)
    row: Dict = {"image": name, **asdict(competition_score(p, g, psnr_max, device))}
    bands = radial_bands(*p.shape[:2])
    mse = band_means(((p - g) ** 2).mean(axis=2), bands)
    lp = band_means(lpips_map(p, g, device=device), bands)
    for b, (m, l) in enumerate(zip(mse, lp)):
        row[f"psnr_b{b}"] = psnr_from_mse(m)
        row[f"lpips_b{b}"] = l
    return row


def mean_row(rows: Sequence[Dict]) -> Dict[str, float]:
    """Mean of every numeric column over rows (PSNR columns: finite values only, inf = identical image)."""
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("inf")
    return out


def write_csv(path: Path | str, rows: Sequence[Dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_scene(
    pred_dir: Path | str,
    gt_dir: Path | str,
    image_names: Sequence[str],
    out_csv: Optional[Path | str] = None,
    psnr_max: float = PSNR_MAX,
    device: str = "cuda",
) -> List[Dict]:
    """Per-image rows (image_row) over image_names (exact file names in both dirs), also written to
    out_csv if given. Raises if any pair is missing: a silently shrunken mean would overstate the score."""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    missing = [n for n in image_names if not (pred_dir / n).is_file() or not (gt_dir / n).is_file()]
    if missing or not image_names:
        raise FileNotFoundError(f"Missing pred/gt pairs under {pred_dir} / {gt_dir}: {missing[:5]}")
    rows = [
        image_row(name, np.asarray(Image.open(pred_dir / name).convert("RGB")), np.asarray(Image.open(gt_dir / name).convert("RGB")),
                  psnr_max, device)
        for name in image_names
    ]
    if out_csv is not None:
        write_csv(out_csv, rows)
    return rows


def main() -> None:
    """Score every scene of a run that has test GT -> outputs/<run>/models/<scene>/test_per_image.csv."""
    from vai_nvs.scenes import discover_scenes
    from vai_nvs.test_poses import load_test_poses

    parser = argparse.ArgumentParser(description="Score a run's test renders against the public-set GT")
    parser.add_argument("--run_dir", type=Path, required=True, help="outputs/<run> with renders/<scene>/")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for scene in discover_scenes(args.data_root):
        renders = args.run_dir / "renders" / scene.scene_id
        if scene.test_images_dir is None or not renders.is_dir():
            continue
        out = args.run_dir / "models" / scene.scene_id / "test_per_image.csv"
        rows = evaluate_scene(renders, scene.test_images_dir, [p.image_name for p in load_test_poses(scene.test_poses_csv)],
                              out, device=args.device)
        m = mean_row(rows)
        print(f"{scene.scene_id}: n={len(rows)} PSNR={m['psnr']:.2f} SSIM={m['ssim']:.4f} LPIPS={m['lpips']:.4f} -> {out}")


def demo() -> None:
    """Self-check: identical images -> SSIM 1, PSNR inf -> psnr_norm 1; uint8 and float inputs agree;
    CHW and HWC agree; radial bands are concentric and band_means/mean_row/write_csv round-trip (no LPIPS
    weights needed)."""
    import tempfile

    rng = np.random.default_rng(0)
    img_u8 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img_f = img_u8.astype(np.float32) / 255.0
    assert abs(ssim(img_u8, img_u8) - 1.0) < 1e-6
    assert psnr(img_u8, img_u8) == float("inf") and psnr_normalized(float("inf")) == 1.0
    assert np.allclose(to_float_hwc(img_u8), img_f)
    assert np.allclose(to_float_hwc(np.transpose(img_f, (2, 0, 1))), img_f)
    noisy = np.clip(img_f + rng.normal(0, 0.05, img_f.shape), 0, 1).astype(np.float32)
    assert 0.0 < ssim(img_f, noisy) < 1.0 and 10.0 < psnr(img_f, noisy) < 40.0

    bands = radial_bands(9, 13)
    assert bands[4, 6] == 0 and bands[0, 0] == bands[8, 12] == len(RADIAL_EDGES)  # centre / corners
    assert set(np.unique(bands)) == set(range(len(RADIAL_EDGES) + 1))
    err = bands.astype(np.float64) * 2.0  # error = 2 * band index
    assert np.allclose(band_means(err, bands), [0.0, 2.0, 4.0, 6.0])

    rows = [{"image": "a", "psnr": float("inf"), "lpips": 0.1}, {"image": "b", "psnr": 30.0, "lpips": 0.3}]
    assert mean_row(rows) == {"psnr": 30.0, "lpips": 0.2}
    with tempfile.TemporaryDirectory() as tmp:
        write_csv(Path(tmp) / "x" / "r.csv", rows)
        back = list(csv.DictReader((Path(tmp) / "x" / "r.csv").open(encoding="utf-8")))
        assert [r["image"] for r in back] == ["a", "b"] and float(back[1]["psnr"]) == 30.0
    print("metrics.demo: OK")


if __name__ == "__main__":
    main()
