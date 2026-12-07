"""Dataset and method figures for the DL3DV-Benchmark paper / slides (no trained model needed).

    python scripts/make_figures.py --data data/dl3dv

Reads only TRAIN images, COLMAP models and test_poses.csv (never test images). Writes:
  paper/figures/{samples,trajectory,frame_gap,distortion,lens_canvas,resampling}.pdf
  paper/tables/{dataset,dataset_macros}.tex, results/{dataset.csv,dataset_stats.json}
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vai_nvs.cameras import Lens  # noqa: E402
from vai_nvs.preprocess_colmap import IMAGE_SUFFIXES, read_first_camera, undistort_maps  # noqa: E402
from vai_nvs.scenes import SCENE_SPLIT_ROLE  # noqa: E402
from vai_nvs.test_poses import qvec2rotmat  # noqa: E402

plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "savefig.bbox": "tight"})

MILD_EXAMPLE = "6e11e7f4fea3"
STRONG_EXAMPLE = "ec1e44d4dc0f"


def list_photos(d: Path) -> List[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def read_image_centres(path: Path) -> Dict[str, np.ndarray]:
    """COLMAP images.bin -> {name: camera centre -R^T t}."""
    b = path.read_bytes()
    (n,), o, out = struct.unpack_from("<Q", b, 0), 8, {}
    for _ in range(n):
        q = struct.unpack_from("<4d", b, o + 4)
        t = np.array(struct.unpack_from("<3d", b, o + 36))
        o += 4 + 32 + 24 + 4
        end = b.index(b"\x00", o)
        name, o = b[o:end].decode(), end + 1
        (npts,) = struct.unpack_from("<Q", b, o)
        o += 8 + 24 * npts
        out[name] = -qvec2rotmat(q).T @ t
    return out


def frame_index(name: str) -> int:
    return int(re.findall(r"\d+", name)[-1])


def displacement_px(raw_cam: Tuple[int, int, int, Tuple[float, ...]]) -> np.ndarray:
    """Per-pixel Euclidean displacement |distorted - pinhole| in pixels."""
    mid, w, h, p = raw_cam
    if mid == 4:
        fx, fy, cx, cy, k1, k2, p1, p2 = p
    else:
        fx = fy = p[0]
        cx, cy, k1 = p[1:4]
        k2 = p[4] if mid == 3 else 0.0
        p1 = p2 = 0.0
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = (u - cx) / fx, (v - cy) / fy
    r2 = x * x + y * y
    s = k1 * r2 + k2 * r2 * r2
    dx = x * s + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = y * s + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.hypot(fx * dx, fy * dy)


def scene_table(data_root: Path) -> pd.DataFrame:
    rows = []
    for scene in SCENE_SPLIT_ROLE:
        sdir = data_root / scene
        if not (sdir / "train" / "sparse" / "0" / "cameras.bin").is_file():
            continue
        train = list_photos(sdir / "train" / "images")
        test_csv = (sdir / "test" / "test_poses.csv").read_text(encoding="utf-8").splitlines()[1:]
        test = [line.split(",")[0] for line in test_csv if line.strip()]
        raw_cam = read_first_camera(sdir / "train" / "sparse" / "0" / "cameras.bin")
        mid, w, h, p = raw_cam
        k1, k2 = (p[4], p[5]) if mid == 4 else (p[3], p[4] if mid == 3 else 0.0)
        fx = p[0]
        tr = np.array(sorted(frame_index(x.name) for x in train))
        gaps = [int(np.abs(tr - frame_index(t)).min()) for t in test]
        registered = len(read_image_centres(sdir / "train" / "sparse" / "0" / "images.bin"))
        max_disp = float(displacement_px(raw_cam).max())
        rows.append({
            "scene": scene, "role": SCENE_SPLIT_ROLE[scene][1],
            "train": len(train), "test": len(test), "registered": registered,
            "test_gt": (sdir / "test" / "images").is_dir(),
            "width": w, "height": h, "fx": fx, "k1": k1, "k2": k2, "max_disp_px": max_disp,
            "gap_mean": float(np.mean(gaps)), "gap_max": int(max(gaps)), "gaps": gaps,
        })
    return pd.DataFrame(rows)


def fig_samples(data_root: Path, table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(8, 3.2))
    for ax, (_, r) in zip(axes.ravel(), table.iterrows()):
        photos = list_photos(data_root / r.scene / "train" / "images")
        im = Image.open(photos[len(photos) // 2]).convert("RGB")
        ax.imshow(im)
        ax.set_title(f"{r.scene} ({r.role})\n$k_1$={r.k1:+.3f}, max {r.max_disp_px:.1f} px", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_trajectory(data_root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    for ax, scene in zip(axes, [MILD_EXAMPLE, STRONG_EXAMPLE]):
        sdir = data_root / scene
        centres = read_image_centres(sdir / "train" / "sparse" / "0" / "images.bin")
        test = {line.split(",")[0] for line in (sdir / "test" / "test_poses.csv").read_text(encoding="utf-8").splitlines()[1:] if line.strip()}
        train = {p.name for p in list_photos(sdir / "train" / "images")}
        names = sorted(centres, key=frame_index)
        c = np.stack([centres[n] for n in names])
        c0 = c - c.mean(0)
        xy = c0 @ np.linalg.svd(c0, full_matrices=False)[2][:2].T
        ax.plot(xy[:, 0], xy[:, 1], color="0.85", lw=0.6, zorder=0)
        for group, style in ((train, dict(s=4, c="tab:blue", label="train")), (test, dict(s=14, c="tab:red", marker="x", label="test GT"))):
            mask = np.array([n in group for n in names])
            ax.scatter(*xy[mask].T, **{**style, "label": f"{style['label']} ({mask.sum()})"})
        ax.set_title(f"{scene}: camera centres (capture order in grey)")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_frame_gap(table: pd.DataFrame, out: Path) -> None:
    gaps = np.concatenate(table.gaps.to_numpy())
    values, counts = np.unique(gaps, return_counts=True)
    fig, ax = plt.subplots(figsize=(3.8, 2.4))
    ax.bar(values, counts, color="tab:red", width=0.5)
    ax.set_xlabel("frame-index distance to nearest train frame")
    ax.set_ylabel(f"test frames (all {len(table)} scenes)")
    ax.set_xticks(values)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_distortion(data_root: Path, table: pd.DataFrame, out: Path) -> Dict[str, float]:
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    stats = {}
    for ax, scene in zip(axes, [MILD_EXAMPLE, STRONG_EXAMPLE]):
        raw_cam = read_first_camera(data_root / scene / "train" / "sparse" / "0" / "cameras.bin")
        r = table[table.scene == scene].iloc[0]
        d = displacement_px(raw_cam)
        stats[scene] = float(d.max())
        im = ax.imshow(d, cmap="magma")
        levels = [1, 3, 6, 12] if d.max() > 10 else [0.2, 0.5, 1.0, 1.5]
        ax.contour(d, levels=levels, colors="w", linewidths=0.6)
        ax.set_title(f"{scene}: $k_1$={r.k1:+.4f}, $k_2$={r.k2:+.4f}, max {d.max():.1f} px")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.035, label="|distorted - pinhole| [px]")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return stats


def fig_lens_canvas(data_root: Path, out: Path) -> Dict[str, int]:
    lens = Lens.from_scene(data_root / STRONG_EXAMPLE / "train", device="cpu", vignette=False)
    g = lens.grid[0].numpy()
    sx = (g[..., 0] + 1) / 2 * (lens.width + 2 * lens.pad_x - 1) - lens.pad_x
    sy = (g[..., 1] + 1) / 2 * (lens.height + 2 * lens.pad_y - 1) - lens.pad_y
    border = np.concatenate([np.stack([sx[0], sy[0]], 1), np.stack([sx[:, -1], sy[:, -1]], 1),
                             np.stack([sx[-1, ::-1], sy[-1, ::-1]], 1), np.stack([sx[::-1, 0], sy[::-1, 0]], 1)])
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    W, H, px, py = lens.width, lens.height, lens.pad_x, lens.pad_y
    ax.add_patch(plt.Rectangle((-px, -py), W + 2 * px, H + 2 * py, fill=False, ec="tab:green", lw=1.2, label=f"rendered canvas (+{px}/{py} px)"))
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec="0.4", ls="--", lw=1, label="pinhole frame"))
    ax.plot(border[:, 0], border[:, 1], c="tab:red", lw=1.2, label="what the raw photo sees")
    ax.set_xlim(-px - 30, W + px + 30)
    ax.set_ylim(H + py + 30, -py - 30)
    ax.set_aspect("equal")
    ax.set_title(f"{STRONG_EXAMPLE}: barrel distortion sees beyond the pinhole frame")
    ax.legend(fontsize=6, loc="center")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"pad_x": px, "pad_y": py}


def radial_power(gray: np.ndarray, bins: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    idx = np.digitize(np.hypot(fx, fy), bins) - 1
    ok = (idx >= 0) & (idx < len(bins) - 1)
    return np.bincount(idx[ok], weights=power[ok], minlength=len(bins) - 1)


def fig_resampling(data_root: Path, out: Path, n_images: int = 12) -> Dict[str, float]:
    sdir = data_root / MILD_EXAMPLE / "train"
    raw_cam = read_first_camera(sdir / "sparse" / "0" / "cameras.bin")
    mid, w, h, p = raw_cam
    pin_p = p[:4] if mid == 4 else (p[0], p[0], p[1], p[2])
    mx, my = undistort_maps(raw_cam, (1, w, h, pin_p))
    photos = list_photos(sdir / "images")
    bins = np.linspace(0, 0.5, 26)
    acc = {"raw": 0.0, "bilinear": 0.0, "lanczos": 0.0}
    example = photos[0]
    for q in photos[:: max(1, len(photos) // n_images)][:n_images]:
        raw = np.asarray(Image.open(q).convert("RGB"))
        for key, img in (("raw", raw), ("bilinear", cv2.remap(raw, mx, my, cv2.INTER_LINEAR)), ("lanczos", cv2.remap(raw, mx, my, cv2.INTER_LANCZOS4))):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)[30:-30, 30:-30]
            acc[key] = acc[key] + radial_power(gray, bins)
        example = q
    centres = (bins[:-1] + bins[1:]) / 2
    raw = np.asarray(Image.open(example).convert("RGB"))
    crops = {"original photo": raw, "bilinear (COLMAP)": cv2.remap(raw, mx, my, cv2.INTER_LINEAR), "Lanczos-4": cv2.remap(raw, mx, my, cv2.INTER_LANCZOS4)}
    fig = plt.figure(figsize=(8, 2.5))
    for i, (title, img) in enumerate(crops.items()):
        ax = fig.add_subplot(1, 4, i + 1)
        ax.imshow(img[h // 2 - 28 : h // 2 + 28, w // 2 - 36 : w // 2 + 36], interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    ax = fig.add_subplot(1, 4, 4)
    for key, c in (("bilinear", "tab:red"), ("lanczos", "tab:blue")):
        ax.plot(centres, acc[key] / acc["raw"], c=c, label=key)
    ax.axhline(1, c="0.5", lw=0.6)
    ax.set_xlabel("spatial frequency [cycles/px]")
    ax.set_ylabel("power / original")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    hi = centres >= 0.25
    return {key: float(acc[key][hi].sum() / acc["raw"][hi].sum()) for key in ("bilinear", "lanczos")}


def write_dataset_tex(table: pd.DataFrame, out: Path) -> None:
    lines = [r"\begin{tabular}{llrrrccr}", r"\toprule",
             r"Scene & Role & \#train & \#test & \#reg. & $k_1$ & $k_2$ & Max shift (px) \\", r"\midrule"]
    for _, r in table.iterrows():
        lines.append(" & ".join([r.scene, r.role, str(r.train), str(r.test), str(r.registered),
                                 f"{r.k1:+.4f}", f"{r.k2:+.4f}", f"{r.max_disp_px:.1f}"]) + r" \\")
    lines += [r"\midrule", rf"Total & & {table.train.sum()} & {table.test.sum()} & {table.registered.sum()} & & & \\",
              r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(stats: Dict, out: Path) -> None:
    pct = lambda v: f"{100 * v:.0f}"  # noqa: E731
    macros = {
        "NumScenes": stats["scenes"],
        "NumTrain": f"{stats['train_images']:,}",
        "NumTestPoses": stats["test_poses"],
        "NumTestGT": stats["test_gt_images"],
        "GapOneShare": pct(stats["test_frames_gap1_share"]),
        "MaxDistMild": f"{stats['max_distortion_px'][MILD_EXAMPLE]:.1f}",
        "MaxDistStrong": f"{stats['max_distortion_px'][STRONG_EXAMPLE]:.1f}",
        "PadX": stats["canvas_pad_strong"]["pad_x"],
        "PadY": stats["canvas_pad_strong"]["pad_y"],
        "HFBilinear": pct(stats["high_freq_power_retained"]["bilinear"]),
        "HFLanczos": pct(stats["high_freq_power_retained"]["lanczos"]),
        "HFLossBilinear": pct(1 - stats["high_freq_power_retained"]["bilinear"]),
        "MildScene": MILD_EXAMPLE,
        "StrongScene": STRONG_EXAMPLE,
    }
    out.write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "dl3dv")
    p.add_argument("--paper", type=Path, default=ROOT / "paper")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args()
    figs, tables = args.paper / "figures", args.paper / "tables"
    for d in (figs, tables, args.results):
        d.mkdir(parents=True, exist_ok=True)

    table = scene_table(args.data)
    assert not table.empty, f"no DL3DV scenes found under {args.data}; run scripts/prepare_dl3dv.py first"
    table.drop(columns=["gaps"]).to_csv(args.results / "dataset.csv", index=False)
    write_dataset_tex(table, tables / "dataset.tex")
    stats: Dict = {
        "scenes": len(table),
        "train_images": int(table.train.sum()),
        "test_poses": int(table.test.sum()),
        "test_gt_images": int(table[table.test_gt].test.sum()),
        "test_frames_gap1_share": float(np.mean(np.concatenate(table.gaps.to_numpy()) == 1)),
    }
    fig_samples(args.data, table, figs / "samples.pdf")
    fig_trajectory(args.data, figs / "trajectory.pdf")
    fig_frame_gap(table, figs / "frame_gap.pdf")
    stats["max_distortion_px"] = fig_distortion(args.data, table, figs / "distortion.pdf")
    stats["canvas_pad_strong"] = fig_lens_canvas(args.data, figs / "lens_canvas.pdf")
    stats["high_freq_power_retained"] = fig_resampling(args.data, figs / "resampling.pdf")
    (args.results / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_macros(stats, tables / "dataset_macros.tex")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
