"""Dataset and method figures for the paper / slides (no trained model needed).

    python scripts/make_figures.py --data VAI_NVS_DATA.zip      # or --data . (extracted phase1/)

Reads only TRAIN images, COLMAP models and test_poses.csv (never test images). Writes
  paper/figures/{samples,trajectory,frame_gap,distortion,vignette,lens_canvas,resampling}.pdf
  paper/tables/dataset.tex, results/dataset.csv, results/dataset_stats.json (numbers quoted in the text)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import struct
import sys
import tempfile
import zipfile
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
from vai_nvs.cameras import Lens, fit_vignette  # noqa: E402
from vai_nvs.preprocess_colmap import CAMERA_NUM_PARAMS, undistort_maps  # noqa: E402
from vai_nvs.scenes import SCENE_SPLIT_ROLE  # noqa: E402
from vai_nvs.test_poses import qvec2rotmat  # noqa: E402

plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "savefig.bbox": "tight"})


class Data:
    """phase1/ files from the competition zip or an extracted folder, by path relative to its root."""

    def __init__(self, src: Path):
        self.zip = zipfile.ZipFile(src) if src.suffix == ".zip" else None
        self.root = src
        names = self.zip.namelist() if self.zip else [p.relative_to(src).as_posix() for p in (src / "phase1").rglob("*") if p.is_file()]
        self.names = sorted(n for n in names if n.startswith("phase1/") and "__MACOSX" not in n and not n.endswith("/"))

    def read(self, rel: str) -> bytes:
        return self.zip.read(rel) if self.zip else (self.root / rel).read_bytes()

    def image(self, rel: str, draft: Tuple[int, int] | None = None) -> Image.Image:
        im = Image.open(io.BytesIO(self.read(rel)))
        if draft:
            im.draft("RGB", draft)
        return im.convert("RGB")

    def scenes(self) -> List[str]:
        return sorted({"/".join(n.split("/")[:3]) for n in self.names if n.count("/") >= 3})


def read_camera(b: bytes):
    _, model_id, w, h = struct.unpack_from("<iiQQ", b, 8)
    return model_id, w, h, struct.unpack_from("<" + "d" * CAMERA_NUM_PARAMS[model_id], b, 32)


def read_image_centres(b: bytes) -> Dict[str, np.ndarray]:
    """COLMAP images.bin -> {name: camera centre -R^T t}."""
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
    return int(re.search(r"_(\d{4})_V", name).group(1))


def scene_table(data: Data) -> pd.DataFrame:
    rows = []
    for s in data.scenes():
        split, scene = s.split("/")[1:]
        train = [n for n in data.names if n.startswith(f"{s}/train/images/")]
        test = [line.split(",")[0] for line in data.read(f"{s}/test/test_poses.csv").decode().splitlines()[1:] if line.strip()]
        model_id, w, h, p = read_camera(data.read(f"{s}/train/sparse/0/cameras.bin"))
        tr = np.array(sorted(frame_index(n) for n in train))
        gaps = [int(np.abs(tr - frame_index(t)).min()) for t in test]
        registered = len(read_image_centres(data.read(f"{s}/train/sparse/0/images.bin")))
        circle = fit_vignette(train_photos(data, s), p[1], p[2], w, h)  # the same detection rule as cameras.Lens
        rows.append({"scene": scene, "split": split, "role": SCENE_SPLIT_ROLE.get(scene, ("", "unused"))[1],
                     "train": len(train), "test": len(test), "registered": registered,
                     "test_gt": any(n.startswith(f"{s}/test/images/") for n in data.names),
                     "width": w, "height": h, "f": p[0], "k1": p[3], "vignette": circle is not None,
                     "gap_mean": float(np.mean(gaps)), "gap_max": int(max(gaps)), "gaps": gaps, "vignette_circle": circle})
    return pd.DataFrame(rows)


def middle_train_image(data: Data, scene_prefix: str) -> str:
    train = [n for n in data.names if n.startswith(f"{scene_prefix}/train/images/")]
    return train[len(train) // 2]


def fig_samples(data: Data, table: pd.DataFrame, out: Path) -> None:
    order = ["HCM0204", "hcm0031", "hcm0034", "HCM0181", "HCM0193", "HNI0131", "HNI0265", "HNI0366"]
    fig, axes = plt.subplots(2, 4, figsize=(8, 3.1))
    for ax, scene in zip(axes.ravel(), order):
        r = table[table.scene == scene].iloc[0]
        ax.imshow(data.image(middle_train_image(data, f"phase1/{r.split}/{scene}"), (330, 248)))
        ax.set_title(f"{scene} ({r.role}, $k_1$={r.k1:+.3f})", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_trajectory(data: Data, table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, scene in zip(axes, ["HCM0204", "HNI0131"]):
        split = table[table.scene == scene].split.iloc[0]
        s = f"phase1/{split}/{scene}"
        centres = read_image_centres(data.read(f"{s}/train/sparse/0/images.bin"))
        test = {line.split(",")[0] for line in data.read(f"{s}/test/test_poses.csv").decode().splitlines()[1:] if line.strip()}
        train = {n.split("/")[-1] for n in data.names if n.startswith(f"{s}/train/images/")}
        names = sorted(centres, key=frame_index)
        c = np.stack([centres[n] for n in names])
        c0 = c - c.mean(0)
        xy = c0 @ np.linalg.svd(c0, full_matrices=False)[2][:2].T  # top view = 2 main directions of the flight
        ax.plot(xy[:, 0], xy[:, 1], color="0.85", lw=0.5, zorder=0)
        for group, style in ((train, dict(s=4, c="tab:blue", label="train")), (test, dict(s=12, c="tab:red", marker="x", label="test pose")),
                             (set(centres) - train - test, dict(s=4, c="0.6", label="registered, not released"))):
            mask = np.array([n in group for n in names])
            ax.scatter(*xy[mask].T, **{**style, "label": f"{style['label']} ({mask.sum()})"})
        ax.set_title(f"{scene}: camera centres (flight order in grey)")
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
    fig, ax = plt.subplots(figsize=(4, 2.4))
    ax.bar(values, counts, color="tab:red")
    ax.set_xlabel("frame-index distance from a test frame to the nearest train frame")
    ax.set_ylabel(f"test frames (all {len(table)} scenes)")
    ax.set_xticks(values)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def displacement_px(f: float, cx: float, cy: float, k1: float, w: int, h: int) -> np.ndarray:
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = (u - cx) / f, (v - cy) / f
    r2 = x * x + y * y
    return f * np.sqrt(x * x + y * y) * np.abs(k1 * r2)


def fig_distortion(table: pd.DataFrame, out: Path) -> Dict[str, float]:
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
    stats = {}
    for ax, scene in zip(axes, ["HCM0204", "HNI0131"]):
        r = table[table.scene == scene].iloc[0]
        d = displacement_px(r.f, r.width / 2, r.height / 2, r.k1, r.width, r.height)
        stats[scene] = float(d.max())
        im = ax.imshow(d, cmap="magma")
        ax.contour(d, levels=[1, 5, 20, 50] if d.max() > 20 else [0.5, 1, 2, 4], colors="w", linewidths=0.6)
        ax.set_title(f"{scene}: $k_1$={r.k1:+.4f}, max {d.max():.1f} px")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.035, label="|distorted - pinhole| [px]")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return stats


def scene_dir(data: Data, prefix: str, tmp: Path) -> Path:
    """Materialise <prefix>/train/sparse/0/cameras.bin as a folder for code that takes a path."""
    root = tmp / prefix.split("/")[-1]
    (root / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    (root / "sparse" / "0" / "cameras.bin").write_bytes(data.read(f"{prefix}/train/sparse/0/cameras.bin"))
    return root


def train_photos(data: Data, prefix: str) -> List[io.BytesIO]:
    return [io.BytesIO(data.read(n)) for n in data.names if n.startswith(f"{prefix}/train/images/")]


def fig_vignette(data: Data, table: pd.DataFrame, out: Path) -> Dict[str, float]:
    r = table[table.scene == "HNI0131"].iloc[0]
    ox, oy, radius, soft = r.vignette_circle
    photos = train_photos(data, f"phase1/{r.split}/HNI0131")
    mean = np.mean([np.asarray(Image.open(q).convert("L").reduce(4), dtype=np.float32) for q in photos], axis=0)
    photo = Image.open(photos[len(photos) // 2]).convert("RGB")
    w, h = int(r.width), int(r.height)
    zoom = (0, 0, 64, 48)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.2))
    axes[0].imshow(photo)
    axes[0].add_patch(plt.Rectangle(zoom[:2], zoom[2], zoom[3], fill=False, ec="yellow", lw=1))
    axes[0].set_title("HNI0131 training photo")
    axes[1].imshow(photo.crop(zoom), interpolation="nearest")
    axes[1].set_title(f"top-left corner ({zoom[2]}x{zoom[3]} px)")
    axes[2].imshow(mean, cmap="gray", extent=(0, w, h, 0))
    t = np.linspace(0, 2 * np.pi, 400)
    axes[2].plot(ox + radius * np.cos(t), oy + radius * np.sin(t), "r-", lw=1)
    axes[2].set_xlim(0, w)
    axes[2].set_ylim(h, 0)
    axes[2].set_title(f"mean of {len(photos)} photos + fitted circle\nR={radius:.0f} px, softness {soft:.1f} px", fontsize=7)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"ox_minus_cx": ox - w / 2, "oy_minus_cy": oy - h / 2, "radius_px": radius, "softness_px": soft, "photos": len(photos)}


def fig_lens_canvas(data: Data, tmp: Path, out: Path) -> Dict[str, int]:
    lens = Lens.from_scene(scene_dir(data, "phase1/private_set1/HNI0131", tmp), device="cpu", vignette=False)
    g = lens.grid[0].numpy()
    sx = (g[..., 0] + 1) / 2 * (lens.width + 2 * lens.pad_x - 1) - lens.pad_x
    sy = (g[..., 1] + 1) / 2 * (lens.height + 2 * lens.pad_y - 1) - lens.pad_y
    border = np.concatenate([np.stack([sx[0], sy[0]], 1), np.stack([sx[:, -1], sy[:, -1]], 1),
                             np.stack([sx[-1, ::-1], sy[-1, ::-1]], 1), np.stack([sx[::-1, 0], sy[::-1, 0]], 1)])
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    W, H, px, py = lens.width, lens.height, lens.pad_x, lens.pad_y
    ax.add_patch(plt.Rectangle((-px, -py), W + 2 * px, H + 2 * py, fill=False, ec="tab:green", lw=1.2, label=f"rendered canvas (+{px}/{py} px)"))
    ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec="0.4", ls="--", lw=1, label="pinhole frame"))
    ax.plot(border[:, 0], border[:, 1], c="tab:red", lw=1.2, label="what the real photo sees")
    ax.set_xlim(-px - 40, W + px + 40)
    ax.set_ylim(H + py + 40, -py - 40)
    ax.set_aspect("equal")
    ax.set_title(f"HNI0131 ($k_1$=-0.115): barrel distortion sees beyond the pinhole frame")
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


def fig_resampling(data: Data, out: Path, n_images: int = 12) -> Dict[str, float]:
    """Undistort train photos of HCM0204 to the same-intrinsics pinhole camera with bilinear (what COLMAP's
    undistorter does) and Lanczos-4, and compare their power spectra with the original photo's."""
    prefix = "phase1/public_set/HCM0204"
    raw_cam = read_camera(data.read(f"{prefix}/train/sparse/0/cameras.bin"))
    _, w, h, p = raw_cam
    mx, my = undistort_maps(raw_cam, (1, w, h, (p[0], p[0], p[1], p[2])))
    train = [n for n in data.names if n.startswith(f"{prefix}/train/images/")]
    bins = np.linspace(0, 0.5, 26)
    acc = {"raw": 0.0, "bilinear": 0.0, "lanczos": 0.0}
    for n in train[:: max(1, len(train) // n_images)][:n_images]:
        raw = np.asarray(data.image(n))
        for key, img in (("raw", raw), ("bilinear", cv2.remap(raw, mx, my, cv2.INTER_LINEAR)), ("lanczos", cv2.remap(raw, mx, my, cv2.INTER_LANCZOS4))):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)[40:-40, 40:-40]  # skip the border band
            acc[key] = acc[key] + radial_power(gray, bins)
            if key == "raw":
                example = n
    centres = (bins[:-1] + bins[1:]) / 2
    raw = np.asarray(data.image(example))
    crops = {"original photo": raw, "bilinear (COLMAP)": cv2.remap(raw, mx, my, cv2.INTER_LINEAR), "Lanczos-4": cv2.remap(raw, mx, my, cv2.INTER_LANCZOS4)}
    fig = plt.figure(figsize=(8, 2.6))
    for i, (title, img) in enumerate(crops.items()):
        ax = fig.add_subplot(1, 4, i + 1)
        ax.imshow(img[h // 2 - 30 : h // 2 + 30, w // 2 - 40 : w // 2 + 40], interpolation="nearest")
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
    lines = [r"\begin{tabular}{llcrrrcccc}", r"\toprule",
             r"Scene & Split & Role & \#train & \#test & \#reg. & Test GT & $k_1$ & Vign. & Gap (mean/max) \\", r"\midrule"]
    for _, r in table.sort_values(["split", "scene"], ascending=[False, True]).iterrows():
        lines.append(" & ".join([r.scene, r.split.replace("_", r"\_"), r.role, str(r.train), str(r.test), str(r.registered),
                                 "yes" if r.test_gt else "no", f"{r.k1:+.4f}", "yes" if r.vignette else "no",
                                 f"{r.gap_mean:.2f} / {r.gap_max}"]) + r" \\")
    lines += [r"\midrule", rf"Total & & & {table.train.sum()} & {table.test.sum()} & {table.registered.sum()} & {table[table.test_gt].test.sum()} & & & \\",
              r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(stats: Dict, out: Path) -> None:
    """Numbers quoted in the paper text, so no figure is typed by hand."""
    pct = lambda v: f"{100 * v:.0f}"  # noqa: E731
    macros = {
        "NumScenes": stats["scenes"], "NumTrain": f"{stats['train_images']:,}", "NumTestPoses": stats["test_poses"],
        "NumTestGT": stats["test_gt_images"], "GapOneShare": pct(stats["test_frames_gap1_share"]),
        "NumUnreleased": stats["unreleased_poses"],
        "MaxDistMild": f"{stats['max_distortion_px']['HCM0204']:.1f}", "MaxDistStrong": f"{stats['max_distortion_px']['HNI0131']:.0f}",
        "VigRadius": f"{stats['vignette_HNI0131']['radius_px']:.0f}", "VigSoft": f"{stats['vignette_HNI0131']['softness_px']:.1f}",
        "PadX": stats["canvas_pad_HNI0131"]["pad_x"], "PadY": stats["canvas_pad_HNI0131"]["pad_y"],
        "HFBilinear": pct(stats["high_freq_power_retained"]["bilinear"]), "HFLanczos": pct(stats["high_freq_power_retained"]["lanczos"]),
        "HFLossBilinear": pct(1 - stats["high_freq_power_retained"]["bilinear"]),
        "VignetteScenes": ", ".join(stats["vignette_scenes"]),
    }
    out.write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "VAI_NVS_DATA.zip", help="competition zip or the folder holding phase1/")
    p.add_argument("--paper", type=Path, default=ROOT / "paper")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args()
    figs, tables = args.paper / "figures", args.paper / "tables"
    for d in (figs, tables, args.results):
        d.mkdir(parents=True, exist_ok=True)

    data = Data(args.data)
    table = scene_table(data)
    table.drop(columns=["gaps", "vignette_circle"]).to_csv(args.results / "dataset.csv", index=False)
    write_dataset_tex(table, tables / "dataset.tex")
    stats: Dict = {"scenes": len(table), "train_images": int(table.train.sum()), "test_poses": int(table.test.sum()),
                   "test_gt_images": int(table[table.test_gt].test.sum()),
                   "test_frames_gap1_share": float(np.mean(np.concatenate(table.gaps.to_numpy()) == 1)),
                   "unreleased_poses": int((table.registered - table.train - table.test).sum()),
                   "vignette_scenes": sorted(table[table.vignette].scene)}
    fig_samples(data, table, figs / "samples.pdf")
    fig_trajectory(data, table, figs / "trajectory.pdf")
    fig_frame_gap(table, figs / "frame_gap.pdf")
    stats["max_distortion_px"] = fig_distortion(table, figs / "distortion.pdf")
    with tempfile.TemporaryDirectory() as tmp:
        stats["vignette_HNI0131"] = fig_vignette(data, table, figs / "vignette.pdf")
        stats["canvas_pad_HNI0131"] = fig_lens_canvas(data, Path(tmp), figs / "lens_canvas.pdf")
    stats["high_freq_power_retained"] = fig_resampling(data, figs / "resampling.pdf")
    (args.results / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_macros(stats, tables / "dataset_macros.tex")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
