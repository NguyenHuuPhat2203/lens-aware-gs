"""Collect every run of an outputs/ tree into results/ (CSV) and paper/ (LaTeX tables, figures).

    python scripts/hf_sync.py pull outputs        # fetch outputs/ from the HF repo (or use any local tree)
    python scripts/aggregate.py --outputs outputs

Per run it reads outputs/<run>/models/<scene>/{train_config.json, train_summary.json, holdout_per_image.csv,
test_per_image.csv}. Run names are <preset>_<N>k_s<seed> (notebook RUN_ID); method = name without the seed.
Scene roles and the statistics follow PROTOCOL.md. Writes:

  results/runs.csv, results/per_image.csv          everything collected (commit these)
  results/main_<role>.csv, results/paired_<role>.csv
  paper/tables/{main_test,main_distorted,paired_test,paired_distorted,dev_runs}.tex
  paper/figures/radial_<role>.pdf, paper/figures/qualitative_<scene>.pdf
A table or figure whose data does not exist yet is simply not written (the paper shows "pending").
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vai_nvs.metrics import RADIAL_EDGES  # noqa: E402
from vai_nvs.scenes import SCENE_SPLIT_ROLE  # noqa: E402

METRICS = ["psnr", "ssim", "lpips", "score"]
HIGHER_BETTER = {"psnr": True, "ssim": True, "lpips": False, "score": True}
N_BANDS = len(RADIAL_EDGES) + 1
REFERENCE = "baseline"
# preset -> label in tables (PROTOCOL.md ids); unknown presets keep their name
LABELS = {
    "baseline": "B0 COLMAP undist.",
    "undist_bilinear": "B1 OpenCV bilinear",
    "undist_lanczos": "B2 OpenCV Lanczos",
    "raw_pinhole": "B3 raw as pinhole",
    "lens": "Ours (lens)",
    "lens_novig": "A1 no vignette",
    "lens_nopad": "A2 no pad",
    "lens_bilinear": "A3 bilinear warp",
}
ORDER = list(LABELS)
SPLIT_OF_ROLE = {"test": "test", "distorted": "test"}  # DL3DV: both mild (test) and strong (distorted) have real test GT


def preset_of(method: str) -> str:
    return re.sub(r"_\d+k$", "", method)


def budget(method: str) -> str:
    """'_7k' / '_30k' ('' for legacy run names)."""
    return method[len(preset_of(method)):]


def label(method: str) -> str:
    preset = preset_of(method)
    return LABELS.get(preset, preset) + (f" ({budget(method).strip('_')})" if budget(method) not in ("", "_7k") else "")


def sort_key(method: str):
    preset = preset_of(method)
    return (ORDER.index(preset) if preset in ORDER else len(ORDER), method)


def short_config(cfg: Dict) -> str:
    """Non-default training knobs of a run, e.g. 'lens, grad=0.00015' (legacy run names are ambiguous)."""
    from vai_nvs.train import TrainConfig

    skip = {"iterations", "seed", "holdout_blocks", "holdout_block_len", "lpips_from_iter", "max_gaussians"}
    abbr = {"lens_distortion": "lens", "densify_grad_threshold": "grad", "densify_until_iter": "until", "depths": "depth",
            "train_test_exp": "exp", "lambda_lpips": "lpips"}
    defaults = TrainConfig().__dict__
    parts = []
    for k, v in cfg.items():
        if k in skip or k not in defaults or v == defaults[k]:
            continue
        name = abbr.get(k, k)
        parts.append(name if v is True else f"{name}={v:g}" if isinstance(v, (int, float)) else f"{name}={v}")
    return ", ".join(parts) or "upstream defaults"


def collect(outputs: Path):
    runs, images = [], []
    for summary_path in sorted(outputs.glob("*/models/*/train_summary.json")):
        model = summary_path.parent
        run, scene = model.parent.parent.name, model.name
        cfg = json.loads((model / "train_config.json").read_text(encoding="utf-8"))
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        method = re.sub(r"_s\d+$", "", run)
        role = SCENE_SPLIT_ROLE.get(scene, ("", "other"))[1]
        h = s.get("holdout") or {}
        runs.append({
            "run": run, "method": method, "config": short_config(cfg), "scene": scene, "role": role, "seed": cfg["seed"], "iterations": cfg["iterations"],
            "max_gaussians": cfg["max_gaussians"], "gaussians": s["gaussians"], "train_min": s["train_time_s"] / 60,
            "vram_gb": s["peak_vram_gb"], "gpu": s.get("env", {}).get("gpu", ""), "holdout_n": h.get("n", 0),
            "holdout_domain": h.get("domain", "undist") if h else "",
            **{f"holdout_{k}": h.get(k, np.nan) for k in METRICS},
        })
        for split in ("holdout", "test"):
            f = model / f"{split}_per_image.csv"
            if f.is_file():
                d = pd.read_csv(f)
                d.insert(0, "split", split)
                images.append(d.assign(run=run, method=method, scene=scene, role=role, seed=cfg["seed"]))
    return pd.DataFrame(runs), (pd.concat(images, ignore_index=True) if images else pd.DataFrame())


def main_table(per_image: pd.DataFrame, runs: pd.DataFrame, role: str) -> Optional[pd.DataFrame]:
    """Per method: metrics averaged over images -> scenes -> mean/std over seeds; efficiency means."""
    d = per_image[(per_image.role == role) & (per_image.split == SPLIT_OF_ROLE[role])]
    if d.empty:
        return None
    d = d.replace([np.inf], np.nan)
    per_scene = d.groupby(["method", "seed", "scene"])[METRICS].mean()
    per_seed = per_scene.groupby(["method", "seed"]).mean()
    out = per_seed.groupby("method").agg(["mean", "std"])
    out.columns = [f"{m}_{a}" for m, a in out.columns]
    out["scenes"] = per_scene.reset_index().groupby("method").scene.nunique()
    out["seeds"] = per_seed.reset_index().groupby("method").seed.nunique()
    out["images"] = d.groupby("method").size()
    eff = runs[runs.role == role].groupby("method")[["gaussians", "train_min", "vram_gb"]].mean()
    out = out.join(eff)
    return out.loc[sorted(out.index, key=sort_key)]


def paired_table(per_image: pd.DataFrame, role: str, n_boot: int = 10_000, seed: int = 0) -> Optional[pd.DataFrame]:
    """Each method vs REFERENCE on the same (scene, seed, image): win rate on LPIPS, mean dLPIPS with a
    95% bootstrap CI over images, mean dPSNR, and dLPIPS per radial band."""
    d = per_image[(per_image.role == role) & (per_image.split == SPLIT_OF_ROLE[role])]
    refs = [m for m in d.method.unique() if preset_of(m) == REFERENCE]
    if d.empty or not refs:
        return None
    rng = np.random.default_rng(seed)
    cols = ["lpips", "psnr"] + [f"lpips_b{b}" for b in range(N_BANDS)]
    key = ["scene", "seed", "image"]
    rows = []
    for ref in refs:
        base = d[d.method == ref].set_index(key)[cols]
        for method in sorted(set(d.method) - {ref}, key=sort_key):
            if preset_of(method) == REFERENCE or budget(method) != budget(ref):
                continue  # compare within the same iteration budget
            pair = d[d.method == method].set_index(key)[cols].join(base.add_suffix("_ref"), how="inner").replace([np.inf], np.nan)
            if pair.empty:
                continue
            delta = (pair["lpips"] - pair["lpips_ref"]).to_numpy()
            boots = delta[rng.integers(0, len(delta), (n_boot, len(delta)))].mean(axis=1)
            rows.append({
                "method": method, "reference": ref, "images": len(delta), "win_rate": float((delta < 0).mean()),
                "d_lpips": float(delta.mean()), "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5)),
                "d_psnr": float((pair["psnr"] - pair["psnr_ref"]).mean()),
                **{f"d_lpips_b{b}": float((pair[f"lpips_b{b}"] - pair[f"lpips_b{b}_ref"]).mean()) for b in range(N_BANDS)},
            })
    return pd.DataFrame(rows).set_index("method") if rows else None


def fmt(mean: float, std: float, digits: int, bold: bool) -> str:
    s = f"{mean:.{digits}f}" + (rf"\,$\pm$\,{std:.{digits}f}" if np.isfinite(std) else "")
    return rf"\textbf{{{s}}}" if bold else s


def write_main_tex(t: pd.DataFrame, path: Path) -> None:
    digits = {"psnr": 2, "ssim": 4, "lpips": 4, "score": 4}
    best = {m: (t[f"{m}_mean"].idxmax() if HIGHER_BETTER[m] else t[f"{m}_mean"].idxmin()) for m in METRICS}
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r"Method & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & Score$\uparrow$ & \#G (M) & Train (min) & Seeds \\",
             r"\midrule"]
    for method, r in t.iterrows():
        cells = [fmt(r[f"{m}_mean"], r[f"{m}_std"], digits[m], method == best[m]) for m in METRICS]
        lines.append(" & ".join([label(method)] + cells + [f"{r.gaussians / 1e6:.2f}", f"{r.train_min:.0f}", f"{int(r.seeds)}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paired_tex(t: pd.DataFrame, path: Path) -> None:
    bands = " & ".join(f"b{b}" for b in range(N_BANDS))
    lines = [r"\begin{tabular}{lcccc" + "c" * N_BANDS + "}", r"\toprule",
             r"Method & Win rate & $\Delta$LPIPS [95\% CI] & $\Delta$PSNR & \#img & " + bands + r" \\",
             r"\midrule"]
    for method, r in t.iterrows():
        cells = [f"{100 * r.win_rate:.0f}\\%", f"{r.d_lpips:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]", f"{r.d_psnr:+.2f}", f"{int(r.images)}"]
        cells += [f"{r[f'd_lpips_b{b}']:+.3f}" for b in range(N_BANDS)]
        lines.append(" & ".join([label(method)] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dev_tex(runs: pd.DataFrame, path: Path) -> None:
    """Development runs (dev scenes, held-out metrics as recorded, with the image domain they were scored in)."""
    d = runs[(runs.role == "dev") & (runs.holdout_n > 0)].sort_values(["scene", "holdout_domain", "iterations", "holdout_lpips"])
    if d.empty:
        return
    lines = [r"\begin{tabular}{llrlccccr}", r"\toprule",
             r"Scene & Configuration & Iter. & Domain & PSNR & SSIM & LPIPS & Score & \#G (M) \\", r"\midrule"]
    for _, r in d.iterrows():
        lines.append(" & ".join([r.scene, r.config.replace("_", r"\_"), f"{r.iterations // 1000}k", r.holdout_domain,
                                 f"{r.holdout_psnr:.2f}", f"{r.holdout_ssim:.4f}", f"{r.holdout_lpips:.4f}", f"{r.holdout_score:.4f}",
                                 f"{r.gaussians / 1e6:.2f}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def radial_figure(per_image: pd.DataFrame, role: str, path: Path) -> bool:
    d = per_image[(per_image.role == role) & (per_image.split == SPLIT_OF_ROLE[role])]
    if d.empty:
        return False
    edges = (0.0,) + RADIAL_EDGES + (1.0,)
    centres = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for method in sorted(d.method.unique(), key=sort_key):
        m = d[d.method == method].replace([np.inf], np.nan)
        axes[0].plot(centres, [m[f"lpips_b{b}"].mean() for b in range(N_BANDS)], marker="o", label=label(method))
        axes[1].plot(centres, [m[f"psnr_b{b}"].mean() for b in range(N_BANDS)], marker="o")
    for ax, name in zip(axes, ("LPIPS (lower is better)", "PSNR [dB] (higher is better)")):
        ax.set_xlabel("radius / half-diagonal")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def qualitative_figure(outputs: Path, per_image: pd.DataFrame, scene: str, method: str, ref: str, gt_dir: Path, path: Path) -> bool:
    """Rule-based picks (no cherry-picking): the images with the median and the largest LPIPS gain of
    method over ref (seed 0), plus the one where method loses most; centre and corner crops."""
    d = per_image[(per_image.scene == scene) & (per_image.split == "test") & (per_image.seed == 0)]
    a, b = d[d.method == method].set_index("image").lpips, d[d.method == ref].set_index("image").lpips
    delta = (a - b).dropna().sort_values()
    if delta.empty or not gt_dir.is_dir():
        print(f"qualitative {scene}: skipped ({'no paired images' if delta.empty else f'no GT images in {gt_dir}'})")
        return False
    picks = {"largest gain": delta.index[0], "median": delta.index[len(delta) // 2], "worst": delta.index[-1]}
    run_of = {m: d[d.method == m].run.iloc[0] for m in (method, ref)}
    fig, axes = plt.subplots(len(picks), 6, figsize=(12, 2.1 * len(picks)))
    for row, (what, name) in enumerate(picks.items()):
        imgs = {"GT": Image.open(gt_dir / name), label(ref): Image.open(outputs / run_of[ref] / "renders" / scene / name),
                label(method): Image.open(outputs / run_of[method] / "renders" / scene / name)}
        w, h = imgs["GT"].size
        crops = {"centre": (w // 2 - 96, h // 2 - 64, w // 2 + 96, h // 2 + 64), "corner": (16, 16, 208, 144)}
        col = 0
        for where, box in crops.items():
            for title, im in imgs.items():
                ax = axes[row, col]
                ax.imshow(im.crop(box))
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"{title}\n({where})", fontsize=7)
                col += 1
        axes[row, 0].set_ylabel(f"{what}\nΔLPIPS {delta[name]:+.3f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    p.add_argument("--data_root", type=Path, default=ROOT / "data", help="for GT images of the qualitative figure")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--paper", type=Path, default=ROOT / "paper")
    args = p.parse_args()
    for d in (args.results, args.paper / "tables", args.paper / "figures"):
        d.mkdir(parents=True, exist_ok=True)

    runs, per_image = collect(args.outputs)
    if runs.empty:
        raise SystemExit(f"no finished runs (train_summary.json) under {args.outputs}")
    runs.to_csv(args.results / "runs.csv", index=False)
    if not per_image.empty:
        per_image.to_csv(args.results / "per_image.csv", index=False)
    print(f"{len(runs)} run x scene, {len(per_image)} image rows")
    write_dev_tex(runs, args.paper / "tables" / "dev_runs.tex")
    if per_image.empty:
        return

    for role in SPLIT_OF_ROLE:
        t = main_table(per_image, runs, role)
        if t is not None:
            t.to_csv(args.results / f"main_{role}.csv")
            write_main_tex(t, args.paper / "tables" / f"main_{role}.tex")
            print(f"\n== {role} ==\n{t[[f'{m}_mean' for m in METRICS] + ['scenes', 'seeds', 'gaussians']].round(4)}")
        pt = paired_table(per_image, role)
        if pt is not None:
            pt.to_csv(args.results / f"paired_{role}.csv")
            write_paired_tex(pt, args.paper / "tables" / f"paired_{role}.tex")
            print(pt[["win_rate", "d_lpips", "ci_lo", "ci_hi", "d_psnr"]].round(4))
        radial_figure(per_image, role, args.paper / "figures" / f"radial_{role}.pdf")

    scored = per_image[per_image.role.isin(("test", "distorted")) & (per_image.split == "test")]
    for scene in sorted(scored.scene.unique()):
        methods = set(scored[scored.scene == scene].method)
        split = SCENE_SPLIT_ROLE[scene][0]
        if {"lens_7k", "baseline_7k"} <= methods:
            qualitative_figure(args.outputs, per_image, scene, "lens_7k", "baseline_7k",
                               args.data_root / split / scene / "test" / "images", args.paper / "figures" / f"qualitative_{scene}.pdf")


if __name__ == "__main__":
    main()
