# Experimental protocol

Fixed on **2026-12-01**, before any run of the final experiment matrix. The scene roles are also in code:
`vai_nvs/scenes.py` (`SCENE_SPLIT_ROLE`, `HOLDOUT_BY_ROLE`). If anything here changes after final
results exist, the change and its reason go into the report.

## Research question and hypotheses

**RQ.** The standard 3DGS recipe first undistorts every photo with COLMAP (bilinear resampling) and then
trains a pinhole model. Is it better to train on the original photos instead, through a differentiable
model of the real camera?

| ID | Hypothesis | Test |
|---|---|---|
| H1 | With the same iterations and the same Gaussian budget, *Ours* (`lens`) has lower LPIPS than *B0* (`baseline`) on novel views | `test` scenes (test GT) and `distorted` scenes (held-out) |
| H2 | The gain is not only due to bilinear blur: *Ours* also beats undistortion with Lanczos (*B2*) | Same scenes |
| H3 | Modelling the distortion matters beyond "do not resample": *Ours* beats raw-as-pinhole (*B3*), most clearly on the `distorted` scenes | Same scenes |
| H4 | The gain concentrates towards the image border (radial bands b2–b3) | `lpips_b*`, `psnr_b*` per image |
| H5 | Each part of the operator contributes: vignette, canvas pad, bicubic warp | Ablations on the `distorted` scenes |

## Scenes

| Role | Scenes | Distortion $k_1$ | Evaluation | `holdout_blocks` × `holdout_block_len` |
|---|---|---|---|---|
| `dev` | HCM0181, HCM0193 | +0.009 / +0.008 | Used during development, including their test GT. Reported as development results only | 4 × 6 |
| `test` | HCM0204, hcm0031, hcm0034 | +0.008 to +0.010 | Public test GT (60 / 50 / 60 images). Scored **once**, with the locked configuration | 0 (all 240/200 train views) |
| `distorted` | HNI0131, HNI0265 | −0.115 (+ vignetting) | No test GT. 24 held-out train frames, chosen as isolated single frames (like the test frames) | 24 × 1 |

The other private scenes are not used.

## Methods

Common to all methods:
- 7 000 iterations, upstream 3DGS defaults (densification threshold 2e-4, until iteration 15 000).
- `max_gaussians = 2 500 000`.
- The same seed set.
- Evaluation through the full camera model (distortion + vignette) against the original photo, with the
  same metric code (`vai_nvs/metrics.py`).

| ID | Notebook preset | What it is |
|---|---|---|
| B0 | `baseline` | COLMAP `image_undistorter` (bilinear), pinhole 3DGS |
| B1 | `undist_bilinear` | Same pinhole model, images re-resampled with OpenCV bilinear (control for the JPEG writer) |
| B2 | `undist_lanczos` | Same, OpenCV Lanczos-4 |
| B3 | `raw_pinhole` | Original photos, camera treated as pinhole ($k = 0$) |
| **Ours** | `lens` | Original photos through the lens operator (padded canvas, radial distortion, bicubic, vignette) |
| A1 | `lens_novig` | Ours without vignette |
| A2 | `lens_nopad` | Ours without the canvas pad |
| A3 | `lens_bilinear` | Ours with a bilinear warp |
| (opt.) | — | 3DGUT (gsplat, `--with_ut --with_eval3d`) on the original photos, if time allows |

## Runs

| Block | Methods | Scenes | Seeds |
|---|---|---|---|
| P1 | B0, Ours | test + distorted | 0 |
| P2 | B0, Ours | test | 1, 2 |
| P3 | B1, B2, B3 | test + HNI0131 | 0 |
| P4 | A1, A2, A3 | HNI0131 (+ HNI0265 if time allows) | 0 |
| P6 (opt.) | B0, Ours, 30 000 iterations, cap 6M | One test scene | 0 |

Run name (`RUN_ID`) = `<preset>_<iterations/1000>k_s<seed>`. A run that crashes is re-run with the same
configuration; it is never dropped.

## Metrics and statistics

- **Primary metric: LPIPS (AlexNet, lower is better).**
- Secondary metrics:
  - PSNR, SSIM (Gaussian window 11, σ = 1.5).
  - Competition score $0.4(1-\text{LPIPS}) + 0.3\,\text{SSIM} + 0.3\,\text{PSNR}/50$. The normaliser 50 is our
    assumption.
  - PSNR and LPIPS per radial band. The band of a pixel is set by $r = |p - c| / \text{half-diagonal}$, with
    edges at 0.25, 0.5 and 0.75.
- Efficiency: number of Gaussians, training time, peak VRAM, GPU (all in `train_summary.json`).
- Aggregation:
  - Mean over the images of a scene, then mean over scenes, then mean ± std over seeds.
  - Paired comparison against B0 on the same images and seeds: win rate (share of images with lower
    LPIPS), mean ΔLPIPS, and its 95% bootstrap CI over images (10 000 resamples). Images within a scene are
    correlated, so this CI is optimistic; per-scene means are reported next to it.

## Leakage

- `preprocess_colmap.py` removes the test poses from `images.bin`, and every 3D point left with fewer than 2
  train observations.
- Test images are never read during training.
- The COLMAP intrinsics and the train poses come from the organisers' bundle adjustment, which included the
  test images. This cannot be undone, affects every method equally, and is listed as a limitation.
