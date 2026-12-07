# Experimental protocol

Locked on **2026-12-07** on the public **DL3DV/DL3DV-Benchmark** dataset (960x540 raw `nerfstudio/images_4` + distorted `OPENCV` COLMAP poses, 1/8 novel-view test split). Scene roles are mirrored in `vai_nvs/scenes.py` (`DL3DV_SCENES`, `SCENE_SPLIT_ROLE`, `HOLDOUT_BY_ROLE`).

## Research question and hypotheses

**RQ.** The standard 3DGS recipe first undistorts every photo with COLMAP (bilinear resampling) and then trains a pinhole model. Is it better to train directly on the raw distorted photos through a differentiable camera model?

| ID | Hypothesis | Test |
|---|---|---|
| H1 | With the same iterations and Gaussian budget, *Ours* (`lens`) achieves lower LPIPS than *B0* (`baseline`) on novel views | `test` (mild) and `distorted` (strong) test GT |
| H2 | The gain is not only due to bilinear blur: *Ours* also beats undistortion with Lanczos (*B2*) | Same scenes |
| H3 | Modelling distortion matters beyond avoiding resampling: *Ours* beats raw-as-pinhole (*B3*), most strongly on `distorted` scenes | Same scenes |
| H4 | The gain concentrates towards the image border (radial bands b2-b3) | `lpips_b*`, `psnr_b*` per image |
| H5 | Both canvas padding and bicubic resampling contribute to the operator | Ablations A2, A3 on `distorted` scenes |

## Scenes (selected a priori by optical distortion regime)

All 6 scenes come from `DL3DV/DL3DV-Benchmark` (`OPENCV` camera model, 960x540 raw images, every 8th registered frame held out as test GT):

| Role | Scene ID | Total / Test frames | $k_1, k_2$ | Corner shift @960x540 | Evaluation |
|---|---|---:|---|---:|---|
| `dev` | `06da79666629` | 318 / 40 | $-0.0249, -0.0219$ | 16.7 px | Pipeline sanity checks |
| `test` (mild) | `6e11e7f4fea3` | 319 / 40 | $-0.0039, +0.0024$ | 1.9 px | Final test GT (1/8 split), `holdout_blocks=0` |
| `test` (mild) | `565553aa894b` | 364 / 46 | $+0.0033, -0.0001$ | 3.3 px | Final test GT (1/8 split), `holdout_blocks=0` |
| `distorted` | `ec1e44d4dc0f` | 344 / 43 | $-0.0653, +0.0320$ | 17.7 px | Final test GT (1/8 split), `holdout_blocks=0` |
| `distorted` | `7a9f97660be8` | 315 / 40 | $-0.0293, -0.0108$ | 17.0 px | Final test GT (1/8 split), `holdout_blocks=0` |
| `distorted` | `484c0aca40c1` | 318 / 40 | $+0.0322, -0.0286$ | 19.0 px | Final test GT (1/8 split), `holdout_blocks=0` |

## Methods

Common to all methods:
- 7 000 iterations, upstream 3DGS defaults (`densify_grad_threshold=2e-4`, `densify_until_iter=15000`).
- `max_gaussians = 2 500 000` (equal Gaussian budget).
- `data_device = cuda` on Kaggle 2x T4 (caches 960x540 train views in VRAM, staying well under 75% of 15 GB per T4).
- All methods evaluated through the full `OPENCV` lens operator against the raw test GT images (`vai_nvs/metrics.py`).

| ID | Preset | Description |
|---|---|---|
| B0 | `baseline` | COLMAP `image_undistorter` (bilinear) + pinhole 3DGS |
| B1 | `undist_bilinear` | Same pinhole model, re-resampled with OpenCV bilinear |
| B2 | `undist_lanczos` | Same pinhole model, re-resampled with OpenCV Lanczos-4 |
| B3 | `raw_pinhole` | Raw photos trained as pinhole ($k_1=k_2=p_1=p_2=0$) |
| **Ours** | `lens` | Raw photos through differentiable `OPENCV` lens operator (padded canvas + bicubic warp) |
| A2 | `lens_nopad` | Ours without canvas padding |
| A3 | `lens_bilinear` | Ours with bilinear `grid_sample` |

*(Note: DL3DV-Benchmark cameras have no mechanical corner vignetting, so `fit_vignette` returns `None` and the A1 no-vignette ablation is not applicable.)*

## Runs (51 runs total; ~4.5h wall-clock on Kaggle 2x T4)

| Block | Methods | Scenes | Seeds | Runs |
|---|---|---|---|---:|
| P1 | B0, Ours | 2 `test` + 3 `distorted` | 0 | 10 |
| P2 | B0, Ours | 2 `test` + 3 `distorted` | 1, 2 | 20 |
| P3 | B1, B2, B3 | 2 `test` + 3 `distorted` | 0 | 15 |
| P4 | A2, A3 | 3 `distorted` | 0 | 6 |

Run name (`RUN_ID`) = `<preset>_<iterations/1000>k_s<seed>`.

## Metrics and statistics

- **Primary metric: LPIPS (AlexNet, lower is better).**
- Secondary metrics: PSNR, SSIM, composite score, radial-band PSNR/LPIPS (edges at 0.25, 0.5, 0.75 of half-diagonal), Gaussian count, training time, peak VRAM, GPU model.
- Aggregation: per-image -> per-scene -> mean +/- std over seeds; paired win rate, mean dLPIPS with 95% bootstrap CI (10 000 resamples), and per-band dLPIPS vs B0.

## Leakage

- `prepare_dl3dv.py` moves every 8th registered image to `test/images/` before training.
- `preprocess_colmap.py` strips all test poses from `images.bin` and removes 3D points left with fewer than 2 train observations.
- The original DL3DV COLMAP bundle adjustment included all frames when estimating intrinsics/poses; this affects all methods equally and is reported in Limitations.
