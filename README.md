# Lens-Aware Gaussian Splatting for Real-World Novel View Synthesis

Course project for **CO3133 – Deep Learning and Applications**, evaluated on 6 stratified scenes of the public
**DL3DV-Benchmark** (`DL3DV/DL3DV-Benchmark`) with `OPENCV` radial/tangential camera distortion.

**Task.**
- **Input:** ~280 raw (still distorted) real-world photos of a scene at `960×540`, plus their COLMAP `OPENCV`
  reconstruction (poses, intrinsics, sparse points).
- **Output:** photos rendered at unseen test camera poses (`test_poses.csv`, standard 1/8 split).
- **Evaluation:** rendered photos are compared against the raw held-out test photos with LPIPS (primary), PSNR
  and SSIM.

**Idea.** The standard 3D Gaussian Splatting (3DGS) recipe first undistorts every photo with COLMAP. This
resamples each image bilinearly, then trains a pinhole model on the resampled copies. Test photos are scored
in the original, distorted camera. We instead train 3DGS **directly on the original photos** by putting a
differentiable model of the real camera between the rasterizer and the loss:

$$\hat I = V \odot \mathcal{W}_{k}\big(R_{\text{pinhole}}(\mathcal{G};\ \text{padded canvas})\big)$$

| Symbol | Meaning |
|---|---|
| $R_{\text{pinhole}}$ | Unmodified 3DGS rasterizer, rendering onto a canvas padded so that barrel distortion never samples outside it |
| $\mathcal{W}_{k}$ | COLMAP `OPENCV` / `SIMPLE_RADIAL` / `RADIAL` distortion, applied as a precomputed bicubic `grid_sample` |
| $V$ | Optional mechanical vignetting (auto-enabled only when dark corners appear in every photo; inactive on DL3DV) |

Training, held-out evaluation and test rendering all use the same operator, so the model is optimised and
scored in the same image domain. The operator is pure PyTorch, so no CUDA code changes.

The research question, hypotheses, scene roles, baselines and statistics are fixed in
[`PROTOCOL.md`](PROTOCOL.md).

## Repository layout

```
vai_nvs/                 our code (importable package)
  cameras.py             Lens operator (distortion warp, canvas padding, vignette fit), render cameras
  train.py               training loop on top of upstream 3DGS modules; TrainConfig = all experiment knobs
  pipeline.py            end-to-end: undistort -> (depth prior) -> train -> render -> score -> validate -> zip
  preprocess_colmap.py   drop test poses from the COLMAP model; undistort for the pinhole baselines
                         (COLMAP bilinear, or OpenCV bilinear / Lanczos with the same camera)
  depth_prior.py         Depth-Anything-V2 inverse-depth prior for the upstream depth loss (ablation)
  render.py              render test_poses.csv through the lens model
  metrics.py             PSNR / SSIM / LPIPS / competition score, per radial band; per-image CSVs
  submission.py          validate and zip a submission
  test_poses.py          CSV schema
  scenes.py              scene discovery; scene roles of the protocol
  status.py              lightweight HF status beacon for Kaggle/Colab runs
  selfcheck.py           CPU-only self-checks of every module
notebooks/DL3DV_Kaggle_Train.ipynb  Kaggle GPU T4 x2 driver: parallel 2-GPU runner, HF auto-resume
notebooks/DL3DV_Colab_Train.ipynb   Google Colab Tesla T4 driver: single-GPU runner, HF auto-resume
notebooks/VAR_NVS_Train.ipynb         Legacy Colab driver
scripts/prepare_dl3dv.py              download + scale + 1/8-split the 6 DL3DV-Benchmark scenes from HF
scripts/hf_sync.py                    sync code / outputs with a private Hugging Face dataset repo
scripts/aggregate.py     all runs -> results/*.csv + paper/tables/*.tex + paper/figures (radial, qualitative)
scripts/make_figures.py  dataset / method figures and the dataset table (reads train data only)
results/                 collected experiment records (CSV/JSON), committed
paper/                   LNCS report (main.tex), slides (slides.tex), refs.bib, generated tables/figures
PROTOCOL.md              experimental protocol, fixed before the final runs
refs.txt                 reading list
```

## Reused components and attribution

| Component | Source | How it is used |
|---|---|---|
| 3D Gaussian Splatting | [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting), commit `54c035f` ([license](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md): non-commercial research use) | Not vendored. Cloned at setup. We import its `Scene`, `GaussianModel`, `render`, losses and argument classes unchanged; `vai_nvs/train.py` re-implements its training loop. |
| Upstream patches | ours | Two one-line patches applied by the notebook: `#include <cstdint>` in `rasterizer_impl.h` (newer gcc/CUDA), and a zero-copy `save_ply` in `scene/gaussian_model.py` (the original allocates several GB of host RAM for a few million Gaussians and gets OOM-killed on Colab). |
| COLMAP | [colmap/colmap](https://github.com/colmap/colmap) | `model_converter`, `image_undistorter` (baseline preprocessing) |
| LPIPS | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | Evaluation (AlexNet); optional loss term (VGG) |
| Depth Anything V2 Small | [HF model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Depth-prior ablation only |
| fused-ssim, diff-gaussian-rasterization, simple-knn | Upstream 3DGS submodules | CUDA extensions, built at setup |

Everything under `vai_nvs/` and `scripts/` is our own code.

## Data

We use 6 stratified scenes from the public **[DL3DV/DL3DV-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark)**
(CVPR 2024; accept the gated terms on Hugging Face once). Download and prepare them with:

```bash
python scripts/prepare_dl3dv.py          # ~2.2 GB total -> data/dl3dv/<scene>/
```

Expected layout per scene (`data/dl3dv/<scene>/`):

```
data/dl3dv/<scene>/        06da79666629 (dev), 6e11e7f4fea3 565553aa894b (mild test),
                           ec1e44d4dc0f 7a9f97660be8 484c0aca40c1 (strong distorted test)
  train/images/*.png       960x540 raw distorted photos (7/8 of registered frames)
  train/sparse/0/          COLMAP model scaled to 960x540 (OPENCV camera)
  test/test_poses.csv      1/8 held-out test poses (COLMAP world-to-camera)
  test/images/*.png        raw held-out ground-truth test photos
```

Before training, `preprocess_colmap.py` strips all test poses from `images.bin` and drops every 3D point left
with fewer than two training observations. The original DL3DV bundle adjustment saw all frames; this affects
every compared method equally and is noted in Limitations.

## Environment

Designed for **Kaggle GPU T4 x2** (15 GB VRAM each, ~4.5 h wall-clock for all 51 runs across both GPUs).

### Option A: Kaggle GPU T4 x2 (recommended)

1. Locally, copy `.env.example` to `.env` (`HF_TOKEN`, `HF_REPO`) and push code:
   ```bash
   python scripts/hf_sync.py code
   ```
2. On Kaggle, open `notebooks/DL3DV_Kaggle_Train.ipynb`:
   - **Settings:** Accelerator = **GPU T4 x2**, Internet = **On**.
   - **Add-ons → Secrets:** add `HF_TOKEN` (Write access to `HF_REPO` + agreed terms on `DL3DV/DL3DV-Benchmark`).
   - Run all cells (`BLOCKS = ['DEV']` first for a ~10 min sanity check, then `['P1', 'P2', 'P3', 'P4']`).
   - Completed `(run_id, scene)` folders are pushed immediately to `HF_REPO`; re-running skips finished runs.

### Option B: local Linux machine

```bash
git clone https://github.com/NguyenHuuPhat2203/lens-aware-gs.git && cd lens-aware-gs
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
git -C gaussian-splatting checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C gaussian-splatting submodule update --init --recursive

python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
for m in diff-gaussian-rasterization simple-knn fused-ssim; do
  pip install --no-build-isolation gaussian-splatting/submodules/$m
done
sudo apt-get install colmap   # or put colmap on PATH and pass --colmap_exe

python -m vai_nvs.selfcheck   # CPU-only, no data needed -> "all self-checks OK"
```

Analysis scripts (local, CPU; `pandas`, `matplotlib`, `opencv-python` from `requirements.txt`):

```bash
python scripts/make_figures.py --data data/dl3dv          # dataset figures + table
python scripts/hf_sync.py pull outputs                    # fetch all runs from the HF repo
python scripts/aggregate.py --outputs outputs --data_root data  # results/*.csv, paper/tables, paper/figures
```

Apply the two upstream patches listed under *Reused components* (see notebook cell 2 for the exact
strings) if your compiler or host RAM needs them.

## Running experiments

Every experiment knob is a field of `TrainConfig` in `vai_nvs/train.py`, and each field is also a CLI flag.
Boolean fields come as `--flag` / `--no-flag`. **The defaults reproduce upstream 3DGS.**

| Field | Default | Meaning |
|---|---|---|
| `iterations` | 30000 | Optimisation steps |
| `lens_distortion` | False | **Our method:** train on raw photos through the `Lens` operator |
| `lens_vignette`, `lens_pad`, `lens_interp`, `lens_ignore_k` | True, True, bicubic, False | Ablations of the operator (need `lens_distortion`): no vignette, no canvas pad, warp interpolation, $k=0$ (raw photos as pinhole) |
| `undistort_interp` | colmap | Pinhole baselines: COLMAP `image_undistorter`, or the same camera re-resampled with OpenCV `bilinear` / `lanczos` |
| `densify_grad_threshold`, `densify_until_iter` | 2e-4, 15000 | Upstream densification knobs |
| `max_gaussians` | 0 | Gaussian budget (dimmest pruned after each densify step); 0 = unlimited |
| `lambda_lpips`, `lpips_from_iter`, `lpips_crop` | 0, 15000, 512 | Perceptual loss term (ablation) |
| `depths` | False | Monocular depth prior (ablation; incompatible with `lens_distortion`) |
| `train_test_exp` | False | Upstream per-image exposure affine (ablation) |
| `lambda_scale` | 0 | Anisotropy penalty (ablation) |
| `holdout_blocks`, `holdout_block_len` | 0, 6 | Hold out train views as a validation set, scored like the test set |
| `data_device` | cpu | `"cuda"` caches 960×540 training views in VRAM (~0.5–1.8 GB) for faster training |
| `seed` | 0 | Python / NumPy / PyTorch seed |

Notebook presets (`PRESETS` in cell 0, ids as in `PROTOCOL.md`): `baseline` (B0), `undist_bilinear` (B1),
`undist_lanczos` (B2), `raw_pinhole` (B3), `lens` (ours), `lens_novig` / `lens_nopad` / `lens_bilinear`
(A1–A3). All use `max_gaussians = 2.5M`. `lpips`, `depth`, `exp`, `dense`, `dense_lens` are the earlier
development experiments. A run is stored as `outputs/<preset>_<N>k_s<seed>/`.

Command-line equivalent of one notebook run (test scene, 7k iterations, seed 0):

```bash
python -m vai_nvs.pipeline --gs_repo gaussian-splatting --data_root data/dl3dv --scenes ec1e44d4dc0f \
  --output_root outputs/lens_7k_s0 --iterations 7000 --max_gaussians 2500000 --data_device cuda --seed 0 --lens_distortion --no_zip
```

The individual stages can also be run on their own:

```bash
python -m vai_nvs.train  --gs_repo gaussian-splatting --source <undistorted dir> --raw_dir data/dl3dv/<scene>/train --model_path <dir> [TrainConfig flags]
python -m vai_nvs.render --gs_repo gaussian-splatting --model_path <dir> --test_poses <csv> --output_dir <dir> --raw_dir data/dl3dv/<scene>/train
python -m vai_nvs.submission validate --submission outputs/<run>/submission.zip --data_root data/dl3dv
python -m vai_nvs.metrics --run_dir outputs/<run> --data_root data   # (re-)score test renders -> test_per_image.csv
```

## Outputs and experiment records

```
outputs/<run>/
  models/<scene>/
    train_config.json     full TrainConfig of the run (incl. seed)
    train_summary.json    written last (exists iff the run finished): #Gaussians, train time, peak VRAM,
                          #train/#held-out views, held-out means (+ "domain" they were scored in), resumed_from,
                          env (GPU, torch, CUDA, Python, gaussian-splatting commit)
    holdout.txt           names of the held-out train views
    holdout_per_image.csv per held-out view: PSNR, SSIM, LPIPS, score, PSNR/LPIPS per radial band
    test_per_image.csv    the same for every test pose (public scenes, written by the pipeline)
    point_cloud/iteration_N/point_cloud.ply   trained model
    cameras.json, exposure.json, input.ply    written by upstream Scene
  renders/<scene>/<image_name>                 test renders (JPEG, quality 95)
  submission.zip
```

`scripts/aggregate.py` collects these files from every run into `results/` and the paper tables. Only
compare held-out rows with the same `domain`: older runs were scored on COLMAP-undistorted images
(`undist`), which inflates their scores relative to `raw` / `raw+vignette`.

## Metrics

`vai_nvs/metrics.py`:
- PSNR.
- SSIM: Gaussian window 11, σ = 1.5, as in Wang et al. 2004 and the 3DGS evaluation.
- LPIPS (AlexNet).
- Competition score: `0.4·(1−LPIPS) + 0.3·SSIM + 0.3·PSNR/50`. The PSNR normaliser of 50 is our
  assumption; the competition did not publish one.
- PSNR and LPIPS per radial band `r = |p − centre| / half-diagonal`, with band edges 0.25 / 0.5 / 0.75. This
  shows where in the frame a method gains or loses.

Held-out views are scored exactly like test views: a lens render compared with the original photo.

## Results (51 runs on DL3DV-Benchmark)

All 51 protocol runs (`7,000` iterations, $N_{\max}=2.5$M, `960×540` raw PNG, Tesla T4) are aggregated in [`results/`](results/).

**Mild distortion (`6e11e7f4fea3`, `565553aa894b`; 86 test photos):**

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Score ↑ | #G (M) | Train (min) | Peak VRAM | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 COLMAP undist. | 27.90 ± 0.02 | 0.8958 ± 0.0008 | 0.1597 ± 0.0005 | 0.7723 ± 0.0004 | 0.43 | 7.7 | 3.31 GB | 3 |
| B1 OpenCV bilinear | 28.53 | 0.9066 | 0.1376 | 0.7881 | 0.50 | 7.7 | 3.42 GB | 1 |
| B2 OpenCV Lanczos | **28.55** | **0.9090** | 0.1266 | **0.7934** | 0.58 | 7.9 | 3.53 GB | 1 |
| B3 raw as pinhole | 28.38 | 0.9061 | **0.1260** | 0.7917 | 0.62 | 8.5 | 1.63 GB | 1 |
| **Ours (lens)** | 28.49 ± 0.08 | 0.9077 ± 0.0009 | 0.1268 ± 0.0004 | 0.7925 ± 0.0008 | 0.57 | 8.7 | **1.55 GB** | 3 |

**Strong distortion (`ec1e44d4dc0f`, `7a9f97660be8`, `484c0aca40c1`; 123 test photos):**

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Score ↑ | #G (M) | Train (min) | Peak VRAM | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 COLMAP undist. | 26.07 ± 0.08 | 0.9030 ± 0.0003 | 0.1587 ± 0.0010 | 0.7639 ± 0.0010 | 0.42 | 7.7 | 3.26 GB | 3 |
| B1 OpenCV bilinear | **28.06** | 0.9120 | 0.1398 | 0.7861 | 0.48 | 7.6 | 3.36 GB | 1 |
| B2 OpenCV Lanczos | 27.94 | **0.9130** | 0.1271 | 0.7907 | 0.54 | 7.8 | 3.47 GB | 1 |
| B3 raw as pinhole | 26.69 | 0.8892 | 0.1542 | 0.7652 | 0.54 | 8.1 | 1.54 GB | 1 |
| **Ours (lens)** | 27.99 ± 0.03 | **0.9130 ± 0.0003** | **0.1265 ± 0.0006** | **0.7912 ± 0.0004** | 0.54 | 8.8 | **1.52 GB** | 3 |
| A2 no pad | 27.57 | 0.9117 | 0.1292 | 0.7872 | 0.54 | 8.1 | 1.51 GB | 1 |
| A3 bilinear warp | 27.99 | 0.9127 | 0.1320 | 0.7890 | 0.52 | 8.3 | 1.51 GB | 1 |

Key findings:
- **H1 (vs B0 COLMAP):** Ours wins on **98–99%** of test images (`ΔLPIPS = -0.0342` mild, `-0.0321` strong; `+0.62 / +1.92 dB` PSNR).
- **H2 (vs B2 Lanczos-4):** High-order lossless undistortion closes nearly the entire perceptual gap (tied within `0.0006` LPIPS), while Ours edges out B2 on barrel scenes with **55% lower peak VRAM** (`1.52` vs `3.47 GB`) and zero duplicated undistorted images on disk.
- **H3–H5:** On strong distortion, Ours beats raw-as-pinhole (B3) on **99.2%** of images (`-0.0270` LPIPS, `+1.25 dB` PSNR, concentrating at corners `b2–b3`); canvas padding adds **`+2.05 dB`** corner PSNR and bicubic warping saves **`-0.0048`** LPIPS over bilinear.

## Report and slides

`paper/main.tex` (Springer LNCS) and `paper/slides.tex` (Beamer) compile to `paper/main.pdf` and `paper/slides.pdf` using the generated tables and figures under `paper/tables/` and `paper/figures/`.

## License

Our code is released for research and education. Because it builds on the Inria 3DGS code base, any use
together with it must follow that code's non-commercial license. The DL3DV-Benchmark data keeps its
research terms of use.
