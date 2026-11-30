# Lens-Aware Gaussian Splatting for Drone Novel View Synthesis

Course project for **CO3133 – Deep Learning and Applications**, built on the VAR 2026 Novel View Synthesis
(NVS) competition data.

**Task.**
- **Input:** about 200–240 drone photos of one urban scene, plus their COLMAP reconstruction (poses,
  intrinsics, sparse points).
- **Output:** photos rendered at unseen camera poses (`test_poses.csv`).
- **Evaluation:** rendered photos are compared against the real held-out photos with PSNR, SSIM and LPIPS.

**Idea.** The standard 3D Gaussian Splatting (3DGS) recipe first undistorts every photo with COLMAP. This
resamples each image bilinearly, then trains a pinhole model on the resampled copies. Test photos are scored
in the original, distorted camera. We instead train 3DGS **directly on the original photos** by putting a
differentiable model of the real camera between the rasterizer and the loss:

$$\hat I = V \odot \mathcal{W}_{k}\big(R_{\text{pinhole}}(\mathcal{G};\ \text{padded canvas})\big)$$

| Symbol | Meaning |
|---|---|
| $R_{\text{pinhole}}$ | Unmodified 3DGS rasterizer, rendering onto a canvas padded so that barrel distortion never samples outside it |
| $\mathcal{W}_{k}$ | COLMAP radial distortion $x_d = x_u(1 + k_1 r^2 + k_2 r^4)$, applied as a precomputed bicubic `grid_sample` |
| $V$ | Mechanical vignetting (soft image-circle cut-off), fitted once per scene from photo statistics |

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
  selfcheck.py           CPU-only self-checks of every module
notebooks/VAR_NVS_Train.ipynb   Colab driver: presets, training, scoring
scripts/hf_sync.py       sync code / data / outputs with a private Hugging Face dataset repo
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

The VAR 2026 NVS data is **not included**: it is distributed by the competition organisers and is subject
to their terms. Get `VAI_NVS_DATA.zip` from the organisers and extract it into the repository root. The
expected layout is:

```
phase1/
  public_set/<scene>/      HCM0181 HCM0193 HCM0204 hcm0031 hcm0034   (test GT available)
  private_set1/<scene>/    HCM0249 HCM0254 HCM0276 HCM1439 HNI0131 HNI0265 HNI0366 HNI0437   (no test GT)
    train/images/*.JPG     1320x989 photos (1/4 of the original resolution)
    train/sparse/0/        COLMAP model (cameras.bin, images.bin, points3D.bin), SIMPLE_RADIAL camera
    test/test_poses.csv    image_name, qw..qz, tx..tz (world-to-camera, COLMAP convention), fx, fy, cx, cy, width, height
    test/images/           ground truth, public_set only
```

Note: `images.bin` also contains the poses of the test images and of further frames that were not released
(794 in total, see `results/dataset.csv`). Before training, `preprocess_colmap.py` keeps only the poses of
`train/images` and drops every 3D point left with fewer than two train observations. The intrinsics and the
remaining poses still come from a bundle adjustment that saw the test images; we cannot undo this, and it
applies equally to every method.

## Environment

Training needs an NVIDIA GPU with about 12 GB of free VRAM (developed on a 15 GB Colab **T4**) plus COLMAP. Runtime
and memory from our runs (single scene, `train_summary.json`):

| Setting | Wall-clock time | Peak VRAM |
|---|---|---|
| 7k iterations | 18–34 min | 4.7–11.7 GB |
| 30k iterations, cap of 6M Gaussians | 2.3–4.1 h | 7.5–11.2 GB |

### Option A: Google Colab (used for all reported runs)

The notebook pulls the code and data from a **private Hugging Face dataset repo**, so Colab only needs a
token.

1. Prepare the repo once, from a local machine:
   1. Copy `.env.example` to `.env` and set `HF_TOKEN` (write access) and `HF_REPO`.
   2. Run:
      ```bash
      pip install huggingface_hub
      python scripts/hf_sync.py data    # streams phase1/ out of VAI_NVS_DATA.zip, one commit per scene
      python scripts/hf_sync.py code    # repeat after every change to vai_nvs/
      ```
2. Set up Colab:
   - Add `HF_TOKEN` as a secret (enable notebook access).
   - Switch to a GPU runtime.
   - Open `notebooks/VAR_NVS_Train.ipynb` and set `HF_REPO` in cell 0.
3. Run the notebook:
   - Edit only the configuration block in cell 0 (`RUN_NAME`, `SCENES`, `SEED`, `ITERATIONS`, `OVERRIDES`),
     then run all cells. The held-out split follows the scene's role (`vai_nvs/scenes.py`).
   - Cell 2 clones upstream 3DGS, applies the two patches, builds the CUDA extensions, installs COLMAP, and
     runs the self-checks.
   - Long runs push a resumable checkpoint to the HF `checkpoints` branch every 5k iterations. If the Colab
     session dies, re-run the cells and training continues from the last checkpoint.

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
python scripts/make_figures.py --data VAI_NVS_DATA.zip   # dataset figures + table (zip or extracted folder)
python scripts/hf_sync.py pull outputs                    # fetch all runs from the HF repo
python scripts/aggregate.py --outputs outputs              # results/*.csv, paper/tables, paper/figures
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
| `seed` | 0 | Python / NumPy / PyTorch seed |

Notebook presets (`PRESETS` in cell 0, ids as in `PROTOCOL.md`): `baseline` (B0), `undist_bilinear` (B1),
`undist_lanczos` (B2), `raw_pinhole` (B3), `lens` (ours), `lens_novig` / `lens_nopad` / `lens_bilinear`
(A1–A3). All use `max_gaussians = 2.5M`. `lpips`, `depth`, `exp`, `dense`, `dense_lens` are the earlier
development experiments. A run is stored as `outputs/<preset>_<N>k_s<seed>/`.

Command-line equivalent of one notebook run (test scene, 7k iterations, seed 0):

```bash
python -m vai_nvs.pipeline --gs_repo gaussian-splatting --data_root phase1 --scenes HCM0204 \
  --output_root outputs/lens_7k_s0 --iterations 7000 --max_gaussians 2500000 --seed 0 --lens_distortion
```

The individual stages can also be run on their own:

```bash
python -m vai_nvs.train  --gs_repo gaussian-splatting --source <undistorted dir> --raw_dir phase1/<split>/<scene>/train --model_path <dir> [TrainConfig flags]
python -m vai_nvs.render --gs_repo gaussian-splatting --model_path <dir> --test_poses <csv> --output_dir <dir> --raw_dir phase1/<split>/<scene>/train
python -m vai_nvs.submission validate --submission outputs/<run>/submission.zip --data_root phase1/<split>
python -m vai_nvs.metrics --run_dir outputs/<run> --data_root phase1   # (re-)score test renders -> test_per_image.csv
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

## Report and slides

`paper/main.tex` (Springer LNCS) and `paper/slides.tex` (Beamer). They `\input` the generated tables and
figures; anything not generated yet prints as *pending*. Build with `latexmk -pdf main.tex slides.tex`
inside `paper/`, or upload `paper/` to Overleaf.

## License

Our code is released for research and education. Because it builds on the Inria 3DGS code base, any use
together with it must follow that code's non-commercial license. The competition data keeps the
organisers' terms.
