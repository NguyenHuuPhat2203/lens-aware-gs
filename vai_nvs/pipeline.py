"""End-to-end: undistort -> (depth prior) -> train (vai_nvs.train subprocess) -> render -> score (public GT) -> validate -> zip."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from vai_nvs.depth_prior import make_depth_prior
from vai_nvs.metrics import evaluate_scene, mean_row
from vai_nvs.preprocess_colmap import prepare_train_dir
from vai_nvs.render import render_test_poses
from vai_nvs.scenes import discover_scenes
from vai_nvs import status
from vai_nvs.submission import print_report, validate_submission_dir, zip_submission
from vai_nvs.test_poses import load_test_poses
from vai_nvs.train import CHECKPOINT_SAVED, TrainConfig, add_config_args, config_from_args, config_to_argv

_TAIL_LINES = 60
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def run_streaming(cmd: List[str], on_line: Optional[Callable[[str], None]] = None) -> None:
    """Run cmd printing output live (each line also goes to on_line). Carriage-return progress
    (tqdm, COLMAP loader) keeps only its final state per line; on failure the last lines are
    reprinted so they are not lost when a long log scrolls away (Colab)."""
    tail: List[str] = []
    env = {**os.environ, "PYTHONUNBUFFERED": "1",  # child prints are otherwise lost on SIGKILL
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # densify cat() fragments the pool
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_PACKAGE_ROOT), env.get("PYTHONPATH", "")) if p)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)  # bytes: keep \r
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n").rsplit("\r", 1)[-1]
        if not line.strip():
            continue
        print(line)
        if on_line is not None:
            on_line(line)
        tail.append(line)
        if len(tail) > _TAIL_LINES:
            tail.pop(0)
    if proc.wait() != 0:
        print(f"\n--- last {len(tail)} lines of output (command failed) ---")
        print("\n".join(tail))
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def checkpoint_hook(on_checkpoint: Callable[[Path], None]) -> Callable[[str], None]:
    """run_streaming line hook handing every checkpoint the trainer saves to on_checkpoint (e.g. an
    upload); training keeps running meanwhile. A failing hook only warns: it must not kill the run
    it is there to protect, and the next checkpoint retries."""
    def on_line(line: str) -> None:
        if line.startswith(CHECKPOINT_SAVED):
            try:
                on_checkpoint(Path(line[len(CHECKPOINT_SAVED):]))
            except Exception as e:  # noqa: BLE001
                print(f"warning: checkpoint hook failed, training continues: {e!r}")
    return on_line


def train_command(gs_repo: Path, source_dir: Path, raw_dir: Path, model_path: Path, cfg: TrainConfig,
                  checkpoint_every: int = 0) -> List[str]:
    """argv for `python -m vai_nvs.train` (a subprocess so each scene starts with a clean CUDA context)."""
    return [
        sys.executable, "-m", "vai_nvs.train",
        "--gs_repo", str(gs_repo), "--source", str(source_dir), "--raw_dir", str(raw_dir), "--model_path", str(model_path),
        "--checkpoint_every", str(checkpoint_every), *config_to_argv(cfg),
    ]


def train_scene(gs_repo: Path, source_dir: Path, raw_dir: Path, model_path: Path, cfg: TrainConfig,
                checkpoint_every: int = 0, on_checkpoint: Optional[Callable[[Path], None]] = None) -> Dict:
    """Train one scene (continuing from model_path/checkpoint.pth if present); returns
    train_summary.json (Gaussian count, VRAM, held-out metrics)."""
    model_path.mkdir(parents=True, exist_ok=True)
    run_streaming(train_command(gs_repo, source_dir, raw_dir, model_path, cfg, checkpoint_every),
                  on_line=checkpoint_hook(on_checkpoint) if on_checkpoint else None)
    return json.loads((model_path / "train_summary.json").read_text(encoding="utf-8"))


def run_pipeline(
    gs_repo: Path,
    data_root: Path,
    output_root: Path,
    train_cfg: TrainConfig,
    split: Optional[str] = None,
    scene_ids: Optional[List[str]] = None,
    skip_train: bool = False,
    save_extension: Optional[str] = None,
    make_zip: bool = True,
    colmap_exe: str = "colmap",
    checkpoint_every: int = 0,
    on_checkpoint: Optional[Callable[[Path], None]] = None,
) -> Path:
    """checkpoint_every > 0: each trainer saves output_root/models/<scene>/checkpoint.pth every N iterations
    and hands it to on_checkpoint (e.g. push to remote storage); a later run finding it there continues.
    Scenes with test GT are scored right after rendering -> models/<scene>/test_per_image.csv."""
    scenes = [s for s in discover_scenes(data_root, split) if not scene_ids or s.scene_id in scene_ids]
    if not scenes:
        raise FileNotFoundError(f"No scenes under {data_root} (split={split}, scene_ids={scene_ids})")
    models_root, renders_root = output_root / "models", output_root / "renders"

    for scene in scenes:
        model_path = models_root / scene.scene_id
        status.report("pipeline_start", run=output_root.name, scene=scene.scene_id)
        try:
            if skip_train:
                if not (model_path / "train_config.json").is_file():
                    raise FileNotFoundError(f"Missing trained model for {scene.scene_id}: {model_path}")
            else:
                source_dir = prepare_train_dir(scene.train_dir, colmap_exe=colmap_exe, interp=train_cfg.undistort_interp)
                if train_cfg.depths:
                    make_depth_prior(gs_repo, source_dir)
                summary = train_scene(gs_repo, source_dir, scene.train_dir, model_path, train_cfg, checkpoint_every, on_checkpoint)
                print(f"{scene.scene_id}: {summary}")
            poses = load_test_poses(scene.test_poses_csv)
            render_test_poses(gs_repo, model_path, scene.test_poses_csv, renders_root / scene.scene_id,
                              iteration=-1, save_extension=save_extension,
                              raw_dir=scene.train_dir)
            if scene.test_images_dir and save_extension is None:
                m = mean_row(evaluate_scene(renders_root / scene.scene_id, scene.test_images_dir, [p.image_name for p in poses],
                                            model_path / "test_per_image.csv"))
                print(f"{scene.scene_id} test({len(poses)}): PSNR={m['psnr']:.2f} SSIM={m['ssim']:.4f} LPIPS={m['lpips']:.4f} Score={m['score']:.4f}")
                status.report("pipeline_done", run=output_root.name, scene=scene.scene_id,
                              lpips=round(m["lpips"], 4), psnr=round(m["psnr"], 2))
            else:
                status.report("pipeline_done", run=output_root.name, scene=scene.scene_id)
        except Exception as exc:
            status.report("pipeline_error", run=output_root.name, scene=scene.scene_id, error=repr(exc))
            raise

    pose_map = {s.scene_id: load_test_poses(s.test_poses_csv) for s in scenes}
    print_report(validate_submission_dir(renders_root, pose_map))
    zip_path = output_root / "submission.zip"
    if make_zip:
        zip_submission(renders_root, zip_path, scene_ids=[s.scene_id for s in scenes])
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="VAR NVS batch pipeline")
    parser.add_argument("--gs_repo", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--skip_train", action="store_true", help="reuse models under output_root/models")
    parser.add_argument("--save_extension", type=str, default=None)
    parser.add_argument("--no_zip", action="store_true")
    parser.add_argument("--colmap_exe", type=str, default="colmap")
    parser.add_argument("--checkpoint_every", type=int, default=0, help="resumable model checkpoint every N iterations (0 = off)")
    add_config_args(parser)
    args = parser.parse_args()

    zip_path = run_pipeline(
        gs_repo=args.gs_repo,
        data_root=args.data_root,
        output_root=args.output_root,
        train_cfg=config_from_args(args),
        split=args.split,
        scene_ids=args.scenes,
        skip_train=args.skip_train,
        save_extension=args.save_extension,
        make_zip=not args.no_zip,
        colmap_exe=args.colmap_exe,
        checkpoint_every=args.checkpoint_every,
    )
    print(f"Done. Submission: {zip_path}")


def demo() -> None:
    """Self-check: argv wiring, failure tail of run_streaming, checkpoint hook (no training)."""
    import contextlib
    import io

    cmd = train_command(Path("/gs"), Path("/src"), Path("/raw"), Path("/model"), TrainConfig(iterations=7_000, lens_distortion=True))
    assert cmd[1:3] == ["-m", "vai_nvs.train"] and "--lens_distortion" in cmd and cmd[cmd.index("--iterations") + 1] == "7000"
    assert "--no-train_test_exp" in cmd and cmd[cmd.index("--model_path") + 1] == str(Path("/model"))
    assert cmd[cmd.index("--raw_dir") + 1] == str(Path("/raw")) and cmd[cmd.index("--checkpoint_every") + 1] == "0"

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            run_streaming([sys.executable, "-c", "print('line-A'); raise SystemExit(1)"])
            raised = False
        except subprocess.CalledProcessError:
            raised = True
    assert raised and "line-A" in buf.getvalue() and "command failed" in buf.getvalue()

    got: List[Path] = []
    hook = checkpoint_hook(lambda p: got.append(p) if p.parent.name == "a" else 1 / 0)
    child = "; ".join(f"print({CHECKPOINT_SAVED + p!r})" for p in ("/m/a/checkpoint.pth", "/m/b/checkpoint.pth")) + "; print('after')"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_streaming([sys.executable, "-c", child], on_line=hook)
    assert got == [Path("/m/a/checkpoint.pth")]  # path handed over verbatim
    assert "ZeroDivisionError" in buf.getvalue() and "after" in buf.getvalue()  # failing hook warns, run goes on
    print("pipeline.demo: OK")


if __name__ == "__main__":
    main()
