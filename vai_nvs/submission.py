"""Build and validate the submission: <scene_id>/<image_name> for every CSV row."""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image

from vai_nvs.scenes import discover_scenes
from vai_nvs.test_poses import TestPose, load_test_poses

PoseMap = Dict[str, List[TestPose]]


@dataclass
class Issue:
    scene: str
    image_name: str
    message: str


@dataclass
class Report:
    issues: List[Issue] = field(default_factory=list)
    scene_count: int = 0
    image_count: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def add(self, scene: str, image_name: str, message: str) -> None:
        self.issues.append(Issue(scene, image_name, message))


def load_pose_map(data_root: Path | str, scene_ids: Optional[Sequence[str]] = None) -> PoseMap:
    return {
        s.scene_id: load_test_poses(s.test_poses_csv)
        for s in discover_scenes(data_root)
        if not scene_ids or s.scene_id in scene_ids
    }


def validate_submission_dir(submission_dir: Path | str, pose_map: PoseMap) -> Report:
    """Strict: every <scene>/<image_name> must exist with the CSV width x height.
    No extension fallback; the grader keys on image_name."""
    submission_dir = Path(submission_dir)
    report = Report(scene_count=len(pose_map))
    for scene_id, poses in pose_map.items():
        scene_dir = submission_dir / scene_id
        if not scene_dir.is_dir():
            report.add(scene_id, "*", "missing scene directory")
            continue
        for pose in poses:
            report.image_count += 1
            path = scene_dir / pose.image_name
            if not path.is_file():
                report.add(scene_id, pose.image_name, "missing file")
                continue
            try:
                with Image.open(path) as im:
                    if im.size != (pose.width, pose.height):
                        report.add(scene_id, pose.image_name, f"size {im.size}, expected {(pose.width, pose.height)}")
            except Exception as exc:
                report.add(scene_id, pose.image_name, f"cannot open image: {exc}")
    if submission_dir.is_dir():
        for child in submission_dir.iterdir():
            if child.is_dir() and child.name not in pose_map:
                report.add(child.name, "*", "unexpected extra scene")
    return report


def validate_submission(submission: Path | str, pose_map: PoseMap) -> Report:
    """submission: directory or .zip (zip is extracted to a temp dir and validated as a directory)."""
    submission = Path(submission)
    if submission.suffix.lower() != ".zip":
        return validate_submission_dir(submission, pose_map)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(submission) as zf:
            zf.extractall(tmp)
        return validate_submission_dir(tmp, pose_map)


def zip_submission(renders_root: Path | str, output_zip: Path | str, scene_ids: Optional[Sequence[str]] = None) -> Path:
    renders_root, output_zip = Path(renders_root), Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for scene_dir in sorted(p for p in renders_root.iterdir() if p.is_dir()):
            if scene_ids and scene_dir.name not in scene_ids:
                continue
            for img in sorted(scene_dir.iterdir()):
                if img.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    zf.write(img, arcname=f"{scene_dir.name}/{img.name}")
    return output_zip


def print_report(report: Report, limit: int = 20) -> None:
    print(f"OK={report.ok} scenes={report.scene_count} images={report.image_count}")
    for issue in report.issues[:limit]:
        print(f"  [{issue.scene}] {issue.image_name}: {issue.message}")
    if len(report.issues) > limit:
        print(f"  ... +{len(report.issues) - limit} more")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or zip a VAR NVS submission")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate")
    p_val.add_argument("--submission", type=Path, required=True, help="directory or .zip")
    p_val.add_argument("--data_root", type=Path, required=True)
    p_val.add_argument("--scenes", nargs="*", default=None)
    p_zip = sub.add_parser("zip")
    p_zip.add_argument("--renders_root", type=Path, required=True)
    p_zip.add_argument("--output", type=Path, required=True)
    p_zip.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()

    if args.cmd == "validate":
        report = validate_submission(args.submission, load_pose_map(args.data_root, args.scenes))
        print_report(report)
        raise SystemExit(0 if report.ok else 1)
    else:
        print(f"Wrote {zip_submission(args.renders_root, args.output, args.scenes)}")


def demo() -> None:
    """Self-check: validator catches missing file, wrong size, extra scene; zip round-trips."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "S1").mkdir()
        (root / "extra").mkdir()
        Image.new("RGB", (4, 3)).save(root / "S1" / "ok.png")
        Image.new("RGB", (5, 3)).save(root / "S1" / "bad.png")
        mk = lambda name: TestPose(name, 1, 0, 0, 0, 0, 0, 0, 1, 1, 2, 1.5, 4, 3)
        pose_map = {"S1": [mk("ok.png"), mk("bad.png"), mk("missing.png")], "S2": [mk("x.png")]}
        report = validate_submission_dir(root, pose_map)
        msgs = {(i.scene, i.image_name): i.message for i in report.issues}
        assert msgs[("S1", "bad.png")].startswith("size") and msgs[("S1", "missing.png")] == "missing file"
        assert msgs[("S2", "*")] == "missing scene directory" and msgs[("extra", "*")] == "unexpected extra scene"
        assert len(report.issues) == 4 and report.image_count == 3  # S2 images not counted: dir missing

        zip_path = root / "sub.zip"
        zip_submission(root, zip_path, scene_ids=["S1"])
        with zipfile.ZipFile(zip_path) as zf:
            assert sorted(zf.namelist()) == ["S1/bad.png", "S1/ok.png"]
        assert validate_submission(zip_path, {"S1": [mk("ok.png")]}).ok
    print("submission.demo: OK")


if __name__ == "__main__":
    main()
