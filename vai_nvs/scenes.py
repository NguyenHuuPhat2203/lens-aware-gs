"""Discover competition scenes: <root>/**/<scene_id>/{train/, test/test_poses.csv}."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# DL3DV/DL3DV-Benchmark: short 12-char scene ID -> full 64-char Hugging Face folder name.
DL3DV_SCENES: Dict[str, str] = {
    "06da79666629": "06da796666297fe4c683c231edf56ec00148a6a52ab5bb159fe1be31f53a58df",
    "6e11e7f4fea3": "6e11e7f4fea305c7c4658d2c1f8df29e6f299330860cf48ffbf1c5ff8b96c0a8",
    "565553aa894b": "565553aa894be621e8b4773cac288e60ad0c2cf7edb621be62b348c9a0f78380",
    "ec1e44d4dc0f": "ec1e44d4dc0f8fa77610866495f9297a7f82158c43e1777668b84fd4b736c7bc",
    "7a9f97660be8": "7a9f97660be8f2421b37dd413c898360532f17c6447c11515e8aded2d80eb99d",
    "484c0aca40c1": "484c0aca40c1087f196d2caf3c8cb463864c08e60b98326ca02eb6dae8ce4984",
}

# PROTOCOL.md: (split, role) of every scene in the experiments, fixed before any final run.
#   dev       development and sanity checks
#   test      mild-distortion DL3DV scenes (1/8 held-out test GT)
#   distorted strong-distortion DL3DV scenes (17-19 px corner shift at 960x540, 1/8 held-out test GT)
SCENE_SPLIT_ROLE: Dict[str, Tuple[str, str]] = {
    "06da79666629": ("dl3dv", "dev"),
    "6e11e7f4fea3": ("dl3dv", "test"),
    "565553aa894b": ("dl3dv", "test"),
    "ec1e44d4dc0f": ("dl3dv", "distorted"),
    "7a9f97660be8": ("dl3dv", "distorted"),
    "484c0aca40c1": ("dl3dv", "distorted"),
}
# All DL3DV test/distorted scenes have real test/images/ GT, so holdout_blocks=0 (train on all train/ views).
HOLDOUT_BY_ROLE: Dict[str, Tuple[int, int]] = {"dev": (4, 6), "test": (0, 6), "distorted": (0, 6)}


@dataclass(frozen=True)
class ScenePaths:
    scene_id: str
    root: Path
    train_dir: Path
    test_poses_csv: Path

    @property
    def test_images_dir(self) -> Optional[Path]:
        """GT test images (public set only)."""
        d = self.root / "test" / "images"
        return d if d.is_dir() else None


def discover_scenes(data_root: Path | str, split: Optional[str] = None) -> List[ScenePaths]:
    """split: optional subfolder, e.g. 'public_set' or 'private_set1'."""
    base = Path(data_root) / split if split else Path(data_root)
    scenes = []
    for csv_path in sorted(base.rglob("test/test_poses.csv")):
        root = csv_path.parent.parent
        if (root / "train").is_dir():
            scenes.append(ScenePaths(root.name, root, root / "train", csv_path))
    return scenes
