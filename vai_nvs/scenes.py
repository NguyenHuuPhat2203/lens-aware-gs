"""Discover competition scenes: <root>/**/<scene_id>/{train/, test/test_poses.csv}."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# PROTOCOL.md: (split, role) of every scene in the experiments, fixed before the final runs.
#   dev       used while developing the method (incl. test-GT comparisons): reported as development only
#   test      final evaluation on the public test GT, run once with the locked configuration
#   distorted strong barrel distortion + vignetting (k = -0.115), no test GT: scored on held-out train views
SCENE_SPLIT_ROLE: Dict[str, Tuple[str, str]] = {
    "HCM0181": ("public_set", "dev"),
    "HCM0193": ("public_set", "dev"),
    "HCM0204": ("public_set", "test"),
    "hcm0031": ("public_set", "test"),
    "hcm0034": ("public_set", "test"),
    "HNI0131": ("private_set1", "distorted"),
    "HNI0265": ("private_set1", "distorted"),
}
# TrainConfig (holdout_blocks, holdout_block_len) per role. 'distorted': 24 single frames, like the test
# frames (isolated frames between train frames); 'test': all train views are used, the test GT scores.
HOLDOUT_BY_ROLE: Dict[str, Tuple[int, int]] = {"dev": (4, 6), "test": (0, 6), "distorted": (24, 1)}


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
