"""Discover competition scenes: <root>/**/<scene_id>/{train/, test/test_poses.csv}."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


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
