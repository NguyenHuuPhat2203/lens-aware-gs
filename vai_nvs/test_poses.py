"""test_poses.csv schema and loader.

Rows are COLMAP-convention poses: (qw,qx,qy,qz) and (tx,ty,tz) describe the
world-to-camera transform x_cam = R x_world + t, exactly like images.bin.
Verified on the competition data: the test rows are a subset of the train
reconstruction's images.bin and their camera centres coincide under this reading.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np

CSV_COLUMNS = (
    "image_name",
    "qw", "qx", "qy", "qz",
    "tx", "ty", "tz",
    "fx", "fy", "cx", "cy",
    "width", "height",
)


@dataclass(frozen=True)
class TestPose:
    image_name: str
    qw: float
    qx: float
    qy: float
    qz: float
    tx: float
    ty: float
    tz: float
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def qvec(self) -> np.ndarray:
        return np.array([self.qw, self.qx, self.qy, self.qz], dtype=np.float64)

    @property
    def tvec(self) -> np.ndarray:
        return np.array([self.tx, self.ty, self.tz], dtype=np.float64)

    @property
    def world_to_camera(self) -> np.ndarray:
        """4x4 matrix with x_cam = R x_world + t (COLMAP convention)."""
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = qvec2rotmat(self.qvec)
        m[:3, 3] = self.tvec
        return m

    @property
    def camera_center(self) -> np.ndarray:
        """World-space camera centre C = -R^T t."""
        return -qvec2rotmat(self.qvec).T @ self.tvec


def qvec2rotmat(qvec: Sequence[float]) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) to rotation matrix."""
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def load_test_poses(csv_path: Path | str) -> List[TestPose]:
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")
        return [
            TestPose(
                image_name=row["image_name"].strip(),
                **{k: float(row[k]) for k in CSV_COLUMNS[1:12]},
                width=int(float(row["width"])),
                height=int(float(row["height"])),
            )
            for row in reader
        ]


def demo() -> None:
    """Self-check: identity quaternion gives identity rotation; w2c embeds R and t."""
    pose = TestPose("a.jpg", 1, 0, 0, 0, 1.0, 2.0, 3.0, 100, 100, 50, 50, 100, 100)
    m = pose.world_to_camera
    assert np.allclose(m[:3, :3], np.eye(3)) and np.allclose(m[:3, 3], [1, 2, 3])
    # 90deg about z: (w,x,y,z) = (cos45, 0, 0, sin45) maps x-axis to y-axis
    r = qvec2rotmat([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(r @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    print("test_poses.demo: OK")
