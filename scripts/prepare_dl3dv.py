"""Download selected scenes from DL3DV/DL3DV-Benchmark (960x540 raw images_4 + distorted COLMAP)
and arrange them into the pipeline layout: <out>/<scene_id>/{train/, test/{images/, test_poses.csv}}.

    python scripts/prepare_dl3dv.py                        # all 6 protocol scenes -> data/dl3dv
    python scripts/prepare_dl3dv.py --scenes 06da79666629  # single dev scene
    python scripts/prepare_dl3dv.py --selfcheck            # CPU unit test (no download)
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vai_nvs.preprocess_colmap import CAMERA_NUM_PARAMS  # noqa: E402
from vai_nvs.scenes import DL3DV_SCENES  # noqa: E402
from vai_nvs.test_poses import CSV_COLUMNS  # noqa: E402

HF_DATASET = "DL3DV/DL3DV-Benchmark"


def load_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    env = ROOT / ".env"
    if not tok and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip("'\"")
                break
    return tok


def scale_cameras_bin(src: Path, dst: Path, new_w: int, new_h: int) -> Tuple[float, float, float, float]:
    """Scale COLMAP cameras.bin intrinsics from raw 4K to (new_w, new_h); returns (fx, fy, cx, cy) of camera 1."""
    buf = src.read_bytes()
    (n_cams,) = struct.unpack_from("<Q", buf, 0)
    out = bytearray(struct.pack("<Q", n_cams))
    off = 8
    first = None
    for _ in range(n_cams):
        cid, mid, w, h = struct.unpack_from("<iiQQ", buf, off)
        off += 24
        n = CAMERA_NUM_PARAMS[mid]
        p = list(struct.unpack_from(f"<{n}d", buf, off))
        off += 8 * n
        sx, sy = new_w / w, new_h / h
        if mid in (1, 4, 5, 6):  # PINHOLE, OPENCV, OPENCV_FISHEYE, FULL_OPENCV: (fx, fy, cx, cy, ...)
            p[0] *= sx
            p[1] *= sy
            p[2] *= sx
            p[3] *= sy
            intr = (p[0], p[1], p[2], p[3])
        else:  # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL: (f, cx, cy, ...)
            p[0] *= sx
            p[1] *= sx
            p[2] *= sy
            intr = (p[0], p[0], p[1], p[2])
        if first is None:
            first = intr
        out += struct.pack(f"<iiQQ{n}d", cid, mid, new_w, new_h, *p)
    dst.write_bytes(bytes(out))
    assert first is not None
    return first


def read_images_bin(path: Path) -> List[Tuple[str, Tuple[float, ...], Tuple[float, ...]]]:
    """COLMAP images.bin -> list of (image_name, qvec(4), tvec(3))."""
    buf = path.read_bytes()
    (n,) = struct.unpack_from("<Q", buf, 0)
    off = 8
    rows = []
    for _ in range(n):
        qvec = struct.unpack_from("<4d", buf, off + 4)
        tvec = struct.unpack_from("<3d", buf, off + 36)
        off += 4 + 32 + 24 + 4
        end = buf.index(b"\x00", off)
        name, off = buf[off:end].decode("utf-8"), end + 1
        (npts,) = struct.unpack_from("<Q", buf, off)
        off += 8 + 24 * npts
        rows.append((name, qvec, tvec))
    return rows


def prepare_scene(short_id: str, out_root: Path, cache_dir: Path, token: str | None, test_every: int = 8) -> Path:
    from huggingface_hub import snapshot_download

    scene_dir = out_root / short_id
    if (scene_dir / "test" / "test_poses.csv").is_file() and (scene_dir / "train" / "sparse" / "0" / "cameras.bin").is_file():
        print(f"skip (ready): {short_id}")
        return scene_dir

    full_id = DL3DV_SCENES.get(short_id, short_id)
    local = Path(snapshot_download(
        HF_DATASET, repo_type="dataset", token=token, local_dir=cache_dir,
        allow_patterns=[f"{full_id}/nerfstudio/images_4/*", f"{full_id}/nerfstudio/colmap/sparse/0/*.bin"],
    ))
    src_imgs = local / full_id / "nerfstudio" / "images_4"
    src_sparse = local / full_id / "nerfstudio" / "colmap" / "sparse" / "0"
    imgs_by_name = {p.name: p for p in sorted(src_imgs.iterdir()) if p.is_file()}
    with Image.open(next(iter(imgs_by_name.values()))) as im:
        w4, h4 = im.size

    poses = sorted((r for r in read_images_bin(src_sparse / "images.bin") if r[0] in imgs_by_name), key=lambda r: r[0])
    assert poses, f"no registered images found for {short_id}"

    tmp = scene_dir.with_name(scene_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ("train/images", "train/sparse/0", "test/images"):
        (tmp / sub).mkdir(parents=True)

    fx, fy, cx, cy = scale_cameras_bin(src_sparse / "cameras.bin", tmp / "train/sparse/0/cameras.bin", w4, h4)
    for name in ("images.bin", "points3D.bin"):
        shutil.copy2(src_sparse / name, tmp / "train/sparse/0" / name)

    test_rows: List[Dict] = []
    for idx, (name, q, t) in enumerate(poses):
        is_test = idx % test_every == 0
        dst = tmp / ("test/images" if is_test else "train/images") / name
        shutil.copy2(imgs_by_name[name], dst)
        if is_test:
            test_rows.append({
                "image_name": name, "qw": q[0], "qx": q[1], "qy": q[2], "qz": q[3],
                "tx": t[0], "ty": t[1], "tz": t[2], "fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": w4, "height": h4,
            })

    with (tmp / "test/test_poses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(test_rows)

    shutil.rmtree(scene_dir, ignore_errors=True)
    tmp.rename(scene_dir)
    print(f"prepared {short_id}: {w4}x{h4}, train={len(poses) - len(test_rows)}, test={len(test_rows)} -> {scene_dir}")
    return scene_dir


def selfcheck() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        src = p / "cam_in.bin"
        dst = p / "cam_out.bin"
        src.write_bytes(struct.pack("<QiiQQ8d", 1, 1, 4, 3840, 2160, 2400.0, 2400.0, 1920.0, 1080.0, -0.065, 0.032, 0.001, -0.0005))
        fx, fy, cx, cy = scale_cameras_bin(src, dst, 960, 540)
        assert (fx, fy, cx, cy) == (600.0, 600.0, 480.0, 270.0)
        out_p = struct.unpack_from("<8d", dst.read_bytes(), 32)
        assert out_p[4:] == (-0.065, 0.032, 0.001, -0.0005)  # distortion params stay unchanged

        imb = p / "images.bin"
        imb.write_bytes(struct.pack("<Qi4d3di", 1, 7, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1) + b"frame_00001.png\x00" + struct.pack("<Q", 0))
        rows = read_images_bin(imb)
        assert rows == [("frame_00001.png", (1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0))]
    print("prepare_dl3dv.selfcheck: OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*", default=list(DL3DV_SCENES), help="12-char scene IDs from DL3DV_SCENES")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dl3dv")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache" / "dl3dv_hf")
    ap.add_argument("--test_every", type=int, default=8)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
        return
    token = load_hf_token()
    args.out.mkdir(parents=True, exist_ok=True)
    from vai_nvs import status

    for i, sc in enumerate(args.scenes, 1):
        status.report("dl3dv_download", scene=sc, progress=f"{i}/{len(args.scenes)}")
        prepare_scene(sc, args.out, args.cache, token, args.test_every)
    status.report("dl3dv_ready", scenes=len(args.scenes))


if __name__ == "__main__":
    main()
