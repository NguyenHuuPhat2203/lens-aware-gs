"""Turn a competition train/ folder into a gaussian-splatting source folder.

Competition data: SIMPLE_RADIAL cameras, and images.bin also contains poses
for the held-out test images (not on disk). 3DGS needs PINHOLE cameras and an
image file for every registered pose, so we
  1. export sparse/0 to text, drop poses whose image is not in train/images,
     drop 3D points that lose their tracks, re-import as BIN;
  2. run `colmap image_undistorter` on the filtered model;
  3. move sparse/*.bin into sparse/0/ (3DGS layout).
Optionally (TrainConfig.undistort_interp = bilinear | lanczos) the undistorted images are then
re-resampled from the raw photos with OpenCV: same PINHOLE camera and geometry as COLMAP, only the
interpolation differs (baseline isolating resampling blur from the lens geometry).
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path
from typing import Optional, Set, Tuple

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PINHOLE_MODEL_IDS = {0, 1}  # SIMPLE_PINHOLE, PINHOLE
UNDISTORT_INTERPS = {"colmap": None, "bilinear": "INTER_LINEAR", "lanczos": "INTER_LANCZOS4"}  # -> cv2 flag


def list_image_names(image_dir: Path) -> Set[str]:
    return {p.name for p in Path(image_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}


# COLMAP camera model id -> number of params (src/colmap/sensor/models.h)
CAMERA_NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def read_first_camera(cameras_bin: Path) -> Tuple[int, int, int, Tuple[float, ...]]:
    """(model_id, width, height, params) of the first camera in a COLMAP cameras.bin
    (header uint64 count; per camera int32 id, int32 model, uint64 w, uint64 h, float64 params)."""
    with Path(cameras_bin).open("rb") as f:
        f.read(8)
        _, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
        n = CAMERA_NUM_PARAMS[model_id]
        params = struct.unpack("<" + "d" * n, f.read(8 * n))
    return model_id, width, height, params


def read_camera_model_id(cameras_bin: Path) -> int:
    return read_first_camera(cameras_bin)[0]


def filter_images_txt(images_txt: Path, allowed_names: Set[str]) -> Set[int]:
    """Keep only the (2-line) image records whose filename is in allowed_names. Returns kept image ids."""
    lines = images_txt.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    kept_ids: Set[int] = set()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#") or not line.strip():
            out.append(line)
            i += 1
            continue
        parts = line.split()
        if parts[-1] in allowed_names:
            out.append(line)
            out.append(lines[i + 1] if i + 1 < len(lines) else "\n")
            kept_ids.add(int(parts[0]))
        i += 2
    images_txt.write_text("".join(out), encoding="utf-8")
    return kept_ids


def filter_points3d_txt(points3d_txt: Path, kept_image_ids: Set[int], min_track_len: int = 2) -> int:
    """Drop track entries from removed images; drop points left with < min_track_len tracks."""
    lines = points3d_txt.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    kept = 0
    for line in lines:
        if line.startswith("#") or not line.strip():
            out.append(line)
            continue
        parts = line.split()
        header, tracks = parts[:8], parts[8:]
        tracks = [t for j in range(0, len(tracks), 2) if int(tracks[j]) in kept_image_ids for t in tracks[j : j + 2]]
        if len(tracks) // 2 >= min_track_len:
            out.append(" ".join(header + tracks) + "\n")
            kept += 1
    points3d_txt.write_text("".join(out), encoding="utf-8")
    return kept


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def filter_sparse_model(src_sparse: Path, dst_sparse: Path, allowed_names: Set[str], colmap_exe: str) -> int:
    """src_sparse (BIN) -> dst_sparse (BIN) keeping only poses of allowed_names. Returns kept pose count."""
    txt = dst_sparse.parent / "_txt"
    for d in (txt, dst_sparse):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    _run([colmap_exe, "model_converter", "--input_path", str(src_sparse), "--output_path", str(txt), "--output_type", "TXT"])
    kept_ids = filter_images_txt(txt / "images.txt", allowed_names)
    kept_points = filter_points3d_txt(txt / "points3D.txt", kept_ids)
    _run([colmap_exe, "model_converter", "--input_path", str(txt), "--output_path", str(dst_sparse), "--output_type", "BIN"])
    shutil.rmtree(txt, ignore_errors=True)
    print(f"  filtered points3D: {kept_points}")
    return len(kept_ids)


def undistort_maps(raw_cam: Tuple[int, int, int, Tuple[float, ...]], pinhole_cam: Tuple[int, int, int, Tuple[float, ...]]):
    """cv2.remap maps (float32 (H, W) x and y pixel indices into the raw photo) for every pixel of a pinhole
    camera: the raw pixel seeing the same ray. Cameras are read_first_camera tuples; raw = SIMPLE_RADIAL /
    RADIAL / OPENCV, pinhole = SIMPLE_PINHOLE / PINHOLE. Pixel centre = index + 0.5, as colmap image_undistorter samples."""
    import numpy as np

    model_id, _, _, p = raw_cam
    if model_id == 4:
        fx_r, fy_r, cx, cy, k1, k2, p1, p2 = p
    elif model_id in (2, 3):
        fx_r = fy_r = p[0]
        cx, cy, k1 = p[1:4]
        k2 = p[4] if model_id == 3 else 0.0
        p1 = p2 = 0.0
    else:
        raise ValueError(f"raw camera model {model_id} is not SIMPLE_RADIAL/RADIAL/OPENCV")
    pid, w, h, q = pinhole_cam
    fx, fy, px, py = (q[0], q[0], q[1], q[2]) if pid == 0 else q
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = (u - px) / fx, (v - py) / fy
    r2 = x * x + y * y
    s = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * s + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * s + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return (fx_r * xd + cx - 0.5).astype(np.float32), (fy_r * yd + cy - 0.5).astype(np.float32)


def resample_undistorted(train_dir: Path, undist_dir: Path, out_dir: Path, interp: str) -> int:
    """Write every image of undist_dir again into out_dir, resampled from the raw photo of train_dir with
    OpenCV interpolation `interp` (UNDISTORT_INTERPS). JPEG quality 100, no chroma subsampling, so the
    writer adds as little loss as possible. Returns the image count."""
    import cv2
    import numpy as np
    from PIL import Image

    mx, my = undistort_maps(read_first_camera(train_dir / "sparse" / "0" / "cameras.bin"),
                            read_first_camera(undist_dir / "sparse" / "0" / "cameras.bin"))
    flag = getattr(cv2, UNDISTORT_INTERPS[interp])
    names = sorted(list_image_names(undist_dir / "images"))
    for name in names:
        raw = np.asarray(Image.open(train_dir / "images" / name).convert("RGB"))
        out = cv2.remap(raw, mx, my, flag, borderMode=cv2.BORDER_CONSTANT)
        if name.lower().endswith(".png"):
            Image.fromarray(out).save(out_dir / name)
        else:
            Image.fromarray(out).save(out_dir / name, format="JPEG", quality=100, subsampling=0)
    return len(names)


def prepare_train_dir(
    train_dir: Path | str,
    output_dir: Optional[Path | str] = None,
    colmap_exe: str = "colmap",
    force: bool = False,
    min_keep_ratio: float = 0.5,
    interp: str = "colmap",
) -> Path:
    """Return a folder with PINHOLE sparse/0 + undistorted images/ for train.py.

    Cached: an existing output_dir with a pinhole cameras.bin is reused unless force.
    Raises if COLMAP registered fewer than min_keep_ratio of the train images
    (reconstruction likely failed; training on it would silently produce garbage).
    interp != "colmap": the COLMAP folder's model with images re-resampled by resample_undistorted,
    in <train_dir>/../train_undist_<interp> by default.
    """
    if interp not in UNDISTORT_INTERPS:
        raise ValueError(f"undistort interp {interp!r} not in {sorted(UNDISTORT_INTERPS)}")
    train_dir = Path(train_dir)
    if interp != "colmap":
        base = prepare_train_dir(train_dir, None, colmap_exe, force, min_keep_ratio)
        out = Path(output_dir) if output_dir else train_dir.parent / f"train_undist_{interp}"
        if not force and (out / "images").is_dir() and (out / "sparse" / "0" / "cameras.bin").is_file():
            return out
        tmp = out.with_name(out.name + ".tmp")  # renamed when complete: an interrupted run is never cached
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(base / "sparse", tmp / "sparse", ignore=shutil.ignore_patterns("depth_params.json"))
        (tmp / "images").mkdir()
        n = resample_undistorted(train_dir, base, tmp / "images", interp)
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
        print(f"  resampled ({interp}): {n} images -> {out}")
        return out

    output_dir = Path(output_dir) if output_dir else train_dir.parent / "train_undist"
    cameras_bin = output_dir / "sparse" / "0" / "cameras.bin"
    if (
        not force
        and cameras_bin.is_file()
        and (output_dir / "images").is_dir()
        and read_camera_model_id(cameras_bin) in PINHOLE_MODEL_IDS
    ):
        return output_dir

    image_dir = train_dir / "images"
    src_sparse = train_dir / "sparse" / "0"
    if not image_dir.is_dir() or not (src_sparse / "cameras.bin").is_file():
        raise FileNotFoundError(f"Expected {image_dir} and {src_sparse}/cameras.bin")

    work = output_dir.parent / ".colmap_work"
    shutil.rmtree(work, ignore_errors=True)
    allowed = list_image_names(image_dir)
    kept = filter_sparse_model(src_sparse, work / "sparse" / "0", allowed, colmap_exe)
    ratio = kept / len(allowed) if allowed else 0.0
    print(f"  filtered poses: {kept}/{len(allowed)} train images (ratio={ratio:.2f})")
    if ratio < min_keep_ratio:
        raise RuntimeError(
            f"COLMAP registered only {kept}/{len(allowed)} ({ratio:.0%}) of train images in "
            f"{train_dir}; refusing to train. Lower min_keep_ratio={min_keep_ratio} to override."
        )

    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)
    _run(
        [
            colmap_exe, "image_undistorter",
            "--image_path", str(image_dir),
            "--input_path", str(work / "sparse" / "0"),
            "--output_path", str(output_dir),
            "--output_type", "COLMAP",
        ]
    )
    # image_undistorter writes sparse/*.bin; 3DGS expects sparse/0/*.bin
    sparse = output_dir / "sparse"
    (sparse / "0").mkdir(exist_ok=True)
    for item in sparse.iterdir():
        if item.is_file():
            shutil.move(str(item), str(sparse / "0" / item.name))
    shutil.rmtree(work, ignore_errors=True)

    model_id = read_camera_model_id(cameras_bin)
    assert model_id in PINHOLE_MODEL_IDS, f"undistorter produced camera model id {model_id}"
    print(f"  undistorted: {len(list_image_names(output_dir / 'images'))} images -> {output_dir}")
    from vai_nvs import status

    status.report("colmap_undist_ok", scene=train_dir.parent.name, interp=interp)
    return output_dir


def demo() -> None:
    """Self-check of the two text filters on a tiny synthetic model (no COLMAP binary) and of the
    undistortion maps (k=0 identity, pincushion corners outside the raw frame, pixel-centre symmetry)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        images = Path(tmp) / "images.txt"
        images.write_text(
            "# comment\n"
            "1 1 0 0 0 0 0 0 1 a.jpg\n1.0 2.0 7\n"
            "2 1 0 0 0 0 0 0 1 b.jpg\n3.0 4.0 7\n"
            "3 1 0 0 0 0 0 0 1 c.jpg\n\n",
            encoding="utf-8",
        )
        assert filter_images_txt(images, {"a.jpg", "c.jpg"}) == {1, 3}
        kept_lines = [l for l in images.read_text().splitlines() if l and not l.startswith("#")]
        assert kept_lines[0].endswith("a.jpg") and kept_lines[2].endswith("c.jpg") and len(kept_lines) == 3

        points = Path(tmp) / "points3D.txt"
        points.write_text(
            "7 0 0 0 0 0 0 0.1 1 0 2 0 3 0\n"  # tracks from 1,2,3 -> keeps 1,3 (2 tracks)
            "8 0 0 0 0 0 0 0.1 2 0 1 0\n"  # tracks from 2,1 -> keeps 1 only -> dropped
            "9 0 0 0 0 0 0 0.1 2 0\n",
            encoding="utf-8",
        )
        assert filter_points3d_txt(points, {1, 3}) == 1
        assert points.read_text().strip() == "7 0 0 0 0 0 0 0.1 1 0 3 0"

        cams = Path(tmp) / "cameras.bin"
        cams.write_bytes(struct.pack("<Qii", 1, 1, 2) + struct.pack("<QQ", 10, 10) + struct.pack("<4d", 900.0, 5.0, 5.0, 0.01))
        assert read_first_camera(cams) == (2, 10, 10, (900.0, 5.0, 5.0, 0.01)) and read_camera_model_id(cams) == 2

    import numpy as np

    raw = (2, 20, 10, (10.0, 10.0, 5.0, 0.0))  # SIMPLE_RADIAL f=10, pp (10, 5), k=0
    pin = (1, 20, 10, (10.0, 10.0, 10.0, 5.0))  # PINHOLE, same intrinsics
    mx, my = undistort_maps(raw, pin)
    assert np.allclose(mx, np.arange(20)[None].repeat(10, 0)) and np.allclose(my, np.arange(10)[:, None].repeat(20, 1))  # k=0: identity
    mx, my = undistort_maps((2, 20, 10, (10.0, 10.0, 5.0, 0.05)), pin)
    assert mx[0, 0] < 0 < mx[4, 9] < 9.01 and abs(mx[0, 0] + mx[9, 19] - 19) < 1e-4  # pincushion; symmetric about 9.5
    ox, oy = undistort_maps((4, 20, 10, (10.0, 10.0, 10.0, 5.0, 0.05, 0.0, 0.0, 0.0)), pin)
    assert np.allclose(ox, mx) and np.allclose(oy, my)  # OPENCV with p1=p2=0 matches SIMPLE_RADIAL
    print("preprocess_colmap.demo: OK")
