#!/usr/bin/env python3
"""
Autonomous KH9 imagery crop/rotate preprocessing.

Default behavior:
- Batch process all subset images in data/images/extracted/*
- Output to data/images/cropped_rotated/<ENTITY>/<ENTITY>_cr_<part>.tif
- Apply extra 180° rotation to A-camera outputs by default
- For each output image, write one log file alongside it:
  <output_stem>_CR_log.txt

Example usage (process all images with default settings)
  python /home/developer/KH_Sat_Imgery_Processing/kh_modules/kh_preprocessing_module/stage_a3_crop_rotate.py

Also supports:
- --one-image <image-id-or-dir> : process one KH image directory (all subsets)
- --one-subset <subset-name-or-path> : process one subset image only
- --no-rotate-A-cams-180 : disable extra 180° rotation for A-camera outputs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from osgeo import gdal

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

gdal.UseExceptions()

PART_RE = re.compile(r"_([a-z])\.tif$", re.IGNORECASE)
CAM_RE = re.compile(r"([AF])(\d{3})$", re.IGNORECASE)
DEFAULT_MAGICK_TMP = (Path(__file__).resolve().parents[1] / "tmp_magick").resolve()
DEFAULT_SUBSET_COORDS_DIR = (
    Path(__file__).resolve().parents[3] / "data" / "aux_files" / "subset_corner_coords_measurements"
).resolve()
CLR_YEL = "\033[1;33m"
CLR_RST = "\033[0m"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd: list[str], dry_run: bool = False) -> None:
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def yel(msg: str) -> None:
    print(f"{CLR_YEL}{msg}{CLR_RST}")


def visible_len(s: str) -> int:
    """Length without ANSI color codes."""
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    return len(ansi.sub("", s))

def print_progress_bar(done: int, total: int, width: int = 32) -> None:
    total = max(total, 1)
    ratio = min(max(done / total, 0.0), 1.0)
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    pct = ratio * 100.0
    print(f"[{now()}] [{bar}] {done}/{total} ({pct:.1f}%)")


def get_camera(entity: str) -> str:
    m = CAM_RE.search(entity)
    if not m:
        raise RuntimeError(f"Cannot infer camera type from entity name: {entity}")
    return m.group(1).upper()


def get_part(path: Path) -> str:
    m = PART_RE.search(path.name)
    if not m:
        raise RuntimeError(f"Cannot infer subset part from: {path.name}")
    return m.group(1).lower()


def parse_xy(value: str) -> tuple[float, float]:
    """Parse a coordinate pair from user input. Accepts 'x,y' or 'x y'."""
    txt = value.strip()
    # Strip parentheses, brackets, quotes
    txt = txt.strip("()[]\"' ")
    if not txt:
        raise ValueError("Empty input")
    if "," in txt:
        parts = txt.split(",")
        if len(parts) != 2:
            raise ValueError(f"Expected exactly 2 comma-separated values, got {len(parts)}")
        xs, ys = parts
    else:
        parts = txt.split()
        if len(parts) != 2:
            raise ValueError(f"Expected 'x,y' or 'x y', got: {txt!r}")
        xs, ys = parts
    x = float(xs.strip())
    y = float(ys.strip())
    return x, y


def _prompt_coord_with_retry(prompt_label: str) -> tuple[float, float]:
    """Prompt for a single coordinate pair, retrying on invalid input."""
    while True:
        raw = input(f"  {prompt_label}: ")
        try:
            return parse_xy(raw)
        except (ValueError, IndexError) as exc:
            yel(f"  ⚠️  Invalid input: {exc}. Expected format: x,y (e.g. 1234.5,678.2). Try again.")


def prompt_manual_points(label: str) -> list[tuple[float, float]]:
    if sys.stdin is None:
        raise RuntimeError("--manual-corner-coords requires stdin (terminal or pipe)")

    print(f"\nManual corner input for {label}")
    print("Enter coords as x,y")
    ul = _prompt_coord_with_retry("UL")
    ur = _prompt_coord_with_retry("UR")
    br = _prompt_coord_with_retry("BR")
    bl = _prompt_coord_with_retry("BL")
    return [ul, ur, br, bl]


def prompt_manual_edge_points(
    label: str,
    *,
    edge: str,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if sys.stdin is None:
        raise RuntimeError("--measure-border requires stdin (terminal or pipe)")
    if edge not in {"left", "right"}:
        raise RuntimeError(f"Invalid edge: {edge}")

    if edge == "left":
        yel(f"\n{'─' * 60}")
        yel(f"Copy-paste image coords from stereo_gui console output to the input bar and press SEND.")
        yel(f"Enter coords as x,y (e.g. 1234.5,678.2)")
        yel(f"{'─' * 60}")
        p_top = _prompt_coord_with_retry("UL")
        p_bottom = _prompt_coord_with_retry("BL")
    else:
        yel(f"\n{'─' * 60}")
        yel(f"Copy-paste image coords from stereo_gui console output to the input bar and press SEND.")
        yel(f"Enter coords as x,y (e.g. 1234.5,678.2)")
        yel(f"{'─' * 60}")
        p_top = _prompt_coord_with_retry("UR")
        p_bottom = _prompt_coord_with_retry("BR")

    if p_top[1] > p_bottom[1]:
        p_top, p_bottom = p_bottom, p_top
        yel(f"[{now()}] WARN Reordered points by Y for {label} ({edge} edge).")
    return p_top, p_bottom


def resolve_historical_helper(bin_hint: str, *, allow_missing: bool = False) -> str:
    path = shutil.which(bin_hint)
    if path:
        return path
    for candidate in [
        "historical_helper.py",
        "historical_helper",
        "/home/developer/StereoPipeline-3.6.0/bin/historical_helper.py",
    ]:
        found = shutil.which(candidate) if not candidate.startswith("/") else (candidate if Path(candidate).is_file() else "")
        if found:
            return str(found)
    if allow_missing:
        return bin_hint
    raise RuntimeError(f"historical_helper executable not found: {bin_hint}")


def resolve_stereo_gui(bin_hint: str, *, allow_missing: bool = False) -> str:
    path = shutil.which(bin_hint)
    if path:
        return path
    for candidate in ["stereo_gui", "/home/developer/StereoPipeline-3.6.0/bin/stereo_gui"]:
        found = shutil.which(candidate) if not candidate.startswith("/") else (candidate if Path(candidate).is_file() else "")
        if found:
            return str(found)
    if allow_missing:
        return bin_hint
    raise RuntimeError(f"stereo_gui executable not found: {bin_hint}")


def resolve_convert_bin(convert_hint: str, magick_bin: str, *, allow_missing: bool = False) -> str:
    path = shutil.which(convert_hint)
    if path:
        return path
    magick_path = shutil.which(magick_bin) or magick_bin
    magick_parent = Path(magick_path).parent
    sibling_convert = magick_parent / "convert"
    if sibling_convert.is_file():
        return str(sibling_convert)
    if allow_missing:
        return convert_hint
    raise RuntimeError(
        f"ImageMagick convert executable not found ({convert_hint}). "
        "Install ImageMagick and ensure `convert` is in PATH."
    )


def measure_edge_points_with_stereo_gui(
    image_path: Path,
    stereo_gui_bin: str,
    prefix_root: Path,
    *,
    edge: str,
    dry_run: bool,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if sys.stdin is None:
        raise RuntimeError("--measure-border requires stdin (terminal or pipe)")
    if edge not in {"left", "right"}:
        raise RuntimeError(f"Invalid edge: {edge}")

    if edge == "left":
        corner_top, corner_bot = "UL", "BL"
    else:
        corner_top, corner_bot = "UR", "BR"

    yel(f"\n{'═' * 60}")
    yel(f"  MEASURE {edge.upper()} EDGE — {image_path.name}")
    yel(f"{'═' * 60}")
    yel(f"  Opening stereo_gui for {image_path.name}...")
    yel(f"  Measure {corner_top} then {corner_bot} corners in image coords (mouse click).")
    yel(f"  Close stereo_gui window when done.")
    yel(f"{'═' * 60}")
    sys.stdout.flush()

    prefix_root.mkdir(parents=True, exist_ok=True)
    out_prefix = prefix_root / image_path.stem
    run([stereo_gui_bin, str(image_path), str(out_prefix)], dry_run=dry_run)

    yel(f"\n  stereo_gui closed for {image_path.name}.")
    return prompt_manual_edge_points(image_path.name, edge=edge)


def get_raster_size(input_path: Path) -> tuple[int, int]:
    ds = gdal.Open(str(input_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open raster: {input_path}")
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None
    if w <= 1 or h <= 1:
        raise RuntimeError(f"Invalid raster size for {input_path.name}: {w}x{h}")
    return w, h


def _top_direction_from_side(
    p_top: tuple[float, float],
    p_bottom: tuple[float, float],
) -> tuple[float, float]:
    vx = p_bottom[0] - p_top[0]
    vy = p_bottom[1] - p_top[1]
    if math.hypot(vx, vy) == 0:
        raise RuntimeError("Cannot infer corners: top and bottom side points are identical.")

    tx = vy
    ty = -vx
    # Prefer rightward direction for top edge.
    if tx < 0:
        tx = -tx
        ty = -ty
    if abs(tx) < 1e-9:
        tx = 1.0
        ty = 0.0
    return tx, ty


def infer_points_from_left_edge(
    input_path: Path,
    *,
    ul: tuple[float, float],
    bl: tuple[float, float],
) -> list[tuple[float, float]]:
    w, _ = get_raster_size(input_path)
    tx, ty = _top_direction_from_side(ul, bl)
    scale = (float(w - 1) - ul[0]) / tx
    ur = (ul[0] + scale * tx, ul[1] + scale * ty)
    br = (bl[0] + scale * tx, bl[1] + scale * ty)
    return [ul, ur, br, bl]


def infer_points_from_right_edge(
    input_path: Path,
    *,
    ur: tuple[float, float],
    br: tuple[float, float],
) -> list[tuple[float, float]]:
    tx, ty = _top_direction_from_side(ur, br)
    if abs(tx) < 1e-9:
        raise RuntimeError("Cannot infer left corners from right edge: invalid top direction.")
    scale = ur[0] / tx
    ul = (ur[0] - scale * tx, ur[1] - scale * ty)
    bl = (br[0] - scale * tx, br[1] - scale * ty)
    return [ul, ur, br, bl]


def _read_acquisition_date(entity: str) -> str | None:
    """Read acquisition date from metadata file. Returns date string or None."""
    meta_dir = Path(__file__).resolve().parents[2] / "data" / "aux_files" / "metadata"
    meta_file = meta_dir / f"{entity}.txt"
    if not meta_file.is_file():
        return None
    try:
        for line in meta_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "\t" in line:
                key, val = line.split("\t", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) < 2:
                    continue
                key, val = parts
            if key.strip().lower() == "acquisition date":
                return val.strip()
    except Exception:
        pass
    return None


def measurement_file_path(coords_dir: Path, entity: str) -> Path:
    return coords_dir / f"{entity}_subset_corner_coords.json"


def _point_from_json(raw: object, *, label: str, file_path: Path) -> tuple[float, float]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise RuntimeError(f"Invalid {label} in {file_path}")
    return float(raw[0]), float(raw[1])


def load_saved_edge_measurements(
    file_path: Path,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    measured = data.get("measured", {})
    ul_a = _point_from_json(measured.get("ul_a"), label="ul_a", file_path=file_path)
    bl_a = _point_from_json(measured.get("bl_a"), label="bl_a", file_path=file_path)
    ur_j = _point_from_json(measured.get("ur_j"), label="ur_j", file_path=file_path)
    br_j = _point_from_json(measured.get("br_j"), label="br_j", file_path=file_path)
    return ul_a, bl_a, ur_j, br_j


def save_edge_measurements(
    file_path: Path,
    *,
    entity: str,
    subset_a_name: str,
    subset_j_name: str,
    ul_a: tuple[float, float],
    bl_a: tuple[float, float],
    ur_j: tuple[float, float],
    br_j: tuple[float, float],
    dry_run: bool,
) -> None:
    if dry_run:
        return
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_id": entity,
        "subset_a": subset_a_name,
        "subset_j": subset_j_name,
        "measured": {
            "ul_a": [float(ul_a[0]), float(ul_a[1])],
            "bl_a": [float(bl_a[0]), float(bl_a[1])],
            "ur_j": [float(ur_j[0]), float(ur_j[1])],
            "br_j": [float(br_j[0]), float(br_j[1])],
        },
        "saved_at": now(),
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def border_sizes_from_points(
    input_path: Path,
    points: list[tuple[float, float]],
) -> tuple[int, int]:
    ds = gdal.Open(str(input_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open raster: {input_path}")

    h = int(ds.RasterYSize)
    ds = None
    if h <= 1:
        raise RuntimeError(f"Invalid raster height for {input_path.name}: {h}")

    ul, ur, br, bl = points
    y_top = int(round((ul[1] + ur[1]) / 2.0))
    y_bottom = int(round((bl[1] + br[1]) / 2.0))
    top_border_px = max(0, y_top)
    bottom_border_px = max(0, (h - 1) - y_bottom)

    if top_border_px >= h - 1 or bottom_border_px >= h - 1:
        raise RuntimeError(
            f"Invalid measured borders for {input_path.name}: "
            f"top={top_border_px}, bottom={bottom_border_px}, h={h}"
        )
    if top_border_px + bottom_border_px >= h - 1:
        raise RuntimeError(
            f"Measured borders overlap for {input_path.name}: "
            f"top={top_border_px}, bottom={bottom_border_px}, h={h}"
        )
    return top_border_px, bottom_border_px


def auto_interest_points_from_top_bottom(
    input_path: Path,
    *,
    top_border_px: int,
    bottom_border_px: int,
) -> list[tuple[float, float]]:
    ds = gdal.Open(str(input_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open raster: {input_path}")

    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None

    y_top = int(top_border_px)
    y_bottom = int(h - bottom_border_px - 1)
    x_left = 0
    x_right = w - 1

    if not (0 <= y_top < y_bottom < h):
        raise RuntimeError(
            f"Invalid derived top/bottom borders for {input_path.name}: "
            f"top={top_border_px}, bottom={bottom_border_px}, h={h}"
        )
    if w <= 1:
        raise RuntimeError(f"Invalid raster width for {input_path.name}: {w}")

    # UL, UR, BR, BL
    return [
        (float(x_left), float(y_top)),
        (float(x_right), float(y_top)),
        (float(x_right), float(y_bottom)),
        (float(x_left), float(y_bottom)),
    ]


def auto_interest_points_from_defaults(
    input_path: Path,
    camera: str,
    part: str,
    f_top_border_px: int,
    f_bottom_border_px: int,
    f_left_border_first_part_px: int,
    f_right_edge_last_part_x: int,
    a_top_border_px: int,
    a_bottom_border_px: int,
    a_left_border_first_part_px: int,
    a_right_edge_last_part_x: int,
) -> list[tuple[float, float]]:
    ds = gdal.Open(str(input_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open raster: {input_path}")

    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)

    if camera == "A":
        top_border_px = int(a_top_border_px)
        bottom_border_px = int(a_bottom_border_px)
        left_border_first_part_px = int(a_left_border_first_part_px)
        right_edge_last_part_x = int(a_right_edge_last_part_x)
    else:
        top_border_px = int(f_top_border_px)
        bottom_border_px = int(f_bottom_border_px)
        left_border_first_part_px = int(f_left_border_first_part_px)
        right_edge_last_part_x = int(f_right_edge_last_part_x)

    y_top = int(top_border_px)
    y_bottom = int(h - bottom_border_px - 1)

    x_left = 0
    x_right = w - 1
    if part == "a":
        x_left = int(left_border_first_part_px)
    if part == "j":
        x_right = int(right_edge_last_part_x)

    x_left = max(0, min(x_left, w - 1))
    x_right = max(0, min(x_right, w - 1))

    if not (0 <= y_top < y_bottom < h):
        raise RuntimeError(f"Invalid crop Y bounds for {input_path.name}: {y_top}, {y_bottom}, h={h}")
    if not (0 <= x_left < x_right < w):
        raise RuntimeError(f"Invalid crop X bounds for {input_path.name}: {x_left}, {x_right}, w={w}")

    # UL, UR, BR, BL
    return [
        (float(x_left), float(y_top)),
        (float(x_right), float(y_top)),
        (float(x_right), float(y_bottom)),
        (float(x_left), float(y_bottom)),
    ]


def compute_angle_deg(ul: tuple[float, float], ur: tuple[float, float]) -> float:
    vx = ur[0] - ul[0]
    vy = ur[1] - ul[1]
    if math.hypot(vx, vy) == 0:
        raise RuntimeError("Cannot compute rotation: UL == UR")
    return math.degrees(math.atan2(vy, vx))


def rotated_bbox(points: list[tuple[float, float]], angle_deg: float) -> tuple[int, int, int, int]:
    r = math.radians(angle_deg)
    c = math.cos(r)
    s = math.sin(r)
    xs = []
    ys = []
    for x, y in points:
        xs.append(c * x - s * y)
        ys.append(s * x + c * y)

    min_x = int(min(xs))
    min_y = int(min(ys))
    width = int(max(xs) - min(xs))
    height = int(max(ys) - min(ys))
    return min_x, min_y, width, height


def resolve_magick(bin_hint: str, *, allow_missing: bool = False) -> str:
    path = shutil.which(bin_hint)
    if path:
        return path

    if bin_hint == "magick":
        convert_path = shutil.which("convert")
        if convert_path:
            return convert_path

    if allow_missing:
        return bin_hint

    raise RuntimeError(f"ImageMagick executable not found in PATH: {bin_hint}")


def is_valid_raster(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    except RuntimeError:
        return False
    if ds is None:
        return False
    ok = int(ds.RasterXSize) > 0 and int(ds.RasterYSize) > 0
    ds = None
    return ok


def configure_magick_env(
    *,
    tmp_dir: Path,
    memory_limit: str,
    map_limit: str,
    area_limit: str,
    disk_limit: str,
    thread_limit: int,
    dry_run: bool,
) -> None:
    if not dry_run:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MAGICK_TEMPORARY_PATH"] = str(tmp_dir)
    os.environ["MAGICK_MEMORY_LIMIT"] = memory_limit
    os.environ["MAGICK_MAP_LIMIT"] = map_limit
    os.environ["MAGICK_AREA_LIMIT"] = area_limit
    os.environ["MAGICK_DISK_LIMIT"] = disk_limit
    os.environ["MAGICK_THREAD_LIMIT"] = str(max(1, int(thread_limit)))

    # Keep ancillary BLAS/OpenMP consumers from overcommitting under WSL.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")


def clear_magick_tmp(tmp_dir: Path, dry_run: bool) -> None:
    if dry_run or (not tmp_dir.exists()):
        return
    for p in tmp_dir.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def rotate_crop_image(
    input_path: Path,
    output_path: Path,
    camera: str,
    part: str,
    magick_bin: str,
    dry_run: bool,
    f_top_border_px: int,
    f_bottom_border_px: int,
    f_left_border_first_part_px: int,
    f_right_edge_last_part_x: int,
    a_top_border_px: int,
    a_bottom_border_px: int,
    a_left_border_first_part_px: int,
    a_right_edge_last_part_x: int,
    manual_points: list[tuple[float, float]] | None = None,
    use_historical_helper: bool = False,
    historical_helper_bin: str | None = None,
    convert_bin: str | None = None,
) -> tuple[float, tuple[int, int, int, int], str]:
    if manual_points is not None:
        points = manual_points
        points_source = "manual"
    else:
        points = auto_interest_points_from_defaults(
            input_path,
            camera=camera,
            part=part,
            f_top_border_px=f_top_border_px,
            f_bottom_border_px=f_bottom_border_px,
            f_left_border_first_part_px=f_left_border_first_part_px,
            f_right_edge_last_part_x=f_right_edge_last_part_x,
            a_top_border_px=a_top_border_px,
            a_bottom_border_px=a_bottom_border_px,
            a_left_border_first_part_px=a_left_border_first_part_px,
            a_right_edge_last_part_x=a_right_edge_last_part_x,
        )
        points_source = f"default_{camera}"

    angle_deg = compute_angle_deg(points[0], points[1])
    xoff, yoff, w, h = rotated_bbox(points, angle_deg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if use_historical_helper:
        if historical_helper_bin is None:
            raise RuntimeError("historical_helper binary must be set when use_historical_helper=True")
        if convert_bin is None:
            raise RuntimeError("convert binary must be set when use_historical_helper=True")
        points_source = "measured_stereo_gui"
        ip_values = " ".join(f"{pt[0]} {pt[1]}" for pt in points)
        cmd = [
            historical_helper_bin,
            "--input-path",
            str(input_path),
            "--output-path",
            str(output_path),
            "--interest-points",
            ip_values,
            "--convert-path",
            convert_bin,
            "rotate-crop",
        ]
    else:
        cmd = [
            magick_bin,
            str(input_path),
            "-define",
            "tiff:tile-geometry=256x256",
            "-compress",
            "LZW",
            "-define",
            "tiff:bigtiff=true",
            "-distort",
            "ScaleRotateTranslate",
            f"0,0 1 {angle_deg} 0,0",
            "-crop",
            f"{w}x{h}+{xoff}+{yoff}",
            "+repage",
            str(output_path),
        ]
    run(cmd, dry_run=dry_run)
    return angle_deg, (xoff, yoff, w, h), points_source


def rotate_180_in_place(tif_path: Path, magick_bin: str, dry_run: bool) -> None:
    tmp = tif_path.with_suffix(tif_path.suffix + ".rot_tmp")
    cmd = [
        magick_bin,
        str(tif_path),
        "-define",
        "tiff:tile-geometry=256x256",
        "-compress",
        "LZW",
        "-define",
        "tiff:bigtiff=true",
        "-rotate",
        "180",
        "+repage",
        str(tmp),
    ]
    run(cmd, dry_run=dry_run)
    if not dry_run:
        tmp.replace(tif_path)


def resolve_one_image(one_image: str, input_root: Path) -> list[Path]:
    p = Path(one_image)

    if p.is_absolute() and p.is_dir():
        targets = sorted([q for q in p.glob("*.tif") if q.is_file() and PART_RE.search(q.name)])
        if not targets:
            raise RuntimeError(f"--one-image dir has no subset tif files: {p}")
        return targets

    if p.is_dir():
        d = p.resolve()
        targets = sorted([q for q in d.glob("*.tif") if q.is_file() and PART_RE.search(q.name)])
        if not targets:
            raise RuntimeError(f"--one-image dir has no subset tif files: {d}")
        return targets

    by_id = input_root / one_image
    if by_id.is_dir():
        targets = sorted([q for q in by_id.glob("*.tif") if q.is_file() and PART_RE.search(q.name)])
        if not targets:
            raise RuntimeError(f"--one-image image dir has no subset tif files: {by_id}")
        return targets

    matches = [d for d in input_root.iterdir() if d.is_dir() and d.name == one_image]
    if len(matches) == 1:
        targets = sorted([q for q in matches[0].glob("*.tif") if q.is_file() and PART_RE.search(q.name)])
        if not targets:
            raise RuntimeError(f"--one-image image dir has no subset tif files: {matches[0]}")
        return targets
    if len(matches) > 1:
        raise RuntimeError(f"--one-image is ambiguous ({len(matches)} matches): {one_image}")

    raise RuntimeError(f"--one-image not found as image ID or directory path: {one_image}")

def resolve_one_subset(one_subset: str, input_root: Path) -> Path:
    p = Path(one_subset)
    if p.is_absolute() and p.is_file() and PART_RE.search(p.name):
        return p
    if p.is_file() and PART_RE.search(p.name):
        return p.resolve()

    candidate = input_root / one_subset
    if candidate.is_file() and PART_RE.search(candidate.name):
        return candidate.resolve()

    matches = [q for q in input_root.rglob("*.tif") if q.is_file() and q.name == one_subset and PART_RE.search(q.name)]
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) == 0:
        raise RuntimeError(f"--one-subset not found: {one_subset}")
    raise RuntimeError(f"--one-subset is ambiguous ({len(matches)} matches): {one_subset}")


def append_image_log(
    log_path: Path,
    input_path: Path,
    output_path: Path,
    camera: str,
    points_source: str,
    rotation_method: str,
    post_rotate_180: bool,
    angle_deg: float,
    crop: tuple[int, int, int, int],
    elapsed_sec: float,
    dry_run: bool,
) -> None:
    if dry_run:
        return
    xoff, yoff, w, h = crop
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{now()}]\n")
        f.write(f"input: {input_path}\n")
        f.write(f"output: {output_path}\n")
        f.write(f"camera: {camera}\n")
        f.write(f"points_source: {points_source}\n")
        f.write(f"rotation_method: {rotation_method}\n")
        f.write(f"post_rotate_180: {post_rotate_180}\n")
        f.write(f"angle_deg: {angle_deg}\n")
        f.write(f"crop: {w}x{h}+{xoff}+{yoff}\n")
        f.write(f"elapsed_sec: {elapsed_sec:.3f}\n")
        f.write("---\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="KH batch crop/rotate")
    ap.add_argument("--python-bin", default=sys.executable, help=argparse.SUPPRESS)
    ap.add_argument("--input-root", default="data/images/extracted")
    ap.add_argument("--output-root", default="data/images/cropped_rotated")
    ap.add_argument("--one-image", default=None, help="Process one KH image directory (image ID or dir path)")
    ap.add_argument("--one-subset", default=None, help="Process one subset tif only (filename or file path)")
    ap.add_argument(
        "--only-images",
        nargs="+",
        default=None,
        help="Process only these image IDs (e.g. D3C...F048 D3C...A049)",
    )
    ap.add_argument("--magick-bin", default="magick")
    
    # Forward camera default border cut values
    ap.add_argument("--f-top-border-px", type=int, default=1563)
    ap.add_argument("--f-bottom-border-px", type=int, default=1439)  # Image_h - 1 - 23371
    ap.add_argument("--f-left-border-first-part-px", type=int, default=5333)
    ap.add_argument("--f-right-edge-last-part-x", type=int, default=30685)

    # Aft camera default border cut values
    ap.add_argument("--a-top-border-px", type=int, default=1380)
    ap.add_argument("--a-bottom-border-px", type=int, default=1803)  # Image_h - 1 - 23007 (for h=24811)
    ap.add_argument("--a-left-border-first-part-px", type=int, default=5172)
    ap.add_argument("--a-right-edge-last-part-x", type=int, default=31775)
    
    ap.add_argument(
        "--no-rotate-A-cams-180",
        action="store_true",
        help="Disable extra 180° rotation for A-camera outputs (default: enabled)",
    )
    # Backward compatibility with previous flag behavior
    ap.add_argument(
        "--rotate-A-cams-180",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--manual-corner-coords",
        action="store_true",
        help="Interactive manual UL/UR/BR/BL corner input per processed subset; bypasses defaults for both cams",
    )
    ap.add_argument(
        "--measure-border",
        "--measure_border",
        action="store_true",
        dest="measure_border",
        help=(
            "Open stereo_gui only for _a and _j subsets per image, measure UL/BL on _a and UR/BR on _j, "
            "derive top/bottom for intermediate subsets, then rotate/crop"
        ),
    )
    ap.add_argument("--stereo-gui-bin", default="stereo_gui", help="stereo_gui executable path")
    ap.add_argument(
        "--historical-helper-bin",
        default="historical_helper.py",
        help="historical_helper executable path",
    )
    ap.add_argument(
        "--convert-bin",
        default="convert",
        help="ImageMagick convert executable path used by historical_helper",
    )
    ap.add_argument(
        "--measure-prefix-root",
        default="/tmp/kh_stereo_gui_measure",
        help="Output prefix root for stereo_gui temp artifacts during border measurement",
    )
    ap.add_argument(
        "--subset-corner-coords-dir",
        default=str(DEFAULT_SUBSET_COORDS_DIR),
        help="Directory with per-image measured edge coords cache JSON files",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip subsets that already have valid output tif (default: on)",
    )
    ap.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Recompute outputs even if they already exist",
    )
    ap.add_argument(
        "--magick-tmp-dir",
        default=str(DEFAULT_MAGICK_TMP),
        help="ImageMagick temporary spill directory",
    )
    ap.add_argument("--magick-memory-limit", default="8GiB", help="MAGICK_MEMORY_LIMIT")
    ap.add_argument("--magick-map-limit", default="16GiB", help="MAGICK_MAP_LIMIT")
    ap.add_argument("--magick-area-limit", default="48GiB", help="MAGICK_AREA_LIMIT")
    ap.add_argument("--magick-disk-limit", default="120GiB", help="MAGICK_DISK_LIMIT")
    ap.add_argument("--magick-thread-limit", type=int, default=1, help="MAGICK_THREAD_LIMIT")
    ap.add_argument(
        "--cleanup-magick-tmp",
        action="store_true",
        default=True,
        help="Clear magick temp files when each image entity completes (default: on)",
    )
    ap.add_argument(
        "--no-cleanup-magick-tmp",
        action="store_false",
        dest="cleanup_magick_tmp",
        help="Do not clear magick temp files between images",
    )
    args = ap.parse_args(argv)

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    magick_bin = resolve_magick(args.magick_bin, allow_missing=args.dry_run)
    magick_tmp_dir = Path(args.magick_tmp_dir).resolve()

    configure_magick_env(
        tmp_dir=magick_tmp_dir,
        memory_limit=args.magick_memory_limit,
        map_limit=args.magick_map_limit,
        area_limit=args.magick_area_limit,
        disk_limit=args.magick_disk_limit,
        thread_limit=args.magick_thread_limit,
        dry_run=args.dry_run,
    )

    if not input_root.is_dir():
        raise RuntimeError(f"Input root not found: {input_root}")

    if args.one_image and args.one_subset:
        raise RuntimeError("Use only one of --one-image or --one-subset")
    if args.only_images and (args.one_image or args.one_subset):
        raise RuntimeError("Use --only-images only with batch mode (without --one-image/--one-subset)")
    if args.manual_corner_coords and args.measure_border:
        raise RuntimeError("Use only one of --manual-corner-coords or --measure-border")

    if args.one_subset:
        targets = [resolve_one_subset(args.one_subset, input_root)]
    elif args.one_image:
        targets = resolve_one_image(args.one_image, input_root)
    elif args.only_images:
        targets = []
        missing: list[str] = []
        seen: set[str] = set()
        for raw_iid in args.only_images:
            iid = raw_iid.strip()
            if (not iid) or (iid in seen):
                continue
            seen.add(iid)
            img_dir = input_root / iid
            if not img_dir.is_dir():
                missing.append(iid)
                continue
            targets.extend(sorted([q for q in img_dir.glob("*.tif") if q.is_file() and PART_RE.search(q.name)]))
        if missing:
            raise RuntimeError(
                f"--only-images contains IDs not found under {input_root}: {', '.join(sorted(missing))}"
            )
    else:
        targets = sorted([p for p in input_root.rglob("*.tif") if PART_RE.search(p.name)])

    if not targets:
        raise RuntimeError("No input subset images found")

    stereo_gui_bin = None
    historical_helper_bin = None
    convert_bin = None
    measure_prefix_root = Path(args.measure_prefix_root).resolve()
    subset_corner_coords_dir = Path(args.subset_corner_coords_dir).resolve()
    if args.measure_border:
        stereo_gui_bin = resolve_stereo_gui(args.stereo_gui_bin, allow_missing=args.dry_run)
        historical_helper_bin = resolve_historical_helper(args.historical_helper_bin, allow_missing=args.dry_run)
        convert_bin = resolve_convert_bin(args.convert_bin, magick_bin, allow_missing=args.dry_run)

    targets_by_entity: dict[str, list[Path]] = {}
    for t in targets:
        targets_by_entity.setdefault(t.parent.name, []).append(t)

    measured_profiles: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]], int, int]] = {}
    if args.measure_border:
        # Track the first measured coords + date for same-date reuse
        _first_measured_date: str | None = None
        _first_measured_coords: tuple | None = None  # (ul_a, bl_a, ur_j, br_j)
        _first_measured_entity: str | None = None

        for entity, ent_targets in sorted(targets_by_entity.items()):
            needs_processing = False
            for src in ent_targets:
                part = get_part(src)
                dst = output_root / entity / f"{entity}_cr_{part}.tif"
                if (not args.resume) or (not is_valid_raster(dst)):
                    needs_processing = True
                    break
            if not needs_processing:
                continue

            part_to_path = {get_part(p): p for p in sorted(ent_targets)}
            entity_dir = input_root / entity
            if entity_dir.is_dir():
                for p in sorted(entity_dir.glob("*.tif")):
                    if PART_RE.search(p.name):
                        part_to_path[get_part(p)] = p
            sorted_parts = sorted(part_to_path.keys())
            if len(sorted_parts) < 2:
                raise RuntimeError(
                    f"--measure-border requires at least 2 subsets for image {entity}. "
                    f"Found parts: {sorted_parts}"
                )
            first_part = sorted_parts[0]
            last_part = sorted_parts[-1]
            subset_a = part_to_path[first_part]
            subset_j = part_to_path[last_part]

            cache_file = measurement_file_path(subset_corner_coords_dir, entity)
            loaded = False

            # Step 1: try loading from saved cache
            if cache_file.is_file():
                try:
                    ul_a, bl_a, ur_j, br_j = load_saved_edge_measurements(cache_file)
                    loaded = True
                    yel(f"[{now()}] Using saved measured coords for {entity}: {cache_file}")
                except Exception as e:
                    yel(f"[{now()}] Saved measured coords invalid for {entity}: {cache_file} ({e})")

            # Step 2: if not cached, try reusing from a previously measured same-date image
            if not loaded and _first_measured_coords is not None:
                entity_date = _read_acquisition_date(entity)
                if entity_date and entity_date == _first_measured_date:
                    # Same acquisition date — reuse coords
                    ul_a, bl_a, ur_j, br_j = _first_measured_coords
                    loaded = True
                    yel(f"[{now()}] ✅ Reusing border coords from {_first_measured_entity} for {entity}")
                    yel(f"         (same acquisition date: {entity_date})")
                    # Save to cache so next run picks them up
                    save_edge_measurements(
                        cache_file,
                        entity=entity,
                        subset_a_name=subset_a.name,
                        subset_j_name=subset_j.name,
                        ul_a=ul_a, bl_a=bl_a, ur_j=ur_j, br_j=br_j,
                        dry_run=args.dry_run,
                    )
                elif entity_date and entity_date != _first_measured_date:
                    # Different acquisition date — ask the user
                    yel(f"\n[{now()}] ⚠️  {entity} has a different acquisition date ({entity_date})")
                    yel(f"         Previous image {_first_measured_entity} was from {_first_measured_date}")
                    yel(f"         Film borders may differ between acquisition dates.")
                    sys.stdout.flush()
                    while True:
                        ans = input("  Re-measure border coords for this image? [y/n]: ").strip().lower()
                        if ans in {"y", "yes"}:
                            break
                        if ans in {"n", "no"}:
                            # Reuse anyway
                            ul_a, bl_a, ur_j, br_j = _first_measured_coords
                            loaded = True
                            yel(f"[{now()}] Reusing previous coords for {entity} (user choice).")
                            save_edge_measurements(
                                cache_file,
                                entity=entity,
                                subset_a_name=subset_a.name,
                                subset_j_name=subset_j.name,
                                ul_a=ul_a, bl_a=bl_a, ur_j=ur_j, br_j=br_j,
                                dry_run=args.dry_run,
                            )
                            break
                        yel("  ⚠️  Please answer y or n.")

            # Step 3: if still not loaded, measure interactively
            if not loaded:
                entity_date = _read_acquisition_date(entity)
                if _first_measured_coords is None:
                    yel(f"[{now()}] No saved measured coords for {entity}: {cache_file}")
                    yel(f"[{now()}] Starting stereo_gui measurement for {entity}.")
                else:
                    yel(f"[{now()}] Re-measuring coords in stereo_gui for {entity}.")

                yel(f"[{now()}] Measure borders for {entity}: left on {subset_a.name}, right on {subset_j.name}")
                ul_a, bl_a = measure_edge_points_with_stereo_gui(
                    subset_a,
                    stereo_gui_bin or args.stereo_gui_bin,
                    measure_prefix_root,
                    edge="left",
                    dry_run=args.dry_run,
                )
                ur_j, br_j = measure_edge_points_with_stereo_gui(
                    subset_j,
                    stereo_gui_bin or args.stereo_gui_bin,
                    measure_prefix_root,
                    edge="right",
                    dry_run=args.dry_run,
                )
                save_edge_measurements(
                    cache_file,
                    entity=entity,
                    subset_a_name=subset_a.name,
                    subset_j_name=subset_j.name,
                    ul_a=ul_a,
                    bl_a=bl_a,
                    ur_j=ur_j,
                    br_j=br_j,
                    dry_run=args.dry_run,
                )
                if not args.dry_run:
                    yel(f"[{now()}] Saved measured coords for {entity}: {cache_file}")

                # Remember as reference for same-date images
                if _first_measured_coords is None or (entity_date and entity_date != _first_measured_date):
                    _first_measured_date = entity_date
                    _first_measured_coords = (ul_a, bl_a, ur_j, br_j)
                    _first_measured_entity = entity

            points_a = infer_points_from_left_edge(subset_a, ul=ul_a, bl=bl_a)
            points_j = infer_points_from_right_edge(subset_j, ur=ur_j, br=br_j)
            top_a, bottom_a = border_sizes_from_points(subset_a, points_a)
            top_j, bottom_j = border_sizes_from_points(subset_j, points_j)
            top_mid = int(round((top_a + top_j) / 2.0))
            bottom_mid = int(round((bottom_a + bottom_j) / 2.0))
            measured_profiles[entity] = (points_a, points_j, top_mid, bottom_mid)
            yel(
                f"[{now()}] Derived intermediate borders for {entity}: "
                f"top={top_mid}px, bottom={bottom_mid}px"
            )

    num_kh9_images = len({t.parent.name for t in targets})
    num_subsets = len(targets)

    title = "\033[1;33mKH9 Crop & Rotate Preprocessing\033[0m"
    pad = 4  # spaces left+right inside the box
    width = visible_len(title) + pad * 2
    print()
    print("=" * width)
    print(title.center(width))
    print("=" * width)
    print()
    print("\033[1;33m" + f"Num of KH9 images = {num_kh9_images}" + "\033[0m")
    print("\033[1;33m" + f"Num of subsets = {num_subsets}" + "\033[0m" + "\n")

    '''
    width = 80
    print("\n" + "=" * width)
    print("\033[1;33m" + "KH9 Crop & Rotate Preprocessing" + "\033[0m")
    print("=" * width + "\n")
   '''

    t0 = time.time()
    total_images = len(targets)
    entity_totals: dict[str, int] = {}
    for t in targets:
        entity_totals[t.parent.name] = entity_totals.get(t.parent.name, 0) + 1
    entity_done: dict[str, int] = {k: 0 for k in entity_totals}

    progress_ctx = None
    if tqdm is not None:
        progress_ctx = tqdm(total=total_images, desc="Progress", unit="subset", dynamic_ncols=True)

    initialized_logs: set[str] = set()

    for i, src in enumerate(targets, start=1):
        entity = src.parent.name
        camera = get_camera(entity)
        part = get_part(src)
        dst_dir = output_root / entity
        dst = dst_dir / f"{entity}_cr_{part}.tif"
        log_file = dst_dir / f"{entity}_CR_log.txt"
        if entity not in initialized_logs:
            if (not args.dry_run) and log_file.exists():
                log_file.unlink()
            initialized_logs.add(entity)

        if progress_ctx is not None:
            progress_ctx.set_description(f"Progress (Current: {src.name})")

        step_t0 = time.time()
        if args.resume and is_valid_raster(dst):
            elapsed = time.time() - step_t0
            if progress_ctx is not None:
                progress_ctx.update(1)
                progress_ctx.set_postfix_str(f"current={src.name}, skipped=resume")
            else:
                print(f"[{now()}] SKIP {src.name} -> {dst.name} (resume)")
                print_progress_bar(i, total_images)
            entity_done[entity] = entity_done.get(entity, 0) + 1
            if args.cleanup_magick_tmp and entity_done[entity] >= entity_totals.get(entity, 0):
                clear_magick_tmp(magick_tmp_dir, dry_run=args.dry_run)
                print(f"[{now()}] Cleared magick tmp after image entity: {entity}")
            continue

        manual_points = None
        use_historical_helper = False
        if args.measure_border:
            if entity not in measured_profiles:
                raise RuntimeError(
                    f"Missing measured profile for image {entity}. "
                    "Expected _a/_j measurements before subset processing."
                )
            points_a, points_j, top_mid, bottom_mid = measured_profiles[entity]
            if part == "a":
                manual_points = points_a
            elif part == "j":
                manual_points = points_j
            else:
                manual_points = auto_interest_points_from_top_bottom(
                    src,
                    top_border_px=top_mid,
                    bottom_border_px=bottom_mid,
                )
            use_historical_helper = True
        elif args.manual_corner_coords:
            manual_points = prompt_manual_points(src.name)

        angle_deg, crop, points_source = rotate_crop_image(
            src,
            dst,
            camera=camera,
            part=part,
            magick_bin=magick_bin,
            dry_run=args.dry_run,
            f_top_border_px=args.f_top_border_px,
            f_bottom_border_px=args.f_bottom_border_px,
            f_left_border_first_part_px=args.f_left_border_first_part_px,
            f_right_edge_last_part_x=args.f_right_edge_last_part_x,
            a_top_border_px=args.a_top_border_px,
            a_bottom_border_px=args.a_bottom_border_px,
            a_left_border_first_part_px=args.a_left_border_first_part_px,
            a_right_edge_last_part_x=args.a_right_edge_last_part_x,
            manual_points=manual_points,
            use_historical_helper=use_historical_helper,
            historical_helper_bin=historical_helper_bin,
            convert_bin=convert_bin,
        )
        rotation_method = "historical_helper" if use_historical_helper else "magick"

        post_rotate = camera == "A" and (not args.no_rotate_A_cams_180)
        if post_rotate:
            rotate_180_in_place(dst, magick_bin=magick_bin, dry_run=args.dry_run)

        elapsed = time.time() - step_t0
        append_image_log(
            log_file,
            input_path=src,
            output_path=dst,
            camera=camera,
            points_source=points_source,
            rotation_method=rotation_method,
            post_rotate_180=post_rotate,
            angle_deg=angle_deg,
            crop=crop,
            elapsed_sec=elapsed,
            dry_run=args.dry_run,
        )

        if progress_ctx is not None:
            progress_ctx.update(1)
            progress_ctx.set_postfix_str(f"current={src.name},  step={elapsed:.1f}s")
        else:
            print(f"[{now()}] DONE {src.name} -> {dst.name} ({elapsed:.2f}s)")
            print_progress_bar(i, total_images)

        entity_done[entity] = entity_done.get(entity, 0) + 1
        if args.cleanup_magick_tmp and entity_done[entity] >= entity_totals.get(entity, 0):
            clear_magick_tmp(magick_tmp_dir, dry_run=args.dry_run)
            print(f"[{now()}] Cleared magick tmp after image entity: {entity}")

    if progress_ctx is not None:
        progress_ctx.close()

    total = time.time() - t0
    print("=" * width)
    print("\033[1;33m" + f"✅  Done! Total time: {total:.2f}s" + "\033[0m")
    print("\033[1;33m" + f"⏱️  Total time: {total:.2f}s" + "\033[0m")
    print("=" * width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
