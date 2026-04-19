#!/usr/bin/env python3
"""
KH_pipeline.py

Unified KH-9 orchestrator for mosaic-first processing with automatic RPC-aware tiling.

Implemented mode:
  - mosaic:
      1) Crop/rotate subsets
      2) Build mosaics + sub16
      3) Auto-pairing (YAML) or config/manual pair selection
      4) Pair DEM prep
      5) Camera refinement BA (pass1 + pass2) with optional GCP
      6) BA markdown report
      7) Infer full-resolution mosaic cameras from sub16 refined cameras
      8) NITF RPC export for mosaics (or auto-tiling when mosaic exceeds RPC00B limits)
      9) Optional forced tiling (--tile / --tile N): tile mosaics, infer tile cameras,
         NITF RPC per tile, and per-RPC footprint shapefile (EPSG:4326)

Placeholder mode:
  - tile:
      Reserved for future dedicated tile-first workflow.

Notes:
  - This orchestrator intentionally runs camera refinement only (no stereo/DEM final).
  - Auto pairing rejects same frame number pairs (e.g. A048-F048).
  - Auto pairing is one-to-one: each image is used at most once, selecting the highest-overlap pairs first.
  - For clean runs (default), outputs go directly in pair-name dirs.
    Use --testing for versioned runs (v1, v2, ...).

  Quick run examples
  -  Auto-pair and process all valid pairs:
     python KH_pipeline.py --mode mosaic --auto-pairing

  -  Manual single pair:
     python KH_pipeline.py --mode mosaic --img1 D3C1213-200366F048 --img2 D3C1213-200366A049

  -  Manual single pair + tile RPC outputs:
     python KH_pipeline.py --mode mosaic --img1 D3C1213-200366F048 --img2 D3C1213-200366A049 --tile 4
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, TextIO, Tuple

import numpy as np
import yaml
from osgeo import gdal, ogr, osr

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

gdal.UseExceptions()
ogr.UseExceptions()


# -----------------------------------------------------------------------------
# Color + logging helpers
# -----------------------------------------------------------------------------

CLR_RESET = "\033[0m"
CLR_BLUE = "\033[1;34m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"

SIGNATURE_AUTHOR = "Panagiotis Fragkos, PhDc"
SIGNATURE_LAB = "NTUA/SRSE-GE/Photogrammetry Lab, 2026"

_ACTIVE_STAGE_LOG_PATH: Optional[Path] = None
_ACTIVE_STAGE_LOG_FH: Optional[TextIO] = None


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _format_duration(seconds: float) -> str:
    total = max(0.0, float(seconds))
    whole = int(total)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{total:.1f}s"


def _stage_log_line(tag: str, msg: str) -> None:
    global _ACTIVE_STAGE_LOG_FH
    if _ACTIVE_STAGE_LOG_FH is None:
        return
    _ACTIVE_STAGE_LOG_FH.write(f"[{_ts()}] {tag} {msg}\n")
    _ACTIVE_STAGE_LOG_FH.flush()


def make_run_log_root(results_asp_root: Path) -> Path:
    base = results_asp_root / "_pipeline_logs"
    ensure_dir(base)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / stamp
    idx = 1
    while out.exists():
        out = base / f"{stamp}_{idx:02d}"
        idx += 1
    ensure_dir(out)
    return out


@contextmanager
def stage_log(ctx: "RunContext", stage_id: str, title: str):
    global _ACTIVE_STAGE_LOG_FH, _ACTIVE_STAGE_LOG_PATH
    start = time.perf_counter()
    failed = False
    log_root = ctx.log_root or (ctx.results_asp_root / "_pipeline_logs")
    ensure_dir(log_root)
    log_path = log_root / f"{stage_id}.log"
    prev_fh = _ACTIVE_STAGE_LOG_FH
    prev_path = _ACTIVE_STAGE_LOG_PATH
    fh = log_path.open("a", encoding="utf-8")
    _ACTIVE_STAGE_LOG_FH = fh
    _ACTIVE_STAGE_LOG_PATH = log_path
    fh.write(f"\n=== {title} @ {datetime.now().isoformat()} ===\n")
    fh.flush()
    try:
        yield log_path
    except Exception as exc:
        failed = True
        _stage_log_line("ERROR", str(exc))
        raise
    finally:
        elapsed = time.perf_counter() - start
        _stage_log_line("TIME", f"{title}: {_format_duration(elapsed)} ({elapsed:.3f}s)")
        _stage_log_line("END", f"{title} [{'FAILED' if failed else 'OK'}]")
        fh.close()
        _ACTIVE_STAGE_LOG_FH = prev_fh
        _ACTIVE_STAGE_LOG_PATH = prev_path


def _archive_to_image_id(path: Path) -> str:
    n = path.name
    if n.endswith(".tar.gz"):
        return n[: -len(".tar.gz")]
    if n.endswith(".tgz"):
        return n[: -len(".tgz")]
    return path.stem


def discover_pipeline_image_ids(ctx: "RunContext", pairs: Optional[List["PairCandidate"]] = None) -> List[str]:
    ids: set[str] = set()

    if ctx.input_root.is_dir():
        for d in ctx.input_root.iterdir():
            if d.is_dir():
                ids.add(d.name)

    if ctx.mosaics_root.is_dir():
        for d in ctx.mosaics_root.iterdir():
            if d.is_dir():
                ids.add(d.name)

    if ctx.metadata_src.is_dir():
        for p in ctx.metadata_src.glob("*.txt"):
            ids.add(p.stem)

    if ctx.tgz_root.is_dir():
        for p in list(ctx.tgz_root.glob("*.tgz")) + list(ctx.tgz_root.glob("*.tar.gz")):
            ids.add(_archive_to_image_id(p))

    if pairs:
        for pair in pairs:
            p1, p2 = normalize_pair(pair.img1, pair.img2)
            ids.add(p1)
            ids.add(p2)

    out = sorted(i for i in ids if i.strip())
    return out


def append_section_to_image_logs(
    ctx: "RunContext",
    image_ids: Sequence[str],
    title: str,
    src_log: Optional[Path] = None,
    lines: Optional[Sequence[str]] = None,
) -> None:
    if ctx.log_root is None:
        return
    img_root = ctx.log_root / "images"
    ensure_dir(img_root)

    payload = ""
    if lines is not None:
        payload = "\n".join(str(x) for x in lines).rstrip() + "\n"
    elif src_log is not None and src_log.is_file():
        payload = src_log.read_text(encoding="utf-8", errors="ignore")
    else:
        payload = "(no section payload)\n"

    ts = datetime.now().isoformat()
    for image_id in image_ids:
        p = img_root / f"{image_id}.log"
        with p.open("a", encoding="utf-8") as f:
            f.write(f"\n## {title}\n")
            f.write(f"timestamp: {ts}\n")
            if src_log is not None:
                f.write(f"source_log: {src_log}\n")
            f.write("\n")
            f.write(payload)


def _section(title: str) -> None:
    bar = "=" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}{title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")
    _stage_log_line("SECTION", title)


def _step(msg: str) -> None:
    print(f"{CLR_BLUE}[{_ts()}] STEP{CLR_RESET} {msg}")
    _stage_log_line("STEP", msg)


def _ok(msg: str) -> None:
    print(f"{CLR_GREEN}[{_ts()}] OK  {msg}{CLR_RESET}")
    _stage_log_line("OK", msg)


def _warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{_ts()}] WARN {msg}{CLR_RESET}")
    _stage_log_line("WARN", msg)


def _err(msg: str) -> None:
    print(f"{CLR_RED}[{_ts()}] ERROR {msg}{CLR_RESET}", file=sys.stderr)
    _stage_log_line("ERROR", msg)


def _cmd_str(cmd: Sequence[str]) -> str:
    out = []
    for c in cmd:
        if re.search(r"[\s\"'`$]", c):
            out.append("'" + c.replace("'", "'\\''") + "'")
        else:
            out.append(c)
    return " ".join(out)


def run_cmd(
    cmd: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
    capture: bool = False,
) -> str | None:
    cmd_text = _cmd_str(cmd)
    print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET}{cmd_text}")
    _stage_log_line("CMD", cmd_text)
    if dry_run:
        _stage_log_line("DRYRUN", "command not executed")
        return None
    cp = subprocess.run(
        list(cmd),
        check=True,
        text=True,
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    return cp.stdout if capture else None


# -----------------------------------------------------------------------------
# Repo paths + constants
# -----------------------------------------------------------------------------

def _detect_repo_root(script_path: Path) -> Path:
    """
    Detect repository root robustly, regardless of where this script is placed.

    Expected project markers at repo root:
      - data/
      - kh_modules/
    """
    for cand in [script_path] + list(script_path.parents):
        if (cand / "data").is_dir() and (cand / "kh_modules").is_dir():
            return cand
    raise RuntimeError(
        f"Could not detect project root from {script_path}. "
        "Expected parent containing both 'data/' and 'kh_modules/'."
    )


REPO_ROOT = _detect_repo_root(Path(__file__).resolve().parent)
DATA_ROOT = REPO_ROOT / "data"
IMAGES_ROOT = DATA_ROOT / "images"
DEM_ROOT = DATA_ROOT / "dem"

DEFAULT_INPUT_DIR = IMAGES_ROOT / "extracted"
DEFAULT_TGZ_DIR = IMAGES_ROOT / "tgz"
DEFAULT_CROPPED_DIR = IMAGES_ROOT / "cropped_rotated"
DEFAULT_MOSAIC_DIR = IMAGES_ROOT / "mosaics"
DEFAULT_MAGICK_TMP = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "tmp_magick"

DEFAULT_AUX_ROOT = DATA_ROOT / "aux_files"
DEFAULT_IM_FP_FROM_META_DIRNAME = "im_footprints_from_metadata"
DEFAULT_RESULTS_ASP_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_ASP"
DEFAULT_RESULTS_RPC_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_NITF-RPC"
DEFAULT_PAIRS_DEM_ROOT = DEM_ROOT / "pairs_dem"
DEFAULT_SOURCE_DEM = DEM_ROOT / "GR_EUDEM_WGS84.tif"

DEFAULT_TEMPLATE_SUB16 = (
    REPO_ROOT
    / "kh_modules"
    / "kh_processing_module"
    / "files"
    / "KH9_cam_template_sub16.tsai"
)

CAM_FRAME_RE = re.compile(r"([FA])(\d{3})$", re.IGNORECASE)

# RPC00B practical safety limits. RPC itself can support larger extents, but NITF
# RPC00B encoding can fail when offsets become too large.
RPC00B_MAX_OFF_DEFAULT = 99999.0
FORCED_TILE_OVERLAP = 0.05
DEFAULT_CAMGEN_CENTER_HEIGHT_M = 170000.0
DEFAULT_CAMGEN_CENTER_WEIGHT = 1000.0
KH9_FORWARD_TILT_RAD = 0.17453300  # ~10 degrees


def is_aft_camera(image_id: str) -> bool:
    """Detect A (aft) camera from KH image ID.  e.g. D3C1213-200366A028 → True."""
    m = re.search(r"([AF])\d{3}$", image_id)
    return m is not None and m.group(1) == "A"

DEFAULT_MOSAIC_TILES_ROOT = IMAGES_ROOT / "mosaic_tiles"
DEFAULT_TILE_WIDTH_SUB16 = 4300
DEFAULT_TILE_OVERLAP_PCT = 5.0


# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------

@dataclass
class PairCandidate:
    img1: str
    img2: str
    overlap_area: float
    overlap_ratio1: float
    overlap_ratio2: float
    overlap_iou: float
    enabled: bool = True
    notes: str = ""

    @property
    def pair_name(self) -> str:
        return f"{self.img1}_{self.img2}"


@dataclass
class PairRunPaths:
    pair_name: str
    asp_dir: Path
    rpc_dir: Path
    dem_dir: Path
    cam_dir: Path
    val0_dir: Path
    ba1_dir: Path
    val1_dir: Path
    ba2_dir: Path
    val2_dir: Path
    stereo_pass1_dir: Path
    dem2gcp_dir: Path
    ba3_dir: Path
    val3_dir: Path
    val_pt_dir: Path
    stereo_pass2_dir: Path
    report_dir: Path
    rpc_mosaic_dir: Path
    rpc_tiles_byimage_dir: Path
    rpc_footprints_dir: Path
    tmp_rpc_dir: Path


@dataclass
class RunContext:
    args: argparse.Namespace
    aux_root: Path
    pair_config: Path
    source_dem: Path
    source_dem_auto_selected: bool
    tgz_root: Path
    gcp_root: Path
    metadata_src: Path
    mosaics_root: Path
    input_root: Path
    cropped_root: Path
    pairs_dem_root: Path
    results_asp_root: Path
    results_rpc_root: Path
    mosaic_tiles_root: Path = DEFAULT_MOSAIC_TILES_ROOT
    log_root: Optional[Path] = None


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def embed_signature_sidecar(raster_path: Path) -> None:
    ds = gdal.Open(str(raster_path), gdal.GA_Update)
    if ds is None:
        _warn(f"Could not open raster for signature metadata: {raster_path}")
        return
    ds.SetMetadataItem("KH_SIGNATURE_AUTHOR", SIGNATURE_AUTHOR)
    ds.SetMetadataItem("KH_SIGNATURE_LAB", SIGNATURE_LAB)
    ds.FlushCache()
    ds = None


def remove_dir_if_empty(path: Path) -> None:
    if not path.is_dir():
        return
    try:
        next(path.iterdir())
    except StopIteration:
        try:
            path.rmdir()
            _ok(f"Removed unused directory: {path}")
        except OSError as e:
            _warn(f"Could not remove empty directory {path}: {e}")


def is_valid_raster(path: Path) -> bool:
    if not path.is_file():
        return False
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return False
    ok = int(ds.RasterXSize) > 0 and int(ds.RasterYSize) > 0
    ds = None
    return ok


def raster_has_valid_pixels(path: Path, band_idx: int = 1) -> bool:
    if not path.is_file():
        return False
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return False
    band = ds.GetRasterBand(band_idx)
    if band is None:
        ds = None
        return False

    xsize = int(band.XSize)
    ysize = int(band.YSize)
    if xsize <= 0 or ysize <= 0:
        ds = None
        return False

    mask = band.GetMaskBand()
    if mask is None:
        ndv = band.GetNoDataValue()
        bx, by = band.GetBlockSize()
        step_y = by if by and by > 0 else 256
        for y0 in range(0, ysize, step_y):
            rows = min(step_y, ysize - y0)
            arr = band.ReadAsArray(0, y0, xsize, rows)
            if arr is None:
                continue
            valid = np.isfinite(arr)
            if ndv is not None:
                valid &= (arr != ndv)
            if np.any(valid):
                ds = None
                return True
        ds = None
        return False

    mbx, mby = mask.GetBlockSize()
    step_y = mby if mby and mby > 0 else 256
    for y0 in range(0, ysize, step_y):
        rows = min(step_y, ysize - y0)
        marr = mask.ReadAsArray(0, y0, xsize, rows)
        if marr is None:
            continue
        if np.any(marr != 0):
            ds = None
            return True
    ds = None
    return False


def assert_dem_has_valid_pixels(path: Path, *, label: str, source_dem: Optional[Path]) -> None:
    if raster_has_valid_pixels(path):
        return
    src_txt = f" Source DEM: {source_dem}" if source_dem is not None else ""
    raise RuntimeError(
        f"{label} has no valid elevation pixels: {path}. "
        "This usually means the DEM does not cover the image pair area. "
        "Provide a DEM with coverage via --source-dem and rerun with --no-resume."
        f"{src_txt}"
    )


def is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def parse_cam_frame(image_id: str) -> Tuple[str, int]:
    m = CAM_FRAME_RE.search(image_id)
    if not m:
        raise RuntimeError(f"Cannot parse camera/frame from image id: {image_id}")
    return m.group(1).upper(), int(m.group(2))


def normalize_pair(img_a: str, img_b: str) -> Tuple[str, str]:
    cam_a, _ = parse_cam_frame(img_a)
    cam_b, _ = parse_cam_frame(img_b)
    if cam_a == "F" and cam_b == "A":
        return img_a, img_b
    if cam_a == "A" and cam_b == "F":
        return img_b, img_a
    # Preserve caller order if not F/A for explicit error handling upstream.
    return img_a, img_b


def discover_mosaic_ids(mosaics_root: Path) -> List[str]:
    ids: List[str] = []
    if not mosaics_root.is_dir():
        return ids
    for d in sorted([p for p in mosaics_root.iterdir() if p.is_dir()]):
        tif = d / f"{d.name}_mosaic_sub16.tif"
        if tif.is_file():
            ids.append(d.name)
    return ids


def get_mosaic_paths(image_id: str, mosaics_root: Path) -> Tuple[Path, Path]:
    d = mosaics_root / image_id
    full = d / f"{image_id}_mosaic.tif"
    sub16 = d / f"{image_id}_mosaic_sub16.tif"
    if not full.is_file():
        raise RuntimeError(f"Missing full mosaic: {full}")
    if not sub16.is_file():
        raise RuntimeError(f"Missing sub16 mosaic: {sub16}")
    return full, sub16


def parse_tsai(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, _, v = line.partition("=")
            data[k.strip()] = v.strip()
        else:
            data[line] = ""
    return data


def write_tsai(path: Path, fields: Dict[str, str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for k, v in fields.items():
            if v == "":
                f.write(f"{k}\n")
            else:
                f.write(f"{k} = {v}\n")


def image_dims(path: Path) -> Tuple[int, int]:
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None
    return w, h


def parse_refined_cam_line(corners_file: Path) -> str:
    lines = [
        ln.strip()
        for ln in corners_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        raise RuntimeError(f"No cam_gen corners line in: {corners_file}")
    return lines[-1]


def _parse_corners_lonlat(corners_file: Path) -> List[Tuple[float, float]]:
    """Parse cam_gen corners file → [(lon, lat), ...] for UL, UR, LR, LL."""
    lonlat_str = parse_refined_cam_line(corners_file)
    vals = list(map(float, lonlat_str.split()))
    # UL_lon UL_lat UR_lon UR_lat LR_lon LR_lat LL_lon LL_lat
    return [(vals[i], vals[i + 1]) for i in range(0, 8, 2)]


def _compute_adaptive_pitch(
    corners_file: Path,
    image_width_px: int,
    sample_pitch: float,
    focal_length: float,
    ref_altitude_m: float = 170_000.0,
) -> Optional[float]:
    """Compute an adjusted pitch so cam_gen's frame-camera FOV matches the actual
    ground span from the corner coordinates.

    Returns the adjusted pitch, or None if the default pitch is adequate
    (ratio within 15% of 1.0).
    """
    import math

    corners = _parse_corners_lonlat(corners_file)
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]
    mean_lat = sum(lats) / len(lats)

    # Actual ground width from corner longitude span
    lon_span_deg = max(lons) - min(lons)
    actual_width_km = lon_span_deg * 111.32 * math.cos(math.radians(mean_lat))

    # Model ground width with current pitch at reference altitude
    total_scan_angle = image_width_px * sample_pitch / focal_length  # radians
    model_width_km = 2 * (ref_altitude_m / 1000.0) * math.tan(total_scan_angle / 2)

    ratio = actual_width_km / model_width_km if model_width_km > 0 else 999.0

    if abs(ratio - 1.0) <= 0.15:
        return None  # default pitch is fine

    # Scale pitch so model FOV matches actual ground span at ref altitude
    # target: 2 * alt * tan(N * new_pitch / (2*f)) = actual_width
    target_half_angle = math.atan(actual_width_km / (2 * ref_altitude_m / 1000.0))
    new_pitch = 2 * focal_length * target_half_angle / image_width_px
    return new_pitch


def _make_adaptive_sample_tsai(
    sample_tsai: Path,
    new_pitch: float,
    out_dir: Path,
    tag: str = "adaptive",
) -> Path:
    """Create a copy of the sample TSAI with an adjusted pitch value."""
    text = sample_tsai.read_text(encoding="utf-8")
    lines_out = []
    for line in text.splitlines():
        if line.strip().startswith("pitch"):
            lines_out.append(f"pitch = {new_pitch:.10g}")
        else:
            lines_out.append(line)
    tmp_path = out_dir / f"sample_sub16_{tag}.tsai"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return tmp_path


# -----------------------------------------------------------------------------
# Preprocess wrappers
# -----------------------------------------------------------------------------

def has_extracted_images(input_root: Path) -> bool:
    if not input_root.is_dir():
        return False
    for image_dir in input_root.iterdir():
        if image_dir.is_dir() and any(image_dir.glob("*.tif")):
            return True
    return False


def run_tgz_extraction(ctx: RunContext) -> None:
    _section("Stage A1 - Extract TGZ Archives")
    script = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "raw_images_extraction.py"
    if not script.is_file():
        raise RuntimeError(f"Missing script: {script}")

    archives: List[Path] = []
    if ctx.tgz_root.is_dir():
        archives = sorted(list(ctx.tgz_root.glob("*.tgz")) + list(ctx.tgz_root.glob("*.tar.gz")))

    if archives:
        _ok(f"Found {len(archives)} archive(s) in {ctx.tgz_root}")
        cmd = [
            sys.executable,
            str(script),
            "--tgz-dir",
            str(ctx.tgz_root),
            "--out-dir",
            str(ctx.input_root),
        ]
        if ctx.args.resume:
            cmd.append("--resume")
        else:
            cmd.append("--no-resume")
        run_cmd(cmd, dry_run=ctx.args.dry_run)
    else:
        _warn(f"No archives found in {ctx.tgz_root}")

    if not ctx.args.dry_run and not has_extracted_images(ctx.input_root):
        raise RuntimeError(
            f"No images found in {ctx.input_root}. "
            f"Place archives in {ctx.tgz_root} or populate extracted images."
        )
    _ok(f"Extraction/input check passed: {ctx.input_root}")


def run_metadata_footprints_build(ctx: RunContext) -> None:
    _section("Stage A2 - Build Footprints From Metadata")
    script = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "build_footprints_from_metadata.py"
    if not script.is_file():
        raise RuntimeError(f"Missing script: {script}")

    if not ctx.metadata_src.is_dir():
        ensure_dir(ctx.metadata_src)
        _warn(f"Metadata directory missing; created: {ctx.metadata_src}")
    txt_files = sorted(ctx.metadata_src.glob("*.txt"))
    if not txt_files:
        _warn(f"No metadata TXT files found in: {ctx.metadata_src}. Skipping metadata-footprint build stage.")
        return

    _ok(f"Metadata source files: {len(txt_files)} from {ctx.metadata_src}")
    out_dir = ctx.aux_root / DEFAULT_IM_FP_FROM_META_DIRNAME
    ensure_dir(out_dir)
    cmd = [
        sys.executable,
        str(script),
        "--metadata-dir",
        str(ctx.metadata_src),
        "--out-dir",
        str(out_dir),
    ]
    run_cmd(cmd, dry_run=ctx.args.dry_run)
    _ok(f"Metadata footprints output dir: {out_dir}")


def run_crop_rotate(ctx: RunContext) -> None:
    _section("Stage A3 - Crop/Rotate Subsets")
    script = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "crop_rotate.py"
    if not script.is_file():
        raise RuntimeError(f"Missing script: {script}")
    cmd = [
        sys.executable,
        str(script),
        "--input-root",
        str(ctx.input_root),
        "--output-root",
        str(ctx.cropped_root),
        "--magick-tmp-dir",
        str(Path(ctx.args.magick_tmp_dir).resolve()),
        "--magick-memory-limit",
        str(ctx.args.magick_memory_limit),
        "--magick-map-limit",
        str(ctx.args.magick_map_limit),
        "--magick-area-limit",
        str(ctx.args.magick_area_limit),
        "--magick-disk-limit",
        str(ctx.args.magick_disk_limit),
        "--magick-thread-limit",
        str(ctx.args.magick_thread_limit),
    ]
    if ctx.args.resume:
        cmd.append("--resume")
    else:
        cmd.append("--no-resume")
    if ctx.args.cleanup_magick_tmp:
        cmd.append("--cleanup-magick-tmp")
    else:
        cmd.append("--no-cleanup-magick-tmp")
    run_cmd(cmd, dry_run=ctx.args.dry_run)


def run_mosaic_build(ctx: RunContext) -> None:
    _section("Stage A4 - Build Mosaics + Sub16")
    script = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "mosaic_kh_images.py"
    if not script.is_file():
        raise RuntimeError(f"Missing script: {script}")
    cmd = [
        sys.executable,
        str(script),
        "--input-root",
        str(ctx.cropped_root),
        "--metadata-dir",
        str(ctx.metadata_src),
        "--output-root",
        str(ctx.mosaics_root),
        "--magick-tmp-dir",
        str(Path(ctx.args.magick_tmp_dir).resolve()),
        "--magick-memory-limit",
        str(ctx.args.magick_memory_limit),
        "--magick-map-limit",
        str(ctx.args.magick_map_limit),
        "--magick-area-limit",
        str(ctx.args.magick_area_limit),
        "--magick-disk-limit",
        str(ctx.args.magick_disk_limit),
        "--magick-thread-limit",
        str(ctx.args.magick_thread_limit),
    ]
    if ctx.args.resume:
        cmd.append("--resume")
    else:
        cmd.append("--no-resume")
    if ctx.args.cleanup_magick_tmp:
        cmd.append("--cleanup-magick-tmp")
    else:
        cmd.append("--no-cleanup-magick-tmp")
    run_cmd(cmd, dry_run=ctx.args.dry_run)


def sync_aux_files(ctx: RunContext) -> None:
    _section("Sync Aux Files")
    meta_dst = ctx.aux_root / "metadata"
    gcp_dst = ctx.aux_root / "GCPs"
    ensure_dir(meta_dst)
    ensure_dir(gcp_dst)

    metadata_src = ctx.metadata_src
    if not metadata_src.is_dir():
        _warn(f"Metadata source missing: {metadata_src}")
    else:
        src_files = sorted(metadata_src.glob("*.txt"))
        iterable = tqdm(src_files, desc="Aux metadata", unit="file") if tqdm else src_files
        copied_meta = 0
        for p in iterable:
            dst = meta_dst / p.name
            if p.resolve() == dst.resolve():
                continue
            shutil.copy2(p, dst)
            copied_meta += 1
        _ok(f"Metadata synced: {copied_meta} file(s) -> {meta_dst}")


# -----------------------------------------------------------------------------
# Pairing
# -----------------------------------------------------------------------------

def open_footprint_geom(mosaics_root: Path, image_id: str) -> ogr.Geometry:
    shp = mosaics_root / image_id / "footprint" / f"{image_id}_footprint.shp"
    if not shp.is_file():
        raise RuntimeError(f"Footprint shapefile missing: {shp}")
    ds = ogr.Open(str(shp))
    if ds is None:
        raise RuntimeError(f"Cannot open footprint: {shp}")
    lyr = ds.GetLayer(0)
    feat = lyr.GetNextFeature()
    if feat is None:
        raise RuntimeError(f"No feature in footprint: {shp}")
    geom = feat.GetGeometryRef()
    if geom is None:
        raise RuntimeError(f"No geometry in footprint: {shp}")
    out = geom.Clone()
    feat = None
    ds = None
    return out


def compute_auto_pairs(mosaics_root: Path) -> List[PairCandidate]:
    _section("Stage B1 - Auto Pairing")
    image_ids = discover_mosaic_ids(mosaics_root)
    if len(image_ids) < 2:
        raise RuntimeError("Need at least two mosaic images to auto-pair.")

    f_ids: List[str] = []
    a_ids: List[str] = []
    for image_id in image_ids:
        cam, _ = parse_cam_frame(image_id)
        if cam == "F":
            f_ids.append(image_id)
        elif cam == "A":
            a_ids.append(image_id)

    if not f_ids or not a_ids:
        raise RuntimeError("Auto pairing requires at least one F image and one A image.")

    geoms: Dict[str, ogr.Geometry] = {}
    iterable = tqdm(image_ids, desc="Load footprints", unit="image") if tqdm else image_ids
    for image_id in iterable:
        geoms[image_id] = open_footprint_geom(mosaics_root, image_id)

    candidates: List[PairCandidate] = []
    combos: List[Tuple[str, str]] = [(f, a) for f in f_ids for a in a_ids]
    iterable_combos = tqdm(combos, desc="Compute overlap", unit="pair") if tqdm else combos
    for f_id, a_id in iterable_combos:
        _, f_frame = parse_cam_frame(f_id)
        _, a_frame = parse_cam_frame(a_id)
        if f_frame == a_frame:
            continue  # reject same frame number
        g1 = geoms[f_id]
        g2 = geoms[a_id]
        inter = g1.Intersection(g2)
        if inter is None or inter.IsEmpty():
            continue
        inter_area = float(inter.Area())
        if inter_area <= 0:
            continue
        a1 = float(g1.Area())
        a2 = float(g2.Area())
        union = a1 + a2 - inter_area
        iou = inter_area / union if union > 0 else 0.0
        r1 = inter_area / a1 if a1 > 0 else 0.0
        r2 = inter_area / a2 if a2 > 0 else 0.0
        candidates.append(
            PairCandidate(
                img1=f_id,
                img2=a_id,
                overlap_area=inter_area,
                overlap_ratio1=r1,
                overlap_ratio2=r2,
                overlap_iou=iou,
            )
        )

    candidates.sort(key=lambda p: (p.overlap_iou, p.overlap_area), reverse=True)

    selected: List[PairCandidate] = []
    used_f: Set[str] = set()
    used_a: Set[str] = set()
    for p in candidates:
        if p.img1 in used_f or p.img2 in used_a:
            continue
        selected.append(p)
        used_f.add(p.img1)
        used_a.add(p.img2)
        if len(used_f) == len(f_ids) or len(used_a) == len(a_ids):
            break

    unpaired_f = [iid for iid in sorted(f_ids) if iid not in used_f]
    unpaired_a = [iid for iid in sorted(a_ids) if iid not in used_a]
    if unpaired_f:
        _warn(f"Unpaired F images ({len(unpaired_f)}): {', '.join(unpaired_f)}")
    if unpaired_a:
        _warn(f"Unpaired A images ({len(unpaired_a)}): {', '.join(unpaired_a)}")

    _ok(
        f"Auto-pairing selected {len(selected)} one-to-one pair(s) "
        f"from {len(candidates)} valid candidate(s)."
    )
    return selected


def write_pair_config(path: Path, pairs: List[PairCandidate]) -> None:
    ensure_dir(path.parent)
    payload = {
        "version": 1,
        "generated_at": datetime.now().isoformat(),
        "rules": {
            "reject_same_frame_number": True,
            "camera_combo": "F-A only",
            "selection": "one_to_one_greedy",
            "sort_order": "overlap_iou desc, overlap_area desc",
        },
        "pairs": [
            {
                "img1": p.img1,
                "img2": p.img2,
                "pair_name": p.pair_name,
                "enabled": p.enabled,
                "overlap_area": p.overlap_area,
                "overlap_ratio_img1": p.overlap_ratio1,
                "overlap_ratio_img2": p.overlap_ratio2,
                "overlap_iou": p.overlap_iou,
                "notes": p.notes,
            }
            for p in pairs
        ],
    }
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=False)
    _ok(f"Pair config written: {path}")


def load_pairs_from_config(path: Path) -> List[PairCandidate]:
    if not path.is_file():
        raise RuntimeError(
            f"Pair config not found: {path}\n"
            "Define config file, or pass manual pair with --img1 --img2."
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = data.get("pairs", [])
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"No pairs found in config: {path}")

    out: List[PairCandidate] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not row.get("enabled", True):
            continue
        img1 = str(row.get("img1", "")).strip()
        img2 = str(row.get("img2", "")).strip()
        if not img1 or not img2:
            continue
        img1, img2 = normalize_pair(img1, img2)
        cam1, fr1 = parse_cam_frame(img1)
        cam2, fr2 = parse_cam_frame(img2)
        if cam1 == cam2:
            continue
        if fr1 == fr2:
            continue
        out.append(
            PairCandidate(
                img1=img1,
                img2=img2,
                overlap_area=float(row.get("overlap_area", 0.0)),
                overlap_ratio1=float(row.get("overlap_ratio_img1", 0.0)),
                overlap_ratio2=float(row.get("overlap_ratio_img2", 0.0)),
                overlap_iou=float(row.get("overlap_iou", 0.0)),
                enabled=bool(row.get("enabled", True)),
                notes=str(row.get("notes", "")),
            )
        )

    out.sort(key=lambda p: (p.overlap_iou, p.overlap_area), reverse=True)
    _ok(f"Loaded {len(out)} enabled pair(s) from config.")
    return out


# -----------------------------------------------------------------------------
# Corner inference (refinement first, then metadata / initial footprints)
# -----------------------------------------------------------------------------

def _read_world_file(path: Path) -> Tuple[float, float, float, float, float, float]:
    vals = [ln.strip().replace(",", ".") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(vals) < 6:
        raise RuntimeError(f"Invalid world file (need 6 lines): {path}")
    a = float(vals[0])
    d = float(vals[1])
    b = float(vals[2])
    e = float(vals[3])
    c = float(vals[4])
    f = float(vals[5])
    # Convert world-file center terms to GDAL edge-based geotransform.
    ulx = c - 0.5 * a - 0.5 * b
    uly = f - 0.5 * d - 0.5 * e
    return (ulx, a, b, uly, d, e)


def _aux_to_srs(aux_path: Path) -> osr.SpatialReference:
    tree = ET.parse(aux_path)
    root = tree.getroot()
    wkid = None
    for tag in ("LatestWKID", "WKID"):
        elems = list(root.iter(tag))
        if elems:
            txt = (elems[-1].text or "").strip()
            if txt.isdigit():
                wkid = int(txt)
                break
    if wkid is not None:
        srs = osr.SpatialReference()
        if srs.ImportFromEPSG(wkid) == 0:
            return srs
    for tag in ("WKT", "WKT2"):
        elems = list(root.iter(tag))
        if elems:
            txt = (elems[-1].text or "").strip()
            if txt:
                srs = osr.SpatialReference()
                if srs.ImportFromWkt(txt) == 0:
                    return srs
    raise RuntimeError(f"Could not parse CRS from aux.xml: {aux_path}")


def _corners_from_gt(
    gt: Tuple[float, float, float, float, float, float],
    width: int,
    height: int,
    srs: osr.SpatialReference,
) -> List[Tuple[float, float]]:
    px = [(0, 0), (width, 0), (width, height), (0, height)]  # UL, UR, LR, LL
    pts = []
    for col, row in px:
        x = gt[0] + col * gt[1] + row * gt[2]
        y = gt[3] + col * gt[4] + row * gt[5]
        pts.append((x, y))

    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    src = srs.Clone()
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not src.IsSame(wgs84):
        ct = osr.CoordinateTransformation(src, wgs84)
        out: List[Tuple[float, float]] = []
        for x, y in pts:
            lon, lat, *_ = ct.TransformPoint(x, y)
            out.append((lon, lat))
        return out
    return pts


def _corners_from_gt_subwindow(
    gt: Tuple[float, float, float, float, float, float],
    xoff: int,
    yoff: int,
    xsize: int,
    ysize: int,
    srs: osr.SpatialReference,
) -> List[Tuple[float, float]]:
    """Compute UL/UR/LR/LL WGS84 corners for a pixel subwindow using affine transform."""
    px = [
        (xoff, yoff),
        (xoff + xsize, yoff),
        (xoff + xsize, yoff + ysize),
        (xoff, yoff + ysize),
    ]
    pts = []
    for col, row in px:
        x = gt[0] + col * gt[1] + row * gt[2]
        y = gt[3] + col * gt[4] + row * gt[5]
        pts.append((x, y))

    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    src = srs.Clone()
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not src.IsSame(wgs84):
        ct = osr.CoordinateTransformation(src, wgs84)
        return [(ct.TransformPoint(x, y)[0], ct.TransformPoint(x, y)[1]) for x, y in pts]
    return pts


def _fit_affine_from_corners(
    corners: List[Tuple[float, float]],
    width: int,
    height: int,
) -> Tuple[float, float, float, float, float, float]:
    """Fit a 6-parameter affine geotransform from 4 UL/UR/LR/LL corners."""
    px_coords = [(0, 0), (width, 0), (width, height), (0, height)]
    A = np.array([[1, col, row] for col, row in px_coords], dtype=float)
    bx = np.array([c[0] for c in corners], dtype=float)
    by = np.array([c[1] for c in corners], dtype=float)
    cx, _, _, _ = np.linalg.lstsq(A, bx, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, by, rcond=None)
    return (cx[0], cx[1], cx[2], cy[0], cy[1], cy[2])


def derive_tile_corners_from_mosaic(
    ctx: "RunContext",
    image_id: str,
    xoff: int,
    yoff: int,
    xsize: int,
    ysize: int,
    sub16_w: int,
    sub16_h: int,
) -> Optional[List[Tuple[float, float]]]:
    """
    Derive cam_gen corners for a sub16 tile from the mosaic's georef.

    Priority:
      1. tfwx + aux.xml (affine transform from manual georef)
      2. Full mosaic corners from metadata/footprint (bilinear interpolation)
    """
    ref_tif = (
        ctx.mosaics_root / image_id / "for_footprint_refinement"
        / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif"
    )
    tfwx = ref_tif.with_suffix(".tfwx")
    aux = Path(str(ref_tif) + ".aux.xml")

    if ref_tif.is_file() and tfwx.is_file() and aux.is_file():
        try:
            gt = _read_world_file(tfwx)
            srs = _aux_to_srs(aux)
            corners = _corners_from_gt_subwindow(gt, xoff, yoff, xsize, ysize, srs)
            _ok(f"Tile corners from tfwx for {image_id} at ({xoff},{yoff} {xsize}x{ysize})")
            return corners
        except Exception as exc:
            _warn(f"tfwx tile corners failed for {image_id}: {exc}")

    full_corners = None
    for source, getter in [
        ("metadata", lambda: corners_from_metadata(ctx.aux_root / "metadata", image_id)),
        (
            DEFAULT_IM_FP_FROM_META_DIRNAME,
            lambda: corners_from_initial_footprint(ctx.aux_root / DEFAULT_IM_FP_FROM_META_DIRNAME, image_id),
        ),
    ]:
        try:
            full_corners = getter()
        except Exception:
            full_corners = None
        if full_corners is not None:
            _ok(f"Tile corners from {source} (affine fit) for {image_id}")
            break

    if full_corners is None:
        return None

    gt = _fit_affine_from_corners(full_corners, sub16_w, sub16_h)
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    return _corners_from_gt_subwindow(gt, xoff, yoff, xsize, ysize, wgs84)


def corners_from_gis_refined_georef(
    image_id: str, aux_root: Path, mosaics_root: Path,
) -> Optional[List[Tuple[float, float]]]:
    """Read corners from aux_files/mosaic_gis_refined_georeference/<image_id>.tfwx + .aux.xml."""
    gis_dir = aux_root / "mosaic_gis_refined_georeference"
    # Try both naming conventions: <image_id>.tfwx and <image_id>_mosaic_sub16_for_footprint_refinement.tfwx
    tfwx = gis_dir / f"{image_id}.tfwx"
    aux = gis_dir / f"{image_id}.tif.aux.xml"
    if not tfwx.is_file():
        tfwx = gis_dir / f"{image_id}_mosaic_sub16_for_footprint_refinement.tfwx"
        aux = gis_dir / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif.aux.xml"
    if not tfwx.is_file() or not aux.is_file():
        return None
    # Get image dimensions from the mosaic sub16
    sub16 = mosaics_root / image_id / f"{image_id}_mosaic_sub16.tif"
    if not sub16.is_file():
        return None
    ds = gdal.Open(str(sub16), gdal.GA_ReadOnly)
    if ds is None:
        return None
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None
    gt = _read_world_file(tfwx)
    srs = _aux_to_srs(aux)
    return _corners_from_gt(gt, w, h, srs)


def corners_from_refinement_georef(image_id: str, mosaics_root: Path) -> Optional[List[Tuple[float, float]]]:
    ref_tif = (
        mosaics_root
        / image_id
        / "for_footprint_refinement"
        / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif"
    )
    tfwx = ref_tif.with_suffix(".tfwx")
    aux = Path(str(ref_tif) + ".aux.xml")
    if not ref_tif.is_file() or not tfwx.is_file() or not aux.is_file():
        return None

    ds = gdal.Open(str(ref_tif), gdal.GA_ReadOnly)
    if ds is None:
        return None
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None

    gt = _read_world_file(tfwx)
    srs = _aux_to_srs(aux)
    return _corners_from_gt(gt, w, h, srs)


def _read_metadata_kv(meta_file: Path) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for raw in meta_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        if "\t" in line:
            k, v = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            k, v = parts
        kv[k.strip().lower()] = v.strip()
    return kv


def _tile_center_seed(corners_file: Path) -> Optional[Tuple[float, float, float]]:
    """Compute cam_gen center seed (lon, lat, height) from a tile corners file."""
    try:
        lonlat_str = parse_refined_cam_line(corners_file)
        vals = [float(v) for v in lonlat_str.split()]
        if len(vals) < 8:
            return None
        lons = [vals[i] for i in range(0, 8, 2)]
        lats = [vals[i] for i in range(1, 8, 2)]
        return (sum(lons) / 4.0, sum(lats) / 4.0, DEFAULT_CAMGEN_CENTER_HEIGHT_M)
    except Exception:
        return None


def corners_from_metadata(aux_meta_dir: Path, image_id: str) -> Optional[List[Tuple[float, float]]]:
    p = aux_meta_dir / f"{image_id}.txt"
    if not p.is_file():
        return None
    kv = _read_metadata_kv(p)
    required = [
        "nw corner lat dec",
        "nw corner long dec",
        "ne corner lat dec",
        "ne corner long dec",
        "se corner lat dec",
        "se corner long dec",
        "sw corner lat dec",
        "sw corner long dec",
    ]
    if not all(k in kv for k in required):
        return None
    nw = (float(kv["nw corner long dec"]), float(kv["nw corner lat dec"]))
    ne = (float(kv["ne corner long dec"]), float(kv["ne corner lat dec"]))
    se = (float(kv["se corner long dec"]), float(kv["se corner lat dec"]))
    sw = (float(kv["sw corner long dec"]), float(kv["sw corner lat dec"]))
    return [nw, ne, se, sw]  # UL, UR, LR, LL


def metadata_center_lonlat(aux_meta_dir: Path, image_id: str) -> Optional[Tuple[float, float]]:
    p = aux_meta_dir / f"{image_id}.txt"
    if not p.is_file():
        return None
    kv = _read_metadata_kv(p)
    lon_key = "center longitude dec"
    lat_key = "center latitude dec"
    if lon_key not in kv or lat_key not in kv:
        return None
    return (float(kv[lon_key]), float(kv[lat_key]))


def corners_from_initial_footprint(aux_fp_dir: Path, image_id: str) -> Optional[List[Tuple[float, float]]]:
    shp = aux_fp_dir / f"{image_id}_footprint.shp"
    if not shp.is_file():
        alt = aux_fp_dir / f"{image_id}.shp"
        if alt.is_file():
            shp = alt
        else:
            return None
    ds = ogr.Open(str(shp))
    if ds is None:
        return None
    lyr = ds.GetLayer(0)
    feat = lyr.GetNextFeature()
    if feat is None:
        return None
    geom = feat.GetGeometryRef()
    if geom is None:
        return None
    ring = geom.GetGeometryRef(0)
    pts: List[Tuple[float, float]] = []
    if ring is not None:
        n = ring.GetPointCount()
        for i in range(n):
            x, y, _ = ring.GetPoint(i)
            pts.append((x, y))
    ds = None
    unique: List[Tuple[float, float]] = []
    for p in pts:
        if p not in unique:
            unique.append(p)
    if len(unique) < 4:
        return None
    # Footprints written by current pipeline are UL,UR,LR,LL.
    return unique[:4]


def write_camgen_corners(path: Path, image_id: str, corners: List[Tuple[float, float]], source: str) -> None:
    if len(corners) != 4:
        raise RuntimeError(f"Need 4 corners for {image_id}, got {len(corners)}")
    ul, ur, lr, ll = corners
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# image_id: {image_id}\n")
        f.write(f"# source: {source}\n")
        f.write("# order: UL_lon UL_lat UR_lon UR_lat LR_lon LR_lat LL_lon LL_lat\n")
        f.write(
            f"{ul[0]:.15f} {ul[1]:.15f} "
            f"{ur[0]:.15f} {ur[1]:.15f} "
            f"{lr[0]:.15f} {lr[1]:.15f} "
            f"{ll[0]:.15f} {ll[1]:.15f}\n"
        )


def corners_from_corners_dir(aux_root: Path, image_id: str) -> Optional[List[Tuple[float, float]]]:
    """Read cam_gen corners from data/aux_files/corners/<pair>/  (written by stage_a6)."""
    corners_root = aux_root / "corners"
    if not corners_root.is_dir():
        return None
    for pair_dir in sorted(corners_root.iterdir()):
        if not pair_dir.is_dir():
            continue
        cf = pair_dir / f"{image_id}_cam_gen_corners.txt"
        if cf.is_file():
            lonlat_str = parse_refined_cam_line(cf)
            vals = [float(v) for v in lonlat_str.split()]
            if len(vals) >= 8:
                return [(vals[i], vals[i + 1]) for i in range(0, 8, 2)]
    return None


def resolve_corners_for_image(ctx: RunContext, image_id: str, out_file: Path) -> Optional[str]:
    corner_sources = [
        ("aux_files/mosaic_gis_refined_georeference", lambda: corners_from_gis_refined_georef(image_id, ctx.aux_root, ctx.mosaics_root)),
        ("for_footprint_refinement tfwx+aux.xml", lambda: corners_from_refinement_georef(image_id, ctx.mosaics_root)),
        ("aux_files/corners", lambda: corners_from_corners_dir(ctx.aux_root, image_id)),
        ("aux_files/metadata", lambda: corners_from_metadata(ctx.aux_root / "metadata", image_id)),
        (
            f"aux_files/{DEFAULT_IM_FP_FROM_META_DIRNAME}",
            lambda: corners_from_initial_footprint(ctx.aux_root / DEFAULT_IM_FP_FROM_META_DIRNAME, image_id),
        ),
    ]

    for source, getter in corner_sources:
        try:
            corners = getter()
        except Exception as exc:
            _warn(f"Corners source failed for {image_id} from {source}: {exc}")
            corners = None
        if corners is None:
            continue
        write_camgen_corners(out_file, image_id, corners, source)
        return source
    return None


# -----------------------------------------------------------------------------
# DEM + projection helpers
# -----------------------------------------------------------------------------

def split_id(image_id: str) -> Tuple[str, str]:
    for i in range(len(image_id) - 1, -1, -1):
        if not image_id[i].isdigit():
            return image_id[:i], image_id[i:]
    return image_id, ""


def derive_pair_dem_name(img1: str, img2: str) -> str:
    p1, s1 = split_id(img1)
    p2, s2 = split_id(img2)
    if p1 != p2:
        raise RuntimeError(f"Images do not share same scene prefix: {img1} vs {img2}")
    return f"pair_{p1}_{s1}_{s2}"


def detect_utm_epsg_from_raster(raster: Path) -> str:
    ds = gdal.Open(str(raster), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster for UTM detection: {raster}")
    gt = ds.GetGeoTransform()
    w = ds.RasterXSize
    h = ds.RasterYSize
    xc = gt[0] + gt[1] * w / 2.0 + gt[2] * h / 2.0
    yc = gt[3] + gt[4] * w / 2.0 + gt[5] * h / 2.0

    srs = osr.SpatialReference()
    proj = ds.GetProjection()
    ds = None
    if proj:
        srs.ImportFromWkt(proj)
    if srs.IsProjected():
        geo = srs.CloneGeogCS()
        ct = osr.CoordinateTransformation(srs, geo)
        lon, lat, _ = ct.TransformPoint(xc, yc)
    else:
        lon, lat = xc, yc

    zone = int((lon + 180.0) / 6.0) + 1
    epsg_num = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg_num}"


def normalize_processing_srs(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    val = str(raw).strip()
    if not val:
        return None
    if val.isdigit():
        return f"EPSG:{int(val)}"
    up = val.upper()
    if up.startswith("EPSG:"):
        code = up.split(":", 1)[1].strip()
        if code.isdigit():
            return f"EPSG:{int(code)}"
    return val


def prep_pair_dem(
    ctx: RunContext,
    img1: str,
    img2: str,
    pair_paths: PairRunPaths,
) -> Tuple[Path, Path, str]:
    _step(f"Pair DEM build: {img1} x {img2}")
    script = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a7_build_dem_pair.py"
    mdir1 = ctx.mosaics_root / img1
    mdir2 = ctx.mosaics_root / img2
    pair_dem_name = derive_pair_dem_name(img1, img2)
    pair_dem = ctx.pairs_dem_root / pair_dem_name / f"{pair_dem_name}_dem.tif"
    cmd = [
        sys.executable,
        str(script),
        "--mosaic-dir-1",
        str(mdir1),
        "--mosaic-dir-2",
        str(mdir2),
        "--dem",
        str(ctx.source_dem),
        "--dem-root",
        str(ctx.pairs_dem_root),
    ]
    if ctx.args.resume and pair_dem.is_file():
        _ok(f"Resume: reuse pair DEM {pair_dem}")
        if not ctx.args.dry_run and not raster_has_valid_pixels(pair_dem):
            _warn(
                f"Resume pair DEM has no valid pixels, rebuilding: {pair_dem}"
            )
            run_cmd(cmd, dry_run=ctx.args.dry_run)
    else:
        run_cmd(cmd, dry_run=ctx.args.dry_run)

    if not ctx.args.dry_run and not pair_dem.is_file():
        raise RuntimeError(f"Pair DEM not found after build_dem_pair: {pair_dem}")
    if not ctx.args.dry_run:
        assert_dem_has_valid_pixels(pair_dem, label="Pair DEM clip", source_dem=ctx.source_dem)

    if ctx.args.processing_srs:
        epsg = normalize_processing_srs(ctx.args.processing_srs)
        if not epsg:
            raise RuntimeError("Invalid --processing-srs value.")
        _warn(f"Processing CRS override enabled: {epsg}")
    else:
        epsg = detect_utm_epsg_from_raster(pair_dem) if not ctx.args.dry_run else "EPSG:32634"

    ensure_dir(pair_paths.dem_dir)
    ref_prefix = pair_paths.dem_dir / "ref_ellipsoid.tif"
    ref_adj = pair_paths.dem_dir / "ref_ellipsoid.tif-adj.tif"
    ref_utm = pair_paths.dem_dir / "ref_utm.tif"
    ref_blur = pair_paths.dem_dir / "ref_blur.tif"

    if ctx.args.resume and is_valid_raster(ref_utm) and is_valid_raster(ref_blur):
        if not ctx.args.dry_run and (
            (not raster_has_valid_pixels(ref_utm)) or (not raster_has_valid_pixels(ref_blur))
        ):
            _warn(
                "Resume DEM prep outputs have no valid pixels; rebuilding DEM prep outputs."
            )
        else:
            _ok(f"Resume: reuse DEM prep outputs {ref_utm.name}, {ref_blur.name}")
            return ref_utm, ref_blur, epsg

    _step(f"DEM prep to ellipsoid + {epsg}")
    run_cmd(
        ["dem_geoid", "--reverse-adjustment", str(pair_dem), "-o", str(ref_prefix)],
        dry_run=ctx.args.dry_run,
    )
    if not ctx.args.dry_run and not ref_adj.is_file():
        raise RuntimeError(f"dem_geoid output missing: {ref_adj}")

    run_cmd(
        ["gdalwarp", "-overwrite", "-t_srs", epsg, "-r", "bilinear", str(ref_adj), str(ref_utm)],
        dry_run=ctx.args.dry_run,
    )
    if not ctx.args.dry_run:
        assert_dem_has_valid_pixels(ref_utm, label="Prepared DEM ref_utm", source_dem=ctx.source_dem)

    coarse = 30
    if not ctx.args.dry_run:
        ds = gdal.Open(str(ref_utm), gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"Cannot open {ref_utm} to detect pixel size.")
        gt = ds.GetGeoTransform()
        ds = None
        coarse = int(math.ceil(abs(gt[1]))) if abs(gt[1]) > 0 else 30
    run_cmd(
        [
            "gdalwarp",
            "-overwrite",
            "-tr",
            str(coarse),
            str(coarse),
            "-r",
            "bilinear",
            str(ref_utm),
            str(ref_blur),
        ],
        dry_run=ctx.args.dry_run,
    )
    if not ctx.args.dry_run:
        assert_dem_has_valid_pixels(ref_blur, label="Prepared DEM ref_blur", source_dem=ctx.source_dem)
    _ok(f"DEM prep complete: ref_utm={ref_utm} ref_blur={ref_blur} coarse_tr={coarse}m")
    return ref_utm, ref_blur, epsg


# -----------------------------------------------------------------------------
# GCP handling
# -----------------------------------------------------------------------------

GCP_SYNONYMS = {
    "id": {"id", "gcp_id", "name", "point_id"},
    "lon": {"lon", "longitude", "x", "x_lon"},
    "lat": {"lat", "latitude", "y", "y_lat"},
    "h": {"h", "height", "elev", "elevation", "z"},
    "col": {"col", "column", "sample", "pixel_x", "x_px", "xpix"},
    "row": {"row", "line", "pixel_y", "y_px", "ypix"},
}


def _find_key(row: Dict[str, str], logical: str) -> Optional[str]:
    wanted = GCP_SYNONYMS[logical]
    for k in row:
        if k.strip().lower() in wanted:
            return k
    return None


def convert_csv_to_asp_gcp(
    csv_path: Path,
    image_path: Path,
    out_path: Path,
    sigma_ll: float = 50.0,
    sigma_h: float = 50.0,
    sigma_px: float = 15.0,
) -> Path:
    txt = csv_path.read_text(encoding="utf-8", errors="ignore")
    if not txt.strip():
        raise RuntimeError(f"Empty GCP CSV: {csv_path}")

    sniff = csv.Sniffer()
    try:
        dialect = sniff.sniff(txt[:4096], delimiters=",;\t")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","

    reader = csv.DictReader(txt.splitlines(), delimiter=delim)
    if not reader.fieldnames:
        raise RuntimeError(f"CSV has no header; unsupported for auto conversion: {csv_path.name}")

    rows = list(reader)
    if not rows:
        raise RuntimeError(f"No data rows in GCP CSV: {csv_path.name}")

    # Validate required semantic keys
    probe = {k: "" for k in reader.fieldnames}
    required_keys = ["lon", "lat", "h", "col", "row"]
    if any(_find_key(probe, r) is None for r in required_keys):
        raise RuntimeError(
            f"Unsupported CSV schema for {csv_path.name}. "
            f"Need headers for lon, lat, height, col, row."
        )

    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# Auto-converted from {csv_path}\n")
        f.write("# id lat lon h sigma_lat sigma_lon sigma_h image_path col row sigma_col sigma_row\n")
        idx = 1
        for row in rows:
            id_key = _find_key(row, "id")
            lon_key = _find_key(row, "lon")
            lat_key = _find_key(row, "lat")
            h_key = _find_key(row, "h")
            col_key = _find_key(row, "col")
            row_key = _find_key(row, "row")
            assert lon_key and lat_key and h_key and col_key and row_key

            pid_raw = row[id_key] if id_key else ""
            pid = int(pid_raw) if pid_raw and pid_raw.strip().isdigit() else idx
            lon = float(row[lon_key])
            lat = float(row[lat_key])
            hgt = float(row[h_key])
            col = float(row[col_key])
            row_px = float(row[row_key])
            f.write(
                f"{pid} {lat:.12f} {lon:.12f} {hgt:.6f} "
                f"{sigma_ll:.6f} {sigma_ll:.6f} {sigma_h:.6f} "
                f"{image_path} {col:.6f} {row_px:.6f} {sigma_px:.6f} {sigma_px:.6f}\n"
            )
            idx += 1
    return out_path


def discover_gcp_files_for_pair(
    ctx: RunContext,
    img1: str,
    img2: str,
    img1_sub16: Path,
    img2_sub16: Path,
    out_dir: Path,
) -> List[Path]:
    """Discover and convert GCP files for the pair. Requires --use-gcp (set by orchestrator prompt)."""
    if not ctx.args.use_gcp:
        return []

    gcp_root = ctx.gcp_root
    if not gcp_root.is_dir():
        _warn(f"GCP root not found (skipping GCP): {gcp_root}")
        return []

    ensure_dir(out_dir)
    found: List[Path] = []
    for image_id, image_path in [(img1, img1_sub16), (img2, img2_sub16)]:
        candidates: List[Path] = []
        candidates.extend(sorted(gcp_root.glob(f"{image_id}*.gcp")))
        candidates.extend(sorted((gcp_root / image_id).glob("*.gcp")) if (gcp_root / image_id).is_dir() else [])
        if candidates:
            found.append(candidates[0])
            _ok(f"GCP found for {image_id}: {candidates[0]}")
            continue

        csv_candidates: List[Path] = []
        csv_candidates.extend(sorted(gcp_root.glob(f"{image_id}*.csv")))
        csv_candidates.extend(sorted((gcp_root / image_id).glob("*.csv")) if (gcp_root / image_id).is_dir() else [])
        if csv_candidates:
            csv_path = csv_candidates[0]
            try:
                out_gcp = out_dir / f"{image_id}.gcp"
                convert_csv_to_asp_gcp(csv_path, image_path, out_gcp)
                found.append(out_gcp)
                _ok(f"GCP CSV converted for {image_id}: {csv_path} -> {out_gcp}")
            except Exception as exc:
                _warn(f"GCP CSV for {image_id} not usable ({csv_path.name}): {exc}")
            continue

        _warn(f"No GCP found for {image_id} in {gcp_root}")
    return found


# -----------------------------------------------------------------------------
# Post-BA camera translation using measured GCPs
# -----------------------------------------------------------------------------

def _geodetic_to_ecef(lon_deg: float, lat_deg: float, h: float) -> np.ndarray:
    """Convert geodetic (WGS84) lon/lat/h to ECEF XYZ."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2 * f - f * f
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    x = (N + h) * np.cos(lat) * np.cos(lon)
    y = (N + h) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - e2) + h) * np.sin(lat)
    return np.array([x, y, z])


def _ecef_to_geodetic(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert ECEF XYZ to geodetic (WGS84) lon/lat/h."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2 * f - f * f
    lon = np.degrees(np.arctan2(y, x))
    p = np.sqrt(x ** 2 + y ** 2)
    lat = np.degrees(np.arctan2(z, p * (1 - e2)))
    for _ in range(10):
        N = a / np.sqrt(1 - e2 * np.sin(np.radians(lat)) ** 2)
        lat = np.degrees(np.arctan2(z + e2 * N * np.sin(np.radians(lat)), p))
    h = p / np.cos(np.radians(lat)) - N
    return lon, lat, h


def _parse_gcp_ground_coords(gcp_file: Path) -> List[Tuple[int, float, float, float]]:
    """Parse ASP .gcp file, return list of (id, lon, lat, h)."""
    points = []
    for line in gcp_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        pid = int(parts[0])
        lat = float(parts[1])
        lon = float(parts[2])
        h = float(parts[3])
        points.append((pid, lon, lat, h))
    return points


def _parse_gcp_with_pixels(gcp_file: Path) -> List[Dict[str, Any]]:
    """Parse ASP .gcp file, return list of dicts with ground coords AND pixel positions."""
    import re as _re
    points = []
    for line in gcp_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        # Format: id lat lon h sigma_lat sigma_lon sigma_h image_path col row sigma_col sigma_row
        if len(parts) < 12:
            continue
        points.append({
            "pid": int(parts[0]),
            "lat": float(parts[1]),
            "lon": float(parts[2]),
            "h": float(parts[3]),
            "image": parts[7],
            "col": float(parts[8]),
            "row": float(parts[9]),
        })
    return points


def _create_nogeot_vrt(src_tif: Path, out_vrt: Path) -> Path:
    """Create a VRT referencing src_tif but with geotransform and SRS stripped.

    This allows mapproject to process a sub16 image that has world-file
    georeference (which mapproject would otherwise reject as 'already map-projected').
    """
    import xml.etree.ElementTree as ET

    gdal.Translate(str(out_vrt), str(src_tif), format="VRT")
    tree = ET.parse(str(out_vrt))
    root = tree.getroot()
    for tag in ("GeoTransform", "SRS"):
        for elem in root.findall(tag):
            root.remove(elem)
    tree.write(str(out_vrt), xml_declaration=True, encoding="UTF-8")
    return out_vrt


def _project_pixels_via_mapproject(
    sub16_image: Path,
    cam_tsai: Path,
    dem: Path,
    epsg: str,
    pixels: List[Tuple[float, float]],
    tmp_dir: Path,
    tr: float = 12.0,
    dry_run: bool = False,
) -> List[Optional[Tuple[float, float]]]:
    """Project a list of sub16 pixel positions to ground (east, north) using mapproject.

    Creates a marker image with bright dots at each pixel position,
    mapprojects it using the given camera, then locates the markers
    in the output to determine precise ground coordinates.

    Returns list of (east, north) in the given EPSG, or None for failed pixels.
    """
    ensure_dir(tmp_dir)

    # 1) Read sub16 dimensions
    sub_ds = gdal.Open(str(sub16_image), gdal.GA_ReadOnly)
    sub_w, sub_h = sub_ds.RasterXSize, sub_ds.RasterYSize
    sub_ds = None

    # 2) Create marker image — all zeros with 255-valued 5×5 patches at each GCP
    marker_arr = np.zeros((sub_h, sub_w), dtype=np.uint8)
    marker_radius = 2  # 5×5 patch
    for col, row in pixels:
        ic, ir = int(round(col)), int(round(row))
        r0 = max(0, ir - marker_radius)
        r1 = min(sub_h, ir + marker_radius + 1)
        c0 = max(0, ic - marker_radius)
        c1 = min(sub_w, ic + marker_radius + 1)
        marker_arr[r0:r1, c0:c1] = 255

    marker_tif = tmp_dir / "marker.tif"
    drv = gdal.GetDriverByName("GTiff")
    out_ds = drv.Create(str(marker_tif), sub_w, sub_h, 1, gdal.GDT_Byte,
                        options=["COMPRESS=LZW", "TILED=YES"])
    out_ds.GetRasterBand(1).WriteArray(marker_arr)
    out_ds.GetRasterBand(1).SetNoDataValue(0)
    out_ds.FlushCache()
    out_ds = None
    del marker_arr

    # 3) Mapproject the marker image (no projwin — full footprint)
    marker_map = tmp_dir / "marker_map.tif"
    cmd = [
        "mapproject", "--tr", f"{tr}", "--t_srs", epsg,
        "-t", "opticalbar",
        str(dem), str(marker_tif), str(cam_tsai), str(marker_map),
    ]
    print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET}{_cmd_str(cmd)}")
    if dry_run:
        return [None] * len(pixels)
    rc = subprocess.run(cmd, capture_output=True, text=True)
    if rc.returncode != 0:
        _warn(f"  Marker mapproject failed: {rc.stderr[-300:]}")
        return [None] * len(pixels)

    # 4) Read the marker mapproject output and locate bright patches
    map_ds = gdal.Open(str(marker_map), gdal.GA_ReadOnly)
    if map_ds is None:
        return [None] * len(pixels)
    gt = map_ds.GetGeoTransform()
    map_arr = map_ds.GetRasterBand(1).ReadAsArray()
    map_ds = None

    results: List[Optional[Tuple[float, float]]] = []
    # For each GCP, find the connected component nearest to expected position
    from scipy import ndimage

    labeled, n_labels = ndimage.label(map_arr > 128)

    # Build centroid map for each label
    centroids: Dict[int, Tuple[float, float]] = {}
    for lbl in range(1, n_labels + 1):
        ys, xs = np.where(labeled == lbl)
        centroids[lbl] = (float(np.mean(xs)), float(np.mean(ys)))

    for col, row in pixels:
        if n_labels == 0:
            results.append(None)
            continue

        # Estimate rough mapproject position using fractional position for matching
        frac_x = col / max(sub_w - 1, 1)
        # Find the label whose centroid x-fraction is closest
        best_lbl = None
        best_dist = float("inf")
        mw = map_arr.shape[1]
        for lbl, (cx, cy) in centroids.items():
            lbl_frac_x = cx / max(mw - 1, 1)
            d = abs(lbl_frac_x - frac_x)
            if d < best_dist:
                best_dist = d
                best_lbl = lbl

        if best_lbl is None:
            results.append(None)
            continue

        cx, cy = centroids[best_lbl]
        # Convert pixel centroid to ground coordinates
        east = gt[0] + cx * gt[1] + cy * gt[2]
        north = gt[3] + cx * gt[4] + cy * gt[5]
        results.append((east, north))

    return results


def compute_gcp_translation(
    gcp_files: List[Path],
    camera_map: Dict[str, Path],
    sub16_map: Dict[str, Path],
    dem: Path,
    epsg: str,
    tmp_dir: Path,
    tr: float = 12.0,
    dry_run: bool = False,
) -> Optional[np.ndarray]:
    """Compute mean ECEF translation by mapprojecting GCP marker pixels.

    For each image with measured GCPs, creates a marker image with bright dots
    at GCP pixel positions, mapprojects it through the camera model, and compares
    where the markers land vs the true GCP ground positions.

    Returns the ECEF offset vector to ADD to iC, or None on failure.

    Args:
        gcp_files: list of .gcp files with measured GCPs (not corner GCPs)
        camera_map: {image_id: camera_tsai_path} for each image
        sub16_map: {image_id: sub16_image_path} for each image
        dem: reference DEM for mapproject
        epsg: EPSG code (e.g. "EPSG:2100" or "2100")
        tmp_dir: directory for temporary marker images
        tr: mapproject output resolution in meters
        dry_run: if True, skip actual mapproject calls
    """
    # Set up CRS transforms
    epsg_int = int(str(epsg).replace("EPSG:", "").strip())
    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(epsg_int)
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)
    from_wgs84 = osr.CoordinateTransformation(dst_srs, src_srs)
    to_wgs84 = osr.CoordinateTransformation(src_srs, dst_srs)

    # Group GCPs by image
    gcps_by_image: Dict[str, List[Dict[str, Any]]] = {}
    for gf in gcp_files:
        for gcp in _parse_gcp_with_pixels(gf):
            image_path = Path(gcp["image"])
            matched_id = None
            for img_id in camera_map:
                if img_id in image_path.name:
                    matched_id = img_id
                    break
            if matched_id is None:
                _warn(f"  No camera found for GCP {gcp['pid']} image {image_path.name}")
                continue
            gcps_by_image.setdefault(matched_id, []).append(gcp)

    offsets_ecef = []

    for img_id, gcps in gcps_by_image.items():
        cam_tsai = camera_map[img_id]
        sub16 = sub16_map[img_id]
        img_tmp = tmp_dir / img_id
        ensure_dir(img_tmp)

        pixels = [(g["col"], g["row"]) for g in gcps]
        _ok(f"  Projecting {len(pixels)} GCP pixel(s) for {img_id} via marker mapproject")

        projected = _project_pixels_via_mapproject(
            sub16_image=sub16,
            cam_tsai=cam_tsai,
            dem=dem,
            epsg=epsg,
            pixels=pixels,
            tmp_dir=img_tmp,
            tr=tr,
            dry_run=dry_run,
        )

        for gcp, proj in zip(gcps, projected):
            if proj is None:
                _warn(f"  GCP {gcp['pid']} ({img_id}): projection failed, skipping")
                continue

            proj_east, proj_north = proj

            # True GCP → projected CRS
            true_lon, true_lat, true_h = gcp["lon"], gcp["lat"], gcp["h"]
            true_pt = from_wgs84.TransformPoint(true_lat, true_lon)
            if abs(true_pt[0]) > 180:
                true_east, true_north = true_pt[0], true_pt[1]
            else:
                true_east, true_north = true_pt[1], true_pt[0]

            de = true_east - proj_east
            dn = true_north - proj_north
            dist = np.sqrt(de ** 2 + dn ** 2)
            _ok(f"  GCP {gcp['pid']} ({img_id}): ΔE={de:+.1f}m, ΔN={dn:+.1f}m, dist={dist:.1f}m")

            # Convert projected and true positions to WGS84 → ECEF for offset
            proj_pt = to_wgs84.TransformPoint(proj_east, proj_north)
            if abs(proj_pt[0]) > 90:
                proj_lon, proj_lat = proj_pt[0], proj_pt[1]
            else:
                proj_lat, proj_lon = proj_pt[0], proj_pt[1]

            true_ecef = _geodetic_to_ecef(true_lon, true_lat, true_h)
            proj_ecef = _geodetic_to_ecef(proj_lon, proj_lat, true_h)
            offset = true_ecef - proj_ecef
            offsets_ecef.append(offset)

    if not offsets_ecef:
        _warn("No GCP offsets could be computed for post-translation.")
        return None

    mean_offset = np.mean(offsets_ecef, axis=0)
    offset_m = np.linalg.norm(mean_offset)

    _ok(f"Post-translate: {len(offsets_ecef)} GCP measurement(s)")
    _ok(f"  Mean ECEF offset: ({mean_offset[0]:+.2f}, {mean_offset[1]:+.2f}, {mean_offset[2]:+.2f}) m, "
        f"norm = {offset_m:.1f} m")

    if offset_m < 1.0:
        _warn(f"  Offset is < 1m ({offset_m:.2f}m). Translation may not be needed.")

    return mean_offset


def apply_camera_translation(cam_path: Path, offset_ecef: np.ndarray, out_path: Path) -> Path:
    """Read a TSAI camera file, shift iC by offset_ecef, write to out_path."""
    text = cam_path.read_text(encoding="utf-8")
    lines_out = []
    for line in text.splitlines():
        if line.strip().startswith("iC ="):
            parts = line.split("=")[1].strip().split()
            iC = np.array([float(x) for x in parts])
            iC_new = iC + offset_ecef
            lines_out.append(f"iC = {iC_new[0]:.10f} {iC_new[1]:.10f} {iC_new[2]:.10f}")
            _ok(f"  iC shifted: [{iC[0]:.2f}, {iC[1]:.2f}, {iC[2]:.2f}] -> "
                f"[{iC_new[0]:.2f}, {iC_new[1]:.2f}, {iC_new[2]:.2f}]")
        else:
            lines_out.append(line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return out_path


# -----------------------------------------------------------------------------
# BA camera refinement stages
# -----------------------------------------------------------------------------

def _make_sample_tsai_with_tilt(sample_tsai: Path, forward_tilt: float, out_dir: Path) -> Path:
    """Create a temporary copy of the sample TSAI with the given forward_tilt value."""
    text = sample_tsai.read_text(encoding="utf-8")
    lines_out = []
    for line in text.splitlines():
        if line.strip().startswith("forward_tilt"):
            lines_out.append(f"forward_tilt = {forward_tilt:.10g}")
        else:
            lines_out.append(line)
    tag = "aft" if forward_tilt < 0 else "fwd"
    tmp_path = out_dir / f"sample_sub16_{tag}.tsai"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return tmp_path


def run_cam_gen(
    image_sub16: Path,
    corners_file: Path,
    sample_tsai: Path,
    ref_utm: Path,
    out_cam: Path,
    out_gcp: Path,
    camera_center_llh: Optional[Tuple[float, float, float]] = None,
    cam_ctr_weight: float = 0.0,
    image_id: Optional[str] = None,
    *,
    dry_run: bool,
) -> None:
    # Use sample TSAI as-is (forward_tilt=0 per ASP 8.28 documentation)
    if image_id is not None:
        _step(f"cam_gen {image_id} (forward_tilt from sample: 0)")
    lonlat = parse_refined_cam_line(corners_file)
    cmd = [
        "cam_gen",
        "--camera-type",
        "opticalbar",
        "--refine-camera",
        "--sample-file",
        str(sample_tsai),
        "--lon-lat-values",
        lonlat,
        "--gcp-file",
        str(out_gcp),
        "--gcp-std",
        "10000",
        "--reference-dem",
        str(ref_utm),
        str(image_sub16),
        "-o",
        str(out_cam),
    ]
    if camera_center_llh is not None:
        lon, lat, hgt = camera_center_llh
        cmd.extend(["--camera-center-llh", f"{lon:.12f}", f"{lat:.12f}", f"{hgt:.3f}"])
        if cam_ctr_weight > 0:
            cmd.extend(["--cam-ctr-weight", f"{cam_ctr_weight:.6g}"])
    run_cmd(cmd, dry_run=dry_run)


def run_mapproject(
    ref_dem: Path,
    image_sub16: Path,
    cam_tsai: Path,
    out_tif: Path,
    epsg: str,
    tr: float,
    *,
    dry_run: bool,
) -> None:
    cmd = [
        "mapproject",
        "--tr",
        f"{tr}",
        "--t_srs",
        epsg,
        "-t",
        "opticalbar",
        str(ref_dem),
        str(image_sub16),
        str(cam_tsai),
        str(out_tif),
    ]
    run_cmd(cmd, dry_run=dry_run)


def generate_val_quicklook(
    val_tif: Path,
    *,
    max_width: int = 1200,
    dry_run: bool = False,
) -> Optional[Path]:
    """Create a small georeferenced JPEG quicklook from a mapproject validation TIF.

    Output is placed next to the input with ``_ql.jpg`` suffix.  The quicklook
    preserves the geotransform and CRS so it can be opened directly in a GIS.
    Returns the output path, or *None* on skip / error.
    """
    if dry_run or not val_tif.is_file():
        return None
    out = val_tif.with_name(val_tif.stem + "_ql.jpg")
    if out.is_file():
        return out  # already exists
    try:
        ds = gdal.Open(str(val_tif), gdal.GA_ReadOnly)
        if ds is None:
            return None
        src_w = ds.RasterXSize
        ds = None
        if src_w <= max_width:
            pct = 100
        else:
            pct = max(1, int(round(max_width / src_w * 100)))
        run_cmd([
            "gdal_translate", "-q",
            "-of", "JPEG",
            "-co", "QUALITY=75",
            "-outsize", f"{pct}%", f"{pct}%",
            str(val_tif), str(out),
        ], dry_run=False)
        if out.is_file():
            _ok(f"Quicklook: {out.name} ({pct}% scale)")
        return out if out.is_file() else None
    except Exception as exc:
        _warn(f"Quicklook generation failed for {val_tif.name}: {exc}")
        return None


def generate_val_quicklooks(
    val_dir: Path,
    *,
    max_width: int = 1200,
    dry_run: bool = False,
) -> None:
    """Generate quicklooks for all .tif in a validation directory."""
    if dry_run or not val_dir.is_dir():
        return
    for tif in sorted(val_dir.glob("*.tif")):
        if tif.stem.endswith("_ql"):
            continue
        generate_val_quicklook(tif, max_width=max_width, dry_run=dry_run)


# -----------------------------------------------------------------------------
# Stereo + dem2gcp pipeline (between BA pass1 and pass2)
# -----------------------------------------------------------------------------

def _get_raster_extent(path: Path) -> Tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) for a georeferenced raster."""
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize
    ds = None
    x0, x1 = gt[0], gt[0] + w * gt[1]
    y0, y1 = gt[3] + h * gt[5], gt[3]
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def run_stereo_pass1(
    *,
    map1: Path,
    map2: Path,
    sub1: Path,
    sub2: Path,
    cam1: Path,
    cam2: Path,
    ref_dem: Path,
    out_prefix: Path,
    num_matches_from_disp: int = 100000,
    dry_run: bool = False,
) -> None:
    """Run parallel_stereo on pass1 mapprojected images to produce point cloud."""
    _step("parallel_stereo (pass1 cameras, mapprojected sub16)")
    cmd = [
        "parallel_stereo",
        "--stereo-algorithm", "asp_mgm",
        "--subpixel-mode", "9",
        "--num-matches-from-disparity", str(num_matches_from_disp),
        str(map1), str(map2),
        str(cam1), str(cam2),
        str(out_prefix),
        str(ref_dem),
    ]
    run_cmd(cmd, dry_run=dry_run)


def _get_valid_data_extent(path: Path) -> Optional[Tuple[float, float, float, float]]:
    """Return (xmin, ymin, xmax, ymax) covering only valid (non-nodata) pixels.

    Uses GDAL to scan the raster band for the bounding box of valid data.
    Returns None if the raster has no valid pixels.
    """
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return None
    band = ds.GetRasterBand(1)
    nd = band.GetNoDataValue()
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize

    # Read the full band as an array and find the valid-data pixel bbox
    arr = band.ReadAsArray()
    ds = None
    if arr is None:
        return None

    if nd is not None:
        valid = ~np.isnan(arr) & (arr != nd)
    else:
        valid = ~np.isnan(arr)

    rows, cols = np.where(valid)
    if len(rows) == 0:
        return None

    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1

    # Convert pixel bbox to geo coords
    xmin = gt[0] + c0 * gt[1]
    xmax = gt[0] + c1 * gt[1]
    ymax = gt[3] + r0 * gt[5]
    ymin = gt[3] + r1 * gt[5]

    return (min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax))


def run_dem2gcp_pipeline(
    *,
    stereo_prefix: Path,
    ba_prefix: Path,
    sub1: Path,
    sub2: Path,
    cam1: Path,
    cam2: Path,
    ref_utm: Path,
    dem2gcp_dir: Path,
    epsg: str,
    dem_tr: float,
    max_num_gcp: int = 20000,
    gcp_sigma: float = 1.0,
    max_disp: float = -1.0,
    dry_run: bool = False,
) -> Optional[Path]:
    """Run point2dem + hillshade + correlator stereo + dem2gcp. Returns GCP path or None."""
    ensure_dir(dem2gcp_dir)
    pc_file = Path(f"{stereo_prefix}-PC.tif")

    # Step 1: point2dem
    warped_dem = dem2gcp_dir / "warped-DEM.tif"
    _step("point2dem (stereo pass1 point cloud)")
    run_cmd([
        "point2dem",
        "--t_srs", epsg,
        "--tr", str(dem_tr),
        "--errorimage",
        "-o", str(dem2gcp_dir / "warped"),
        str(pc_file),
    ], dry_run=dry_run)

    if not dry_run and not warped_dem.is_file():
        _warn("point2dem produced no DEM — skipping dem2gcp")
        return None

    # Step 2: Regrid reference DEM to match warped DEM extent
    ref_regrid = dem2gcp_dir / "ref_regrid.tif"
    if not dry_run:
        xmin, ymin, xmax, ymax = _get_raster_extent(warped_dem)
        te_str = f"{xmin} {ymin} {xmax} {ymax}"
    else:
        te_str = "0 0 1 1"
    _step("gdalwarp (regrid reference DEM to warped DEM extent)")
    run_cmd([
        "gdalwarp", "-overwrite",
        "-tr", str(dem_tr), str(dem_tr),
        "-t_srs", epsg,
        "-te", *te_str.split(),
        "-r", "cubicspline",
        str(ref_utm), str(ref_regrid),
    ], dry_run=dry_run)

    # Step 3: Hillshade both DEMs
    warped_hill = dem2gcp_dir / "warped_hill.tif"
    ref_hill = dem2gcp_dir / "ref_hill.tif"
    _step("hillshade (warped + reference DEMs)")
    run_cmd([
        "gdaldem", "hillshade", "-multidirectional", "-compute_edges",
        str(warped_dem), str(warped_hill),
    ], dry_run=dry_run)
    run_cmd([
        "gdaldem", "hillshade", "-multidirectional", "-compute_edges",
        str(ref_regrid), str(ref_hill),
    ], dry_run=dry_run)

    # Step 3b: Crop hillshades to valid-data extent of the warped DEM.
    # The warped DEM often covers only a fraction of the grid (e.g. 12%),
    # leaving vast nodata regions where the correlator wastes IP budget.
    if not dry_run:
        valid_ext = _get_valid_data_extent(warped_dem)
        if valid_ext is not None:
            vx0, vy0, vx1, vy1 = valid_ext
            _step(f"Crop hillshades to valid-data extent ({vx1-vx0:.0f}×{vy1-vy0:.0f} m)")
            warped_hill_crop = dem2gcp_dir / "warped_hill_crop.tif"
            ref_hill_crop = dem2gcp_dir / "ref_hill_crop.tif"
            for src, dst in [(warped_hill, warped_hill_crop), (ref_hill, ref_hill_crop)]:
                run_cmd([
                    "gdal_translate", "-q",
                    "-projwin", str(vx0), str(vy1), str(vx1), str(vy0),
                    str(src), str(dst),
                ], dry_run=False)
            if warped_hill_crop.is_file() and ref_hill_crop.is_file():
                warped_hill = warped_hill_crop
                ref_hill = ref_hill_crop
                _ok("Hillshades cropped to valid-data extent")
            else:
                _warn("Crop failed; using full hillshades")

    # Step 4: Correlator-mode stereo (hillshade disparity)
    warp_prefix = dem2gcp_dir / "warp" / "run"
    ensure_dir(warp_prefix.parent)
    _step("correlator-mode stereo (hillshade pair → disparity)")
    try:
        run_cmd([
            "parallel_stereo",
            "--correlator-mode",
            "--stereo-algorithm", "asp_mgm",
            "--subpixel-mode", "9",
            "--ip-per-tile", "500",
            "--min-num-ip", "5",
            str(warped_hill), str(ref_hill),
            str(warp_prefix),
        ], dry_run=dry_run)
    except subprocess.CalledProcessError as exc:
        _warn(f"Correlator stereo failed (exit {exc.returncode}) — skipping dem2gcp")
        return None

    disp_file = Path(f"{warp_prefix}-F.tif")
    if not dry_run and not disp_file.is_file():
        _warn("Correlator stereo produced no disparity — skipping dem2gcp")
        return None

    # Step 5: dem2gcp
    # --clean-match-files-prefix must point to BA prefix (produces *-clean.match),
    # NOT stereo prefix (stereo only produces *-disp-*.match and *-L__R.match)
    out_gcp = dem2gcp_dir / "dem2gcp.gcp"
    _step("dem2gcp (generate GCPs from DEM comparison)")
    cmd = [
        "dem2gcp",
        "--warped-dem", str(warped_dem),
        "--ref-dem", str(ref_regrid),
        "--warped-to-ref-disparity", str(disp_file),
        "--left-image", str(sub1),
        "--right-image", str(sub2),
        "--left-camera", str(cam1),
        "--right-camera", str(cam2),
        "--clean-match-files-prefix", str(ba_prefix),
        "--max-num-gcp", str(max_num_gcp),
        "--gcp-sigma", str(gcp_sigma),
        "--output-gcp", str(out_gcp),
    ]
    if max_disp > 0:
        cmd.extend(["--max-disp", str(max_disp)])
    try:
        run_cmd(cmd, dry_run=dry_run)
    except subprocess.CalledProcessError as exc:
        _warn(f"dem2gcp failed (exit {exc.returncode}) — skipping dense GCPs")
        return None

    if not dry_run and not is_nonempty_file(out_gcp):
        _warn("dem2gcp produced no GCPs")
        return None

    # Count GCPs
    if not dry_run:
        n = sum(1 for ln in out_gcp.read_text().splitlines() if ln.strip() and not ln.startswith("#"))
        _ok(f"dem2gcp generated {n} GCPs → {out_gcp.name}")

    return out_gcp


def _find_ba_log(prefix: Path) -> Optional[Path]:
    parent = prefix.parent
    logs = sorted(parent.glob(f"{prefix.name}-log-bundle_adjust-*.txt"))
    return logs[-1] if logs else None


def find_refined_cam(ba_dir: Path, prefix_name: str, image_id: str) -> Path:
    # Typical names:
    # pass1: run-<image_id>.tsai
    # pass2: run-run-<image_id>.tsai
    candidates = sorted(ba_dir.glob(f"{prefix_name}*{image_id}*.tsai"))
    if not candidates:
        raise RuntimeError(f"Cannot find refined camera for {image_id} in {ba_dir}")
    # pick shortest candidate (least ambiguous)
    candidates.sort(key=lambda p: len(p.name))
    return candidates[0]


def run_ba_pass(
    *,
    pass_name: str,
    img1_sub16: Path,
    img2_sub16: Path,
    cam1: Path,
    cam2: Path,
    gcp_files: List[Path],
    map1: Path,
    map2: Path,
    ref_blur: Path,
    ref_utm: Path,
    out_prefix: Path,
    pass2_intrinsics: bool,
    strong_pass2_intrinsics: bool,
    camera_weight: Optional[float] = None,
    pass2_intrinsics_override: Optional[str] = None,
    dry_run: bool = False,
) -> None:
    cmd = [
        "bundle_adjust",
        str(img1_sub16),
        str(img2_sub16),
        str(cam1),
        str(cam2),
    ]
    cmd.extend([str(g) for g in gcp_files])
    cmd.extend(
        [
            "--mapprojected-data",
            f"{map1} {map2} {ref_blur}",
            "--inline-adjustments",
            "--heights-from-dem",
            str(ref_utm),
            "--heights-from-dem-uncertainty",
            "10000",
            "--ip-per-image",
            "100000",
            "--ip-inlier-factor",
            "1000",
            "--remove-outliers-params",
            "75 3 1000 1000",
            "--num-iterations",
            "250",
        ]
    )
    if camera_weight is not None:
        cmd.extend(["--camera-weight", str(camera_weight)])
    if pass2_intrinsics:
        if pass2_intrinsics_override:
            intrinsics_to_float = pass2_intrinsics_override
        elif strong_pass2_intrinsics:
            intrinsics_to_float = "focal_length optical_center other_intrinsics"
        else:
            intrinsics_to_float = "other_intrinsics"
        cmd.extend(
            [
                "--solve-intrinsics",
                "--intrinsics-to-float",
                intrinsics_to_float,
                "--intrinsics-to-share",
                "none",
            ]
        )
    cmd.extend(["-o", str(out_prefix)])
    _step(f"Bundle adjust {pass_name}")
    run_cmd(cmd, dry_run=dry_run)


# -----------------------------------------------------------------------------
# BA reporting
# -----------------------------------------------------------------------------

def parse_ba_termination(log_file: Optional[Path]) -> Tuple[str, str]:
    if log_file is None or not log_file.is_file():
        return "UNKNOWN", "Log not found"
    txt = log_file.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Termination:\s+([A-Z_]+)\s+\((.*?)\)", txt, flags=re.DOTALL)
    if not m:
        return "UNKNOWN", "Termination not found in log"
    return m.group(1).strip(), " ".join(m.group(2).split())


def parse_ba_cost(log_file: Optional[Path]) -> Tuple[Optional[float], Optional[float]]:
    if log_file is None or not log_file.is_file():
        return None, None
    txt = log_file.read_text(encoding="utf-8", errors="ignore")
    m0 = re.search(r"Cost:\s*[\r\n]+Initial\s+([0-9eE+\-.]+)", txt)
    m1 = re.search(r"Cost:\s*[\r\n]+Initial\s+[0-9eE+\-.]+[\r\n]+Final\s+([0-9eE+\-.]+)", txt)
    i = float(m0.group(1)) if m0 else None
    f = float(m1.group(1)) if m1 else None
    return i, f


def parse_residual_stats(path: Path) -> List[Tuple[str, float, float, int]]:
    if not path.is_file():
        return []
    out: List[Tuple[str, float, float, int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4:
            continue
        img = Path(parts[0]).name
        mean = float(parts[1])
        med = float(parts[2])
        cnt = int(float(parts[3]))
        out.append((img, mean, med, cnt))
    return out


def write_ba_report(
    out_md: Path,
    pair_name: str,
    pass1_prefix: Path,
    pass2_prefix: Path,
    used_gcp_files: List[Path],
    epsg: str,
    pass3_prefix: Optional[Path] = None,
    gcp_files_pass3: Optional[List[Path]] = None,
) -> None:
    p1_log = _find_ba_log(pass1_prefix)
    p2_log = _find_ba_log(pass2_prefix)
    p1_term, p1_term_desc = parse_ba_termination(p1_log)
    p2_term, p2_term_desc = parse_ba_termination(p2_log)
    p1_i, p1_f = parse_ba_cost(p1_log)
    p2_i, p2_f = parse_ba_cost(p2_log)

    p1_stats = parse_residual_stats(pass1_prefix.parent / f"{pass1_prefix.name}-final_residuals_stats.txt")
    p2_stats = parse_residual_stats(pass2_prefix.parent / f"{pass2_prefix.name}-final_residuals_stats.txt")

    p3_log = _find_ba_log(pass3_prefix) if pass3_prefix else None
    p3_term, p3_term_desc = parse_ba_termination(p3_log) if p3_log else ("SKIPPED", "pass3 not run")
    p3_i, p3_f = parse_ba_cost(p3_log) if p3_log else (None, None)
    p3_stats = parse_residual_stats(pass3_prefix.parent / f"{pass3_prefix.name}-final_residuals_stats.txt") if pass3_prefix and pass3_prefix.parent.is_dir() else None

    ensure_dir(out_md.parent)
    lines: List[str] = []
    lines.append(f"# BA Report - {pair_name}")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().isoformat()}")
    lines.append(f"- Working CRS: {epsg}")
    lines.append(f"- Pass 1 prefix: `{pass1_prefix}`")
    lines.append(f"- Pass 2 prefix: `{pass2_prefix}`")
    if pass3_prefix:
        lines.append(f"- Pass 3 prefix: `{pass3_prefix}`")
    lines.append("")
    lines.append("## GCP Usage (Pass1 + Pass2)")
    if used_gcp_files:
        for g in used_gcp_files:
            lines.append(f"- `{g}`")
    else:
        lines.append("- No GCP files used")
    if gcp_files_pass3 and pass3_prefix:
        extra = [g for g in gcp_files_pass3 if g not in used_gcp_files]
        if extra:
            lines.append("")
            lines.append("### Additional GCPs in Pass3 (dem2gcp)")
            for g in extra:
                lines.append(f"- `{g}`")
    lines.append("")
    lines.append("## Solver Summary")
    lines.append("| Pass | Termination | Description | Initial Cost | Final Cost |")
    lines.append("|---|---|---|---:|---:|")
    lines.append(
        f"| pass1 | `{p1_term}` | {p1_term_desc} | "
        f"{p1_i if p1_i is not None else 'n/a'} | {p1_f if p1_f is not None else 'n/a'} |"
    )
    lines.append(
        f"| pass2 | `{p2_term}` | {p2_term_desc} | "
        f"{p2_i if p2_i is not None else 'n/a'} | {p2_f if p2_f is not None else 'n/a'} |"
    )
    if pass3_prefix:
        lines.append(
            f"| pass3 | `{p3_term}` | {p3_term_desc} | "
            f"{p3_i if p3_i is not None else 'n/a'} | {p3_f if p3_f is not None else 'n/a'} |"
        )
    lines.append("")

    lines.append("## Final Residuals (Pass1)")
    if p1_stats:
        lines.append("| Image | Mean px | Median px | Count |")
        lines.append("|---|---:|---:|---:|")
        for img, mean, med, cnt in p1_stats:
            lines.append(f"| `{img}` | {mean:.6f} | {med:.6f} | {cnt} |")
    else:
        lines.append("- No residual stats found.")
    lines.append("")

    lines.append("## Final Residuals (Pass2)")
    if p2_stats:
        lines.append("| Image | Mean px | Median px | Count |")
        lines.append("|---|---:|---:|---:|")
        for img, mean, med, cnt in p2_stats:
            lines.append(f"| `{img}` | {mean:.6f} | {med:.6f} | {cnt} |")
    else:
        lines.append("- No residual stats found.")
    lines.append("")

    if pass3_prefix:
        lines.append("## Final Residuals (Pass3)")
        if p3_stats:
            lines.append("| Image | Mean px | Median px | Count |")
            lines.append("|---|---:|---:|---:|")
            for img, mean, med, cnt in p3_stats:
                lines.append(f"| `{img}` | {mean:.6f} | {med:.6f} | {cnt} |")
        else:
            lines.append("- No residual stats found.")
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Full-resolution camera inference
# -----------------------------------------------------------------------------

def infer_fullres_camera(
    refined_sub16_cam: Path,
    sub16_img: Path,
    full_img: Path,
    out_cam: Path,
    preserve_scan_time: bool = True,
) -> None:
    fields = parse_tsai(refined_sub16_cam)
    sub_w, sub_h = image_dims(sub16_img)
    full_w, full_h = image_dims(full_img)
    sx = full_w / sub_w
    sy = full_h / sub_h
    if sx <= 0 or sy <= 0:
        raise RuntimeError("Invalid scale from sub16 to full-res.")

    ic = [float(x) for x in fields["image_center"].split()]
    pitch_sub = float(fields["pitch"])
    scan_time_sub = float(fields.get("scan_time", "1"))

    fields["image_size"] = f"{full_w} {full_h}"
    fields["image_center"] = f"{ic[0] * sx:.6f} {ic[1] * sy:.6f}"
    fields["pitch"] = f"{(pitch_sub / sx):.12g}"
    if preserve_scan_time:
        fields["scan_time"] = f"{scan_time_sub:.12g}"
    else:
        fields["scan_time"] = f"{(scan_time_sub * (full_w / sub_w)):.12g}"

    write_tsai(out_cam, fields)


# -----------------------------------------------------------------------------
# Rotation / quaternion helpers for tile camera interpolation
# -----------------------------------------------------------------------------

def axis_angle_to_rotmat(ax: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(ax)
    if ang < 1e-15:
        return np.eye(3)
    u = ax / ang
    x, y, z = u
    c = math.cos(ang)
    s = math.sin(ang)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=float,
    )


def rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    val = max(-1.0, min(1.0, (tr - 1.0) / 2.0))
    ang = math.acos(val)
    if ang < 1e-12:
        return np.zeros(3, dtype=float)
    rx = R[2, 1] - R[1, 2]
    ry = R[0, 2] - R[2, 0]
    rz = R[1, 0] - R[0, 1]
    axis = np.array([rx, ry, rz], dtype=float) / (2.0 * math.sin(ang))
    return axis * ang


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th0 = math.acos(dot)
    sth0 = math.sin(th0)
    th = th0 * t
    s0 = math.sin(th0 - th) / sth0
    s1 = math.sin(th) / sth0
    return s0 * q0 + s1 * q1


def infer_tile_camera_from_mosaic_camera(
    full_cam: Path,
    full_width: int,
    full_height: int,
    xoff: int,
    yoff: int,
    tile_w: int,
    tile_h: int,
    out_cam: Path,
) -> None:
    fields = parse_tsai(full_cam)

    # Core image fields
    ic = [float(x) for x in fields["image_center"].split()]
    scan_time = float(fields.get("scan_time", "1"))
    vel = np.array([float(x) for x in fields.get("velocity", "0 0 0").split()], dtype=float)
    iC = np.array([float(x) for x in fields.get("iC", "0 0 0").split()], dtype=float)

    # Rotation span (start iR -> end final_pose)
    iR_vals = [float(x) for x in fields["iR"].split()]
    R0 = np.array(iR_vals, dtype=float).reshape(3, 3)
    if "final_pose" in fields:
        fp = np.array([float(x) for x in fields["final_pose"].split()], dtype=float)
        R1 = axis_angle_to_rotmat(fp)
    else:
        R1 = R0.copy()

    q0 = rotmat_to_quat(R0)
    q1 = rotmat_to_quat(R1)

    s0 = xoff / float(full_width)
    s1 = (xoff + tile_w) / float(full_width)
    s0 = max(0.0, min(1.0, s0))
    s1 = max(0.0, min(1.0, s1))
    if s1 <= s0:
        raise RuntimeError("Invalid tile fractions for camera interpolation.")

    q_start = slerp(q0, q1, s0)
    q_end = slerp(q0, q1, s1)
    R_start = quat_to_rotmat(q_start)
    R_end = quat_to_rotmat(q_end)
    end_axis_angle = rotmat_to_axis_angle(R_end)

    tile_scan_time = scan_time * (s1 - s0)
    tile_iC = iC + vel * scan_time * s0

    fields["image_size"] = f"{tile_w} {tile_h}"
    fields["image_center"] = f"{ic[0] - xoff:.6f} {ic[1] - yoff:.6f}"
    fields["scan_time"] = f"{tile_scan_time:.12g}"
    fields["iC"] = " ".join(f"{v:.17g}" for v in tile_iC)
    fields["iR"] = " ".join(f"{v:.17g}" for v in R_start.flatten())
    fields["final_pose"] = " ".join(f"{v:.17g}" for v in end_axis_angle)

    write_tsai(out_cam, fields)


# -----------------------------------------------------------------------------
# RPC/NITF helpers
# -----------------------------------------------------------------------------

def find_cam2rpc(cam2rpc_arg: Optional[str]) -> str:
    if cam2rpc_arg:
        p = Path(cam2rpc_arg)
        if p.is_file():
            return str(p)
        found = shutil.which(cam2rpc_arg)
        if found:
            return found
        raise RuntimeError(f"cam2rpc not found: {cam2rpc_arg}")
    for c in ["cam2rpc", "/home/developer/StereoPipeline-3.6.0/bin/cam2rpc"]:
        p = Path(c)
        if p.is_file():
            return str(p)
        found = shutil.which(c)
        if found:
            return found
    raise RuntimeError("cam2rpc not found. Add to PATH or pass --cam2rpc-bin.")


def check_exe(name_or_path: str) -> str:
    p = Path(name_or_path)
    if p.is_file():
        return str(p)
    found = shutil.which(name_or_path)
    if found:
        return found
    raise RuntimeError(f"Executable not found: {name_or_path}")


def load_rpc_metadata(gdalinfo_bin: str, rpc_tif: Path, dry_run: bool) -> Tuple[Dict[str, str], int, int]:
    out = run_cmd([gdalinfo_bin, "-json", "-mdd", "RPC", str(rpc_tif)], capture=True, dry_run=dry_run)
    if dry_run:
        return {}, 0, 0
    assert out is not None
    import json

    data = json.loads(out)
    rpc = data.get("metadata", {}).get("RPC")
    if not rpc:
        raise RuntimeError(f"No RPC metadata found in {rpc_tif}")
    size = data.get("size")
    if not size or len(size) != 2:
        raise RuntimeError(f"Could not read raster size from {rpc_tif}")
    return rpc, int(size[0]), int(size[1])


def corners_from_rpc_raster(
    gdalinfo_bin: str,
    gdaltransform_bin: str,
    raster_path: Path,
    dry_run: bool,
) -> List[Tuple[float, float]]:
    rpc, width, height = load_rpc_metadata(gdalinfo_bin, raster_path, dry_run=dry_run)
    h_off = float(rpc.get("HEIGHT_OFF", 0.0)) if rpc else 0.0
    try:
        return compute_rpc_corners_lonlat(
            gdaltransform_bin, raster_path, width, height, h_off, dry_run=dry_run
        )
    except Exception as exc:
        _warn(
            f"RPC corner transform failed for {raster_path.name}: {exc}. "
            "Falling back to raster georeference corners."
        )
        try:
            return corners_from_georef_raster(raster_path, dry_run=dry_run)
        except Exception as exc2:
            _warn(
                f"Georeference corner fallback failed for {raster_path.name}: {exc2}. "
                "Using zero corners."
            )
            return [(0.0, 0.0)] * 4


def compute_rpc_corners_lonlat(
    gdaltransform_bin: str,
    rpc_tif: Path,
    width: int,
    height: int,
    h_off: float,
    dry_run: bool,
) -> List[Tuple[float, float]]:
    pts = "\n".join(
        [
            f"0 0 {h_off}",
            f"{width - 1} 0 {h_off}",
            f"{width - 1} {height - 1} {h_off}",
            f"0 {height - 1} {h_off}",
        ]
    ) + "\n"
    if dry_run:
        return [(0.0, 0.0)] * 4
    cp = subprocess.run(
        [gdaltransform_bin, "-rpc", "-t_srs", "EPSG:4326", str(rpc_tif)],
        check=True,
        input=pts,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    coords: List[Tuple[float, float]] = []
    for ln in cp.stdout.strip().splitlines():
        parts = ln.split()
        if len(parts) < 2:
            continue
        try:
            lon = float(parts[0])
            lat = float(parts[1])
        except ValueError:
            continue
        coords.append((lon, lat))
    if len(coords) != 4:
        out_preview = " | ".join(cp.stdout.strip().splitlines()[:8])
        err_preview = " | ".join(cp.stderr.strip().splitlines()[:8])
        raise RuntimeError(
            f"Expected 4 numeric RPC corner points, got {len(coords)}. "
            f"stdout: {out_preview!r} stderr: {err_preview!r}"
        )
    return coords


def corners_from_georef_raster(raster_path: Path, dry_run: bool) -> List[Tuple[float, float]]:
    if dry_run:
        return [(0.0, 0.0)] * 4

    ds = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {raster_path}")

    width = ds.RasterXSize
    height = ds.RasterYSize
    gt = ds.GetGeoTransform(can_return_null=True)
    proj_wkt = ds.GetProjectionRef()
    ds = None

    if gt is None:
        raise RuntimeError(f"No geotransform in raster: {raster_path}")

    pix = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    geo_xy: List[Tuple[float, float]] = []
    for x, y in pix:
        gx = gt[0] + x * gt[1] + y * gt[2]
        gy = gt[3] + x * gt[4] + y * gt[5]
        geo_xy.append((float(gx), float(gy)))

    if not proj_wkt:
        return geo_xy

    src = osr.SpatialReference()
    if src.ImportFromWkt(proj_wkt) != 0:
        return geo_xy
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    if hasattr(src, "SetAxisMappingStrategy"):
        src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if hasattr(dst, "SetAxisMappingStrategy"):
        dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    if src.IsSame(dst):
        return geo_xy

    tr = osr.CoordinateTransformation(src, dst)
    ll: List[Tuple[float, float]] = []
    for gx, gy in geo_xy:
        lon, lat, _ = tr.TransformPoint(gx, gy)
        ll.append((float(lon), float(lat)))
    return ll


def igeolo_from_corners(corners: List[Tuple[float, float]]) -> str:
    def _fmt(lon: float, lat: float) -> str:
        return f"{lat:+07.3f}{lon:+08.3f}"

    return "".join(_fmt(lon, lat) for lon, lat in corners)


def write_single_footprint_shp(path: Path, image_id: str, corners: List[Tuple[float, float]]) -> None:
    ensure_dir(path.parent)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if path.exists():
        drv.DeleteDataSource(str(path))
    ds = drv.CreateDataSource(str(path))
    if ds is None:
        raise RuntimeError(f"Cannot create shapefile: {path}")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    lyr = ds.CreateLayer(path.stem, srs, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("image_id", ogr.OFTString))
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in corners:
        ring.AddPoint(lon, lat)
    ring.AddPoint(corners[0][0], corners[0][1])
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetField("image_id", image_id)
    feat.SetGeometry(poly)
    lyr.CreateFeature(feat)
    feat = None
    ds = None


def build_ntf_rpc(
    *,
    cam2rpc_bin: str,
    gdalinfo_bin: str,
    gdaltransform_bin: str,
    gdal_translate_bin: str,
    image_path: Path,
    camera_path: Path,
    dem_path: Path,
    out_ntf: Path,
    tmp_dir: Path,
    dry_run: bool,
) -> List[Tuple[float, float]]:
    ensure_dir(out_ntf.parent)
    ensure_dir(tmp_dir)

    base = out_ntf.stem
    tmp_xml = tmp_dir / f"{base}.xml"
    tmp_tif = tmp_dir / f"{base}.tif"

    run_cmd(
        [
            cam2rpc_bin,
            "-t",
            "opticalbar",
            str(image_path),
            str(camera_path),
            str(tmp_xml),
            "--dem-file",
            str(dem_path),
            "--save-tif-image",
        ],
        dry_run=dry_run,
    )

    rpc, width, height = load_rpc_metadata(gdalinfo_bin, tmp_tif, dry_run=dry_run)
    h_off = float(rpc.get("HEIGHT_OFF", 0.0)) if rpc else 0.0
    corners = compute_rpc_corners_lonlat(
        gdaltransform_bin, tmp_tif, width, height, h_off, dry_run=dry_run
    )
    igeolo = igeolo_from_corners(corners)
    _ok(f"IGEOLO ({out_ntf.name}): {igeolo}")

    run_cmd(
        [
            gdal_translate_bin,
            "-ot",
            "Byte",
            "-of",
            "NITF",
            "-co",
            "FHDR=NITF02.10",
            "-co",
            "BLOCKXSIZE=512",
            "-co",
            "BLOCKYSIZE=512",
            "-co",
            "RPC00B=YES",
            "-co",
            "RPCTXT=NO",
            "-co",
            "ICORDS=D",
            "-co",
            f"IGEOLO={igeolo}",
            str(tmp_tif),
            str(out_ntf),
        ],
        dry_run=dry_run,
    )

    if not dry_run:
        run_cmd([gdalinfo_bin, "-mdd", "RPC", str(out_ntf)], dry_run=False)
        embed_signature_sidecar(out_ntf)
        if tmp_tif.exists():
            try:
                tmp_tif.unlink()
            except OSError as e:
                _warn(f"Could not remove intermediate TIFF {tmp_tif}: {e}")
    return corners


# -----------------------------------------------------------------------------
# Tiling helpers
# -----------------------------------------------------------------------------

def compute_x_tiles(width: int, height: int, num_tiles: int, overlap_frac: float) -> List[Tuple[int, int, int, int]]:
    if num_tiles <= 1:
        return [(0, 0, width, height)]
    if overlap_frac < 0.0 or overlap_frac >= 1.0:
        raise RuntimeError("overlap fraction must be in [0, 1)")
    tile_w = math.ceil(width / (1.0 + (num_tiles - 1) * (1.0 - overlap_frac)))
    overlap_px = int(round(tile_w * overlap_frac))
    stride = tile_w - overlap_px
    if stride <= 0:
        raise RuntimeError("Invalid stride in tile computation.")

    max_start = max(0, width - tile_w)
    starts = []
    for i in range(num_tiles):
        s = i * stride
        if s > max_start:
            s = max_start
        starts.append(int(s))
    starts[-1] = max_start
    return [(s, 0, min(tile_w, width - s), height) for s in starts]


def num_tiles_for_width(image_width: int, target_tile_width: int, overlap_frac: float) -> int:
    """Compute number of tiles needed to cover image_width with target_tile_width and overlap."""
    if image_width <= target_tile_width:
        return 1
    stride = int(target_tile_width * (1.0 - overlap_frac))
    if stride <= 0:
        return 1
    return max(1, math.ceil((image_width - target_tile_width) / stride) + 1)


def rpc00b_dims_supported(width: int, height: int, max_off: float = RPC00B_MAX_OFF_DEFAULT) -> bool:
    return (width / 2.0) <= max_off and (height / 2.0) <= max_off


def min_tiles_for_rpc00b(
    width: int,
    height: int,
    overlap_frac: float = FORCED_TILE_OVERLAP,
    max_off: float = RPC00B_MAX_OFF_DEFAULT,
) -> int:
    if (height / 2.0) > max_off:
        raise RuntimeError(
            f"Mosaic height ({height}) exceeds RPC00B offset limit ({max_off}). "
            "Current implementation only tiles along X; Y-tiling is required."
        )
    if (width / 2.0) <= max_off:
        return 1
    for n in range(2, 1000):
        windows = compute_x_tiles(width, height, n, overlap_frac)
        max_tile_w = max(win[2] for win in windows)
        if (max_tile_w / 2.0) <= max_off:
            return n
    raise RuntimeError("Could not find a valid tile count for RPC00B limits.")


def tile_count_satisfies_rpc00b(
    width: int,
    height: int,
    num_tiles: int,
    overlap_frac: float = FORCED_TILE_OVERLAP,
    max_off: float = RPC00B_MAX_OFF_DEFAULT,
) -> bool:
    if num_tiles <= 0:
        return False
    if (height / 2.0) > max_off:
        return False
    windows = compute_x_tiles(width, height, num_tiles, overlap_frac)
    max_tile_w = max(win[2] for win in windows)
    return (max_tile_w / 2.0) <= max_off


def middle_only_tile_indices(num_tiles: int) -> List[int]:
    """
    Return 1-based tile indices to keep when using the KH9 middle-tile strategy.
    """
    if num_tiles <= 2:
        return list(range(1, num_tiles + 1))
    if num_tiles == 3:
        return [2]
    return list(range(2, num_tiles))


def gdal_translate_crop(src: Path, dst: Path, xoff: int, yoff: int, xsize: int, ysize: int, dry_run: bool) -> None:
    ensure_dir(dst.parent)
    run_cmd(
        [
            "gdal_translate",
            "-of",
            "GTiff",
            "-srcwin",
            str(xoff),
            str(yoff),
            str(xsize),
            str(ysize),
            str(src),
            str(dst),
        ],
        dry_run=dry_run,
    )


# -----------------------------------------------------------------------------
# Pair run orchestration
# -----------------------------------------------------------------------------

def next_version_dir(base_pair_dir: Path, requested: Optional[str]) -> Path:
    ensure_dir(base_pair_dir)
    if requested:
        return base_pair_dir / requested
    nums = []
    for d in base_pair_dir.iterdir():
        if d.is_dir():
            m = re.fullmatch(r"v(\d+)", d.name)
            if m:
                nums.append(int(m.group(1)))
    nxt = (max(nums) + 1) if nums else 1
    return base_pair_dir / f"v{nxt}"


def build_pair_paths(ctx: RunContext, pair_name: str) -> PairRunPaths:
    asp_pair_base = ctx.results_asp_root / pair_name
    rpc_pair_base = ctx.results_rpc_root / pair_name

    if ctx.args.testing:
        asp_dir = next_version_dir(asp_pair_base, ctx.args.run_label)
        if ctx.args.run_label:
            rpc_dir = rpc_pair_base / ctx.args.run_label
        else:
            rpc_dir = rpc_pair_base / asp_dir.name
    else:
        asp_dir = asp_pair_base
        rpc_dir = rpc_pair_base

    paths = PairRunPaths(
        pair_name=pair_name,
        asp_dir=asp_dir,
        rpc_dir=rpc_dir,
        dem_dir=asp_dir / "dem",
        cam_dir=asp_dir / "cameras",
        val0_dir=asp_dir / "val0",
        ba1_dir=asp_dir / "ba_pass1",
        val1_dir=asp_dir / "val1",
        ba2_dir=asp_dir / "ba_pass2",
        stereo_pass1_dir=asp_dir / "stereo_pass1",
        dem2gcp_dir=asp_dir / "dem2gcp",
        ba3_dir=asp_dir / "ba_pass3",
        val3_dir=asp_dir / "val3",
        val_pt_dir=asp_dir / "val_post_translate",
        stereo_pass2_dir=asp_dir / "stereo_pass2",
        val2_dir=asp_dir / "val2",
        report_dir=asp_dir / "reports",
        rpc_mosaic_dir=rpc_dir / "mosaic",
        rpc_tiles_byimage_dir=rpc_dir / "NITF_Images",
        rpc_footprints_dir=rpc_dir / "NITF_footprints",
        tmp_rpc_dir=rpc_dir / "tmp_rpc",
    )
    for p in [
        paths.asp_dir,
        paths.dem_dir,
        paths.cam_dir,
        paths.val0_dir,
        paths.ba1_dir,
        paths.val1_dir,
        paths.ba2_dir,
        paths.stereo_pass1_dir,
        paths.dem2gcp_dir,
        paths.ba3_dir,
        paths.val3_dir,
        paths.val_pt_dir,
        paths.stereo_pass2_dir,
        paths.val2_dir,
        paths.report_dir,
    ]:
        ensure_dir(p)
    # rpc_dir and its subdirs (NITF_Images, NITF_footprints, tmp_rpc) are
    # created on demand by the RPC generation functions.  In AOI mode,
    # stage_c1 redirects them under <rpc_root>/<aoi>/<pair>/, so eagerly
    # creating them here would leave stale empty dirs under <rpc_root>/<pair>/.
    return paths


def process_pair(ctx: RunContext, pair: PairCandidate) -> bool:
    img1, img2 = normalize_pair(pair.img1, pair.img2)
    cam1, frame1 = parse_cam_frame(img1)
    cam2, frame2 = parse_cam_frame(img2)
    if cam1 == cam2:
        raise RuntimeError(f"Invalid pair with same camera type: {img1}, {img2}")
    if frame1 == frame2:
        raise RuntimeError(f"Invalid same-frame pair rejected: {img1}, {img2}")

    pair_name = f"{img1}_{img2}"
    _section(f"Pair Pipeline - {pair_name}")
    paths = build_pair_paths(ctx, pair_name)
    _ok(f"ASP output dir: {paths.asp_dir}")
    _ok(f"RPC output dir: {paths.rpc_dir}")
    pair_done_stamp = paths.report_dir / "PAIR_PIPELINE_DONE.txt"
    processing_done_stamp = paths.report_dir / "PAIR_PROCESSING_DONE.txt"
    if ctx.args.stage_scope != "postprocessing_only" and ctx.args.resume:
        # Accept PAIR_PROCESSING_DONE when running processing_only scope
        if is_nonempty_file(pair_done_stamp):
            _ok(f"Resume: pair already completed ({pair_done_stamp})")
            return True
        if ctx.args.stage_scope == "processing_only" and is_nonempty_file(processing_done_stamp):
            _ok(f"Resume: pair processing already completed ({processing_done_stamp})")
            return True

    full1, sub1 = get_mosaic_paths(img1, ctx.mosaics_root)
    full2, sub2 = get_mosaic_paths(img2, ctx.mosaics_root)

    # Pair DEM + DEM prep
    ref_utm, ref_blur, epsg = prep_pair_dem(ctx, img1, img2, paths)

    # Corner resolution
    c1_file = paths.cam_dir / f"{img1}_cam_gen_corners.txt"
    c2_file = paths.cam_dir / f"{img2}_cam_gen_corners.txt"
    if ctx.args.resume and is_nonempty_file(c1_file):
        src1 = "existing corners file"
    else:
        src1 = resolve_corners_for_image(ctx, img1, c1_file)
    if ctx.args.resume and is_nonempty_file(c2_file):
        src2 = "existing corners file"
    else:
        src2 = resolve_corners_for_image(ctx, img2, c2_file)
    if src1 is None:
        _warn(
            f"Skipping pair {pair_name}: no initial corner source found for {img1}. "
            "Checked refinement georef, metadata, and footprint fallbacks."
        )
        return False
    if src2 is None:
        _warn(
            f"Skipping pair {pair_name}: no initial corner source found for {img2}. "
            "Checked refinement georef, metadata, and footprint fallbacks."
        )
        return False
    _ok(f"Corners {img1}: {src1}")
    _ok(f"Corners {img2}: {src2}")

    # cam_gen
    init1 = paths.cam_dir / f"{img1}.tsai"
    init2 = paths.cam_dir / f"{img2}.tsai"
    camgen_gcp1 = paths.cam_dir / f"{img1}.gcp"
    camgen_gcp2 = paths.cam_dir / f"{img2}.gcp"
    seed1 = _tile_center_seed(c1_file)
    seed2 = _tile_center_seed(c2_file)
    if seed1:
        _ok(
            f"cam_gen center seed {img1} (from corners): lon={seed1[0]:.6f}, lat={seed1[1]:.6f}, "
            f"h={seed1[2]:.1f}m, weight={DEFAULT_CAMGEN_CENTER_WEIGHT:g}"
        )
    else:
        _warn(f"cam_gen center seed could not be computed from corners for {img1}; running without center constraint.")
    if seed2:
        _ok(
            f"cam_gen center seed {img2} (from corners): lon={seed2[0]:.6f}, lat={seed2[1]:.6f}, "
            f"h={seed2[2]:.1f}m, weight={DEFAULT_CAMGEN_CENTER_WEIGHT:g}"
        )
    else:
        _warn(f"cam_gen center seed could not be computed from corners for {img2}; running without center constraint.")
    if (
        ctx.args.resume
        and is_nonempty_file(init1)
        and is_nonempty_file(init2)
        and is_nonempty_file(camgen_gcp1)
        and is_nonempty_file(camgen_gcp2)
    ):
        _ok("Resume: reuse sub16 initial cameras + cam_gen GCPs (cam_gen skipped)")
    else:
        _step("cam_gen - sub16 initial cameras + corner GCP generation")

        # ── Adaptive pitch: adjust sample TSAI if the default pitch cannot
        #    model the actual ground span at ~170 km altitude ──────────────
        base_sample = Path(ctx.args.sample_tsai)
        sample_pitch = 0.000112  # default from KH9_cam_template_sub16.tsai
        focal_length = 1.52
        try:
            text = base_sample.read_text(encoding="utf-8")
            for ln in text.splitlines():
                if ln.strip().startswith("pitch"):
                    sample_pitch = float(ln.split("=")[1].strip())
                elif ln.strip().startswith("f "):
                    focal_length = float(ln.split("=")[1].strip())
        except Exception:
            pass

        w1, _ = image_dims(sub1)
        w2, _ = image_dims(sub2)
        ap1 = _compute_adaptive_pitch(c1_file, w1, sample_pitch, focal_length)
        ap2 = _compute_adaptive_pitch(c2_file, w2, sample_pitch, focal_length)

        # Use a single pitch for both images in the pair (average if both need adjustment)
        if ap1 is not None or ap2 is not None:
            adaptive_pitch = (ap1 or sample_pitch) if ap2 is None else \
                             (ap2 or sample_pitch) if ap1 is None else \
                             (ap1 + ap2) / 2.0
            _ok(
                f"Adaptive pitch: {sample_pitch:.6f} → {adaptive_pitch:.6f} "
                f"(ground span vs model FOV mismatch > 15%)"
            )
            adapted_sample = _make_adaptive_sample_tsai(
                base_sample, adaptive_pitch, paths.cam_dir, tag="adaptive"
            )
        else:
            adapted_sample = base_sample

        run_cam_gen(
            sub1,
            c1_file,
            adapted_sample,
            ref_utm,
            init1,
            camgen_gcp1,
            camera_center_llh=seed1,
            cam_ctr_weight=DEFAULT_CAMGEN_CENTER_WEIGHT if seed1 else 0.0,
            image_id=img1,
            dry_run=ctx.args.dry_run,
        )
        run_cam_gen(
            sub2,
            c2_file,
            adapted_sample,
            ref_utm,
            init2,
            camgen_gcp2,
            camera_center_llh=seed2,
            cam_ctr_weight=DEFAULT_CAMGEN_CENTER_WEIGHT if seed2 else 0.0,
            image_id=img2,
            dry_run=ctx.args.dry_run,
        )

    # val0 mapproject
    map0_1 = paths.val0_dir / f"{img1}.map.tif"
    map0_2 = paths.val0_dir / f"{img2}.map.tif"
    if ctx.args.resume and is_valid_raster(map0_1) and is_valid_raster(map0_2):
        _ok("Resume: reuse val0 mapproject outputs")
    else:
        _step("mapproject - val0")
        run_mapproject(ref_blur, sub1, init1, map0_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
        run_mapproject(ref_blur, sub2, init2, map0_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
    generate_val_quicklooks(paths.val0_dir, dry_run=ctx.args.dry_run)

    # GCP selection: corner GCPs (high sigma) + measured GCPs (low sigma) if available.
    # Post-translate (--post-translate) corrects absolute position after BA.
    gcp_files: List[Path] = [camgen_gcp1, camgen_gcp2]
    extra_gcp_files = discover_gcp_files_for_pair(
        ctx,
        img1,
        img2,
        sub1,
        sub2,
        paths.cam_dir / "gcp_measured",
    )
    for g in extra_gcp_files:
        if g not in gcp_files:
            gcp_files.append(g)
    if extra_gcp_files:
        _ok(f"Using {len(gcp_files)} GCP file(s) in BA: {len(extra_gcp_files)} measured + 2 corner.")
    else:
        _ok(f"Using {len(gcp_files)} cam_gen corner GCP file(s) in BA (no measured GCPs).")

    # BA pass1 — other_intrinsics WITHOUT camera-weight
    # (lets BA freely discover velocity/final_pose for F/A tilt geometry)
    ba1_prefix = paths.ba1_dir / "run"
    ref1_p1_copy = paths.cam_dir / f"{img1}_sub16_refined_pass1.tsai"
    ref2_p1_copy = paths.cam_dir / f"{img2}_sub16_refined_pass1.tsai"
    if ctx.args.resume and is_nonempty_file(ref1_p1_copy) and is_nonempty_file(ref2_p1_copy):
        ref1_p1 = ref1_p1_copy
        ref2_p1 = ref2_p1_copy
        _ok("Resume: reuse BA pass1 refined cameras")
    else:
        run_ba_pass(
            pass_name="pass1 (extrinsics + other_intrinsics, no weight)",
            img1_sub16=sub1,
            img2_sub16=sub2,
            cam1=init1,
            cam2=init2,
            gcp_files=gcp_files,
            map1=map0_1,
            map2=map0_2,
            ref_blur=ref_blur,
            ref_utm=ref_utm,
            out_prefix=ba1_prefix,
            pass2_intrinsics=True,
            strong_pass2_intrinsics=False,
            pass2_intrinsics_override="other_intrinsics",
            camera_weight=None,
            dry_run=ctx.args.dry_run,
        )
        if ctx.args.dry_run:
            ref1_p1 = paths.ba1_dir / f"run-{img1}.tsai"
            ref2_p1 = paths.ba1_dir / f"run-{img2}.tsai"
        else:
            ref1_p1 = find_refined_cam(paths.ba1_dir, "run-", img1)
            ref2_p1 = find_refined_cam(paths.ba1_dir, "run-", img2)
            shutil.copy2(ref1_p1, ref1_p1_copy)
            shutil.copy2(ref2_p1, ref2_p1_copy)
            ref1_p1 = ref1_p1_copy
            ref2_p1 = ref2_p1_copy

    # val1 mapproject
    map1_1 = paths.val1_dir / f"{img1}.map_pass1.tif"
    map1_2 = paths.val1_dir / f"{img2}.map_pass1.tif"
    if ctx.args.resume and is_valid_raster(map1_1) and is_valid_raster(map1_2):
        _ok("Resume: reuse val1 mapproject outputs")
    else:
        _step("mapproject - val1")
        run_mapproject(ref_blur, sub1, ref1_p1, map1_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
        run_mapproject(ref_blur, sub2, ref2_p1, map1_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
    generate_val_quicklooks(paths.val1_dir, dry_run=ctx.args.dry_run)

    # ══════════════════════════════════════════════════════════════════════════
    # BA pass2 — extrinsics-only with camera-weight (anchors absolute position)
    # (skip with --skip-pass2; delete *_refined_pass2.tsai to re-run)
    # ══════════════════════════════════════════════════════════════════════════
    ba2_prefix = paths.ba2_dir / "run"
    ref1_p2_copy = paths.cam_dir / f"{img1}_sub16_refined_pass2.tsai"
    ref2_p2_copy = paths.cam_dir / f"{img2}_sub16_refined_pass2.tsai"

    if ctx.args.skip_pass2:
        # Skip pass2: pass1 cameras become the "pass2" output
        ref1_p2 = ref1_p1
        ref2_p2 = ref2_p1
        _warn("--skip-pass2: using pass1 cameras directly (no positioning anchor)")
    elif ctx.args.resume and is_nonempty_file(ref1_p2_copy) and is_nonempty_file(ref2_p2_copy):
        ref1_p2 = ref1_p2_copy
        ref2_p2 = ref2_p2_copy
        _ok("Resume: reuse BA pass2 refined cameras")
    else:
        run_ba_pass(
            pass_name="pass2 (extrinsics + weight, intrinsics locked)",
            img1_sub16=sub1,
            img2_sub16=sub2,
            cam1=ref1_p1,
            cam2=ref2_p1,
            gcp_files=gcp_files,
            map1=map1_1,
            map2=map1_2,
            ref_blur=ref_blur,
            ref_utm=ref_utm,
            out_prefix=ba2_prefix,
            pass2_intrinsics=False,
            strong_pass2_intrinsics=False,
            camera_weight=ctx.args.camera_weight,
            dry_run=ctx.args.dry_run,
        )
        if ctx.args.dry_run:
            ref1_p2 = paths.ba2_dir / f"run-run-{img1}.tsai"
            ref2_p2 = paths.ba2_dir / f"run-run-{img2}.tsai"
        else:
            ref1_p2 = find_refined_cam(paths.ba2_dir, "run-", img1)
            ref2_p2 = find_refined_cam(paths.ba2_dir, "run-", img2)
            shutil.copy2(ref1_p2, ref1_p2_copy)
            shutil.copy2(ref2_p2, ref2_p2_copy)
            ref1_p2 = ref1_p2_copy
            ref2_p2 = ref2_p2_copy

    # val2 mapproject (uses pass2 cameras — or pass1 if --skip-pass2)
    map2_1 = paths.val2_dir / f"{img1}.map_pass2.tif"
    map2_2 = paths.val2_dir / f"{img2}.map_pass2.tif"
    if ctx.args.resume and is_valid_raster(map2_1) and is_valid_raster(map2_2):
        _ok("Resume: reuse val2 mapproject outputs")
    else:
        _step("mapproject - val2")
        run_mapproject(ref_blur, sub1, ref1_p2, map2_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
        run_mapproject(ref_blur, sub2, ref2_p2, map2_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
    generate_val_quicklooks(paths.val2_dir, dry_run=ctx.args.dry_run)

    # ══════════════════════════════════════════════════════════════════════════
    # Post-translate: correct absolute position BEFORE dem2gcp so that the
    # stereo DEM aligns spatially with the reference DEM for better matching.
    # Uses measured GCPs + marker mapproject to compute ECEF offset.
    # (enable with --post-translate; requires measured GCPs)
    # ══════════════════════════════════════════════════════════════════════════
    if ctx.args.post_translate and extra_gcp_files:
        _step("Post-translate: correct absolute position (marker mapproject method)")
        translate_tmp = paths.asp_dir / "post_translate_tmp"
        camera_map_pt = {img1: ref1_p2, img2: ref2_p2}
        sub16_map_pt = {img1: sub1, img2: sub2}
        offset_ecef = compute_gcp_translation(
            gcp_files=extra_gcp_files,
            camera_map=camera_map_pt,
            sub16_map=sub16_map_pt,
            dem=ref_blur,
            epsg=epsg,
            tmp_dir=translate_tmp,
            tr=ctx.args.map_tr,
            dry_run=ctx.args.dry_run,
        )
        if offset_ecef is not None:
            _ok(f"Applying iC translation to {ref1_p2.name}")
            apply_camera_translation(ref1_p2, offset_ecef, ref1_p2)
            _ok(f"Applying iC translation to {ref2_p2.name}")
            apply_camera_translation(ref2_p2, offset_ecef, ref2_p2)

            # Validation mapproject after translation
            val_t1 = paths.val_pt_dir / f"{img1}.map_translated.tif"
            val_t2 = paths.val_pt_dir / f"{img2}.map_translated.tif"
            _step("mapproject - post-translate validation (val_pt)")
            run_mapproject(ref_blur, sub1, ref1_p2, val_t1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            run_mapproject(ref_blur, sub2, ref2_p2, val_t2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            generate_val_quicklooks(paths.val_pt_dir, dry_run=ctx.args.dry_run)
        else:
            _warn("Post-translate: could not compute offset. Cameras unchanged.")
        # Clean up tmp
        if translate_tmp.is_dir():
            shutil.rmtree(translate_tmp, ignore_errors=True)
    elif ctx.args.post_translate and not extra_gcp_files:
        _warn("Post-translate requested but no measured GCPs available. Cameras unchanged.")

    # ══════════════════════════════════════════════════════════════════════════
    # dem2gcp: stereo on pass2 cameras (possibly translated) → DEM → compare
    # with ref → dense GCPs. Post-translate ensures spatial alignment with ref.
    # (enable with --use-dem2gcp; delete dem2gcp.gcp to re-run)
    # ══════════════════════════════════════════════════════════════════════════
    dem2gcp_gcp = paths.dem2gcp_dir / "dem2gcp.gcp"
    gcp_files_pass3 = list(gcp_files)  # copy: pass3 may get extra dem2gcp GCPs
    dem2gcp_failed = False
    if ctx.args.use_dem2gcp:
        stereo_prefix = paths.stereo_pass2_dir / "run"
        if ctx.args.resume and is_nonempty_file(dem2gcp_gcp):
            _ok(f"Resume: reuse dem2gcp GCP file ({dem2gcp_gcp.name})")
        else:
            try:
                # Stereo with pass2 cameras + val2 mapprojected images
                stereo_pc = Path(f"{stereo_prefix}-PC.tif")
                if ctx.args.resume and stereo_pc.is_file():
                    _ok("Resume: reuse pass2 stereo point cloud")
                else:
                    run_stereo_pass1(
                        map1=map2_1, map2=map2_2,
                        sub1=sub1, sub2=sub2,
                        cam1=ref1_p2, cam2=ref2_p2,
                        ref_dem=ref_blur,
                        out_prefix=stereo_prefix,
                        num_matches_from_disp=ctx.args.dem2gcp_num_matches,
                        dry_run=ctx.args.dry_run,
                    )

                # point2dem + hillshade + correlator stereo + dem2gcp
                dem_tr = ctx.args.dem2gcp_dem_tr or ctx.args.map_tr
                result = run_dem2gcp_pipeline(
                    stereo_prefix=stereo_prefix,
                    ba_prefix=ba2_prefix,
                    sub1=sub1, sub2=sub2,
                    cam1=ref1_p2, cam2=ref2_p2,
                    ref_utm=ref_utm,
                    dem2gcp_dir=paths.dem2gcp_dir,
                    epsg=epsg,
                    dem_tr=dem_tr,
                    max_num_gcp=ctx.args.dem2gcp_max_gcp,
                    gcp_sigma=ctx.args.dem2gcp_gcp_sigma,
                    max_disp=ctx.args.dem2gcp_max_disp,
                    dry_run=ctx.args.dry_run,
                )
                if result is not None:
                    dem2gcp_gcp = result
                else:
                    dem2gcp_failed = True
                    _warn("dem2gcp pipeline returned no GCPs — will skip pass3 and use post-translate cameras")
            except subprocess.CalledProcessError as exc:
                dem2gcp_failed = True
                _warn(
                    f"⚠️  dem2gcp stereo/pipeline failed (exit {exc.returncode}). "
                    "Skipping pass3. Will proceed with post-translate cameras for RPC generation."
                )

        # Add dem2gcp GCPs for pass3
        if not dem2gcp_failed and is_nonempty_file(dem2gcp_gcp) and dem2gcp_gcp not in gcp_files_pass3:
            gcp_files_pass3.append(dem2gcp_gcp)
            _ok(f"dem2gcp GCPs added for pass3: {dem2gcp_gcp.name}")

    # ══════════════════════════════════════════════════════════════════════════
    # BA pass3 — all intrinsics + weight + dense GCPs (final refinement)
    # (only runs when --use-dem2gcp; delete *_refined_pass3.tsai to re-run)
    # ══════════════════════════════════════════════════════════════════════════
    ba3_prefix = paths.ba3_dir / "run"
    ref1_p3_copy = paths.cam_dir / f"{img1}_sub16_refined_pass3.tsai"
    ref2_p3_copy = paths.cam_dir / f"{img2}_sub16_refined_pass3.tsai"

    if ctx.args.use_dem2gcp and not dem2gcp_failed:
        if ctx.args.resume and is_nonempty_file(ref1_p3_copy) and is_nonempty_file(ref2_p3_copy):
            ref1_p3 = ref1_p3_copy
            ref2_p3 = ref2_p3_copy
            _ok("Resume: reuse BA pass3 refined cameras")
        else:
            run_ba_pass(
                pass_name="pass3 (all intrinsics + weight + dense GCPs)",
                img1_sub16=sub1,
                img2_sub16=sub2,
                cam1=ref1_p2,
                cam2=ref2_p2,
                gcp_files=gcp_files_pass3,
                map1=map2_1,
                map2=map2_2,
                ref_blur=ref_blur,
                ref_utm=ref_utm,
                out_prefix=ba3_prefix,
                pass2_intrinsics=True,
                strong_pass2_intrinsics=True,
                camera_weight=ctx.args.camera_weight,
                dry_run=ctx.args.dry_run,
            )
            if ctx.args.dry_run:
                ref1_p3 = paths.ba3_dir / f"run-run-{img1}.tsai"
                ref2_p3 = paths.ba3_dir / f"run-run-{img2}.tsai"
            else:
                ref1_p3 = find_refined_cam(paths.ba3_dir, "run-", img1)
                ref2_p3 = find_refined_cam(paths.ba3_dir, "run-", img2)
                shutil.copy2(ref1_p3, ref1_p3_copy)
                shutil.copy2(ref2_p3, ref2_p3_copy)
                ref1_p3 = ref1_p3_copy
                ref2_p3 = ref2_p3_copy

        # val3 mapproject
        map3_1 = paths.val3_dir / f"{img1}.map_pass3.tif"
        map3_2 = paths.val3_dir / f"{img2}.map_pass3.tif"
        if ctx.args.resume and is_valid_raster(map3_1) and is_valid_raster(map3_2):
            _ok("Resume: reuse val3 mapproject outputs")
        else:
            _step("mapproject - val3")
            run_mapproject(ref_blur, sub1, ref1_p3, map3_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            run_mapproject(ref_blur, sub2, ref2_p3, map3_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
        generate_val_quicklooks(paths.val3_dir, dry_run=ctx.args.dry_run)

        # Use pass3 cameras as final
        ref1_final = ref1_p3
        ref2_final = ref2_p3
    elif dem2gcp_failed:
        # dem2gcp failed: skip pass3, use pass2 (post-translate) cameras as final
        _warn("⚠️  dem2gcp failed — using pass2 (post-translate) cameras as final")
        ref1_final = ref1_p2
        ref2_final = ref2_p2
    else:
        # No dem2gcp: pass2 cameras are final
        ref1_final = ref1_p2
        ref2_final = ref2_p2

    # BA report (covers all passes that ran)
    report_md = paths.report_dir / "BA_REPORT.md"
    ba3_prefix_for_report = ba3_prefix if (ctx.args.use_dem2gcp and not dem2gcp_failed) else None
    if not ctx.args.dry_run and (not (ctx.args.resume and is_nonempty_file(report_md))):
        write_ba_report(report_md, pair_name, ba1_prefix, ba2_prefix, gcp_files, epsg,
                        pass3_prefix=ba3_prefix_for_report, gcp_files_pass3=gcp_files_pass3)
    elif ctx.args.resume and is_nonempty_file(report_md):
        _ok("Resume: reuse BA report")
    _ok(f"BA report: {report_md}")

    # Infer full-res cameras from best refined sub16 cameras
    full_cam1 = paths.cam_dir / f"{img1}_fullres_refined.tsai"
    full_cam2 = paths.cam_dir / f"{img2}_fullres_refined.tsai"
    if ctx.args.resume and is_nonempty_file(full_cam1) and is_nonempty_file(full_cam2):
        _ok("Resume: reuse full-resolution refined cameras")
    else:
        _step("Infer full-resolution mosaic cameras")
    if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(full_cam1) and is_nonempty_file(full_cam2)):
        infer_fullres_camera(ref1_final, sub1, full1, full_cam1, preserve_scan_time=True)
        infer_fullres_camera(ref2_final, sub2, full2, full_cam2, preserve_scan_time=True)
    _ok(f"Full-res camera: {full_cam1.name}")
    _ok(f"Full-res camera: {full_cam2.name}")

    if ctx.args.stage_scope == "processing_only":
        if not ctx.args.dry_run:
            processing_done = paths.report_dir / "PAIR_PROCESSING_DONE.txt"
            processing_done.write_text(
                f"pair={pair_name}\n"
                f"completed_at={datetime.now().isoformat()}\n"
                f"dem2gcp_failed={dem2gcp_failed}\n"
                f"final_cameras=pass{'2_post_translate' if dem2gcp_failed else '3' if (ctx.args.use_dem2gcp and not dem2gcp_failed) else '2'}\n",
                encoding="utf-8",
            )
        _ok("Stage scope processing_only: skipping RPC/NITF generation stage.")
        return True

    # RPC/NITF for mosaics (full mosaic when valid; auto-tiles when oversized)
    _section("Stage C1 - NITF RPC Generation")
    cam2rpc_bin = find_cam2rpc(ctx.args.cam2rpc_bin)
    gdalinfo_bin = check_exe(ctx.args.gdalinfo_bin)
    gdaltransform_bin = check_exe(ctx.args.gdaltransform_bin)
    gdal_translate_bin = check_exe(ctx.args.gdal_translate_bin)

    tile_stage_opened = False

    def _open_tile_stage_once() -> None:
        nonlocal tile_stage_opened
        if not tile_stage_opened:
            _section("Stage C2 - Mosaic Tiling + Tile RPC")
            tile_stage_opened = True

    def _build_mosaic_rpc(image_id: str, full_img: Path, full_cam: Path) -> None:
        ensure_dir(paths.rpc_mosaic_dir)
        m_ntf = paths.rpc_mosaic_dir / f"{full_img.stem}_rpc00b.ntf"
        if ctx.args.resume and is_nonempty_file(m_ntf):
            _ok(f"Resume: reuse mosaic RPC NITF {m_ntf.name}")
            corners = corners_from_rpc_raster(gdalinfo_bin, gdaltransform_bin, m_ntf, dry_run=ctx.args.dry_run)
        else:
            corners = build_ntf_rpc(
                cam2rpc_bin=cam2rpc_bin,
                gdalinfo_bin=gdalinfo_bin,
                gdaltransform_bin=gdaltransform_bin,
                gdal_translate_bin=gdal_translate_bin,
                image_path=full_img,
                camera_path=full_cam,
                dem_path=ref_utm,
                out_ntf=m_ntf,
                tmp_dir=paths.tmp_rpc_dir,
                dry_run=ctx.args.dry_run,
            )
        if not ctx.args.dry_run:
            shp = paths.rpc_footprints_dir / f"{m_ntf.stem}.shp"
            if not (ctx.args.resume and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, m_ntf.stem, corners)
        _ok(f"Mosaic RPC output: {m_ntf.name}")

    def _build_tile_rpc(image_id: str, full_img: Path, full_cam: Path, num_tiles: int) -> None:
        _open_tile_stage_once()
        by_img = paths.rpc_tiles_byimage_dir / image_id
        ensure_dir(by_img)
        tile_cam_dir = paths.cam_dir / "tiles" / image_id
        ensure_dir(tile_cam_dir)
        w, h = image_dims(full_img)
        windows = compute_x_tiles(w, h, num_tiles, FORCED_TILE_OVERLAP)
        keep_indices = middle_only_tile_indices(num_tiles)
        _warn("Computing RPC for middle tiles only, due to cam2rpc limitations for KH9 imagery")
        selected = [(idx, windows[idx - 1]) for idx in keep_indices]
        iterable = tqdm(selected, desc=f"Tile RPC {image_id}", unit="tile") if tqdm else selected
        for idx, (xoff, yoff, xsize, ysize) in iterable:
            tile_base = f"{full_img.stem}_tile{idx}"
            tile_tif = by_img / f"{tile_base}.tif"
            tile_cam = tile_cam_dir / f"{tile_base}.tsai"
            tile_ntf = by_img / f"{tile_base}_rpc00b.ntf"
            shp = paths.rpc_footprints_dir / f"{tile_ntf.stem}.shp"

            if ctx.args.resume and is_nonempty_file(tile_ntf) and is_nonempty_file(shp):
                continue

            if not (ctx.args.resume and is_valid_raster(tile_tif)):
                gdal_translate_crop(full_img, tile_tif, xoff, yoff, xsize, ysize, ctx.args.dry_run)
            if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(tile_cam)):
                infer_tile_camera_from_mosaic_camera(
                    full_cam,
                    full_width=w,
                    full_height=h,
                    xoff=xoff,
                    yoff=yoff,
                    tile_w=xsize,
                    tile_h=ysize,
                    out_cam=tile_cam,
                )
            if ctx.args.resume and is_nonempty_file(tile_ntf):
                corners_tile = corners_from_rpc_raster(
                    gdalinfo_bin, gdaltransform_bin, tile_ntf, dry_run=ctx.args.dry_run
                )
            else:
                corners_tile = build_ntf_rpc(
                    cam2rpc_bin=cam2rpc_bin,
                    gdalinfo_bin=gdalinfo_bin,
                    gdaltransform_bin=gdaltransform_bin,
                    gdal_translate_bin=gdal_translate_bin,
                    image_path=tile_tif,
                    camera_path=tile_cam,
                    dem_path=ref_utm,
                    out_ntf=tile_ntf,
                    tmp_dir=paths.tmp_rpc_dir,
                    dry_run=ctx.args.dry_run,
                )
            if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, tile_ntf.stem, corners_tile)
        _ok(f"Tiling complete for {image_id}: {len(selected)} tile(s) processed (of {len(windows)} total)")

    for image_id, full_img, full_cam in [
        (img1, full1, full_cam1),
        (img2, full2, full_cam2),
    ]:
        w, h = image_dims(full_img)
        dims_ok = rpc00b_dims_supported(w, h, RPC00B_MAX_OFF_DEFAULT)

        # Optional user-forced tiling:
        #   --tile      -> auto tile count
        #   --tile N    -> explicit tile count
        if ctx.args.tile == "auto":
            auto_tiles = max(4, min_tiles_for_rpc00b(w, h, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT))
            _warn(
                f"User requested tiling (--tile). Tiling mosaic in {auto_tiles} tiles. "
                "Generating NITF RPC for each tile."
            )
            _build_tile_rpc(image_id, full_img, full_cam, auto_tiles)
            continue
        if isinstance(ctx.args.tile, int):
            if not tile_count_satisfies_rpc00b(w, h, ctx.args.tile, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT):
                min_tiles = min_tiles_for_rpc00b(w, h, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT)
                raise RuntimeError(
                    f"--tile {ctx.args.tile} does not satisfy RPC00B limits for {image_id}. "
                    f"Minimum valid tiles: {min_tiles}."
                )
            _warn(
                f"User requested tiling (--tile {ctx.args.tile}). Tiling mosaic in {ctx.args.tile} tiles. "
                "Generating NITF RPC for each tile."
            )
            _build_tile_rpc(image_id, full_img, full_cam, ctx.args.tile)
            continue

        if dims_ok:
            _warn("KH9 Mosaic dims valid for RPC generation. Generating NITF  RPC for whole Mosaic")
            _build_mosaic_rpc(image_id, full_img, full_cam)
        else:
            auto_tiles = max(4, min_tiles_for_rpc00b(w, h, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT))
            _warn(
                f"KH9 Mosaic too large for RPC generation. Tiling mosaic in {auto_tiles} tiles. "
                "Generating NITF RPC for each tile."
            )
            _build_tile_rpc(image_id, full_img, full_cam, auto_tiles)

    remove_dir_if_empty(paths.rpc_mosaic_dir)

    if not ctx.args.dry_run:
        pair_done_stamp.write_text(
            f"pair={pair_name}\ncompleted_at={datetime.now().isoformat()}\n",
            encoding="utf-8",
        )
    _ok(f"Pair completed: {pair_name}")
    return True


def process_pair_tiles(ctx: RunContext, pair: PairCandidate) -> bool:
    """Tile-first pipeline: tile sub16 mosaics, cam_gen per tile, BA per tile pair."""
    img1, img2 = normalize_pair(pair.img1, pair.img2)
    cam1_type, frame1 = parse_cam_frame(img1)
    cam2_type, frame2 = parse_cam_frame(img2)
    if cam1_type == cam2_type:
        raise RuntimeError(f"Invalid pair with same camera type: {img1}, {img2}")
    if frame1 == frame2:
        raise RuntimeError(f"Invalid same-frame pair rejected: {img1}, {img2}")

    pair_name = f"{img1}_{img2}"
    _section(f"Tile Pair Pipeline - {pair_name}")
    paths = build_pair_paths(ctx, pair_name)
    _ok(f"ASP output dir: {paths.asp_dir}")
    _ok(f"RPC output dir: {paths.rpc_dir}")

    pair_done_stamp = paths.report_dir / "PAIR_TILE_PIPELINE_DONE.txt"
    processing_done_stamp = paths.report_dir / "PAIR_TILE_PROCESSING_DONE.txt"
    if ctx.args.stage_scope != "postprocessing_only" and ctx.args.resume:
        if is_nonempty_file(pair_done_stamp):
            _ok(f"Resume: tile pair already completed ({pair_done_stamp})")
            return True
        if ctx.args.stage_scope == "processing_only" and is_nonempty_file(processing_done_stamp):
            _ok(f"Resume: tile pair processing already completed ({processing_done_stamp})")
            return True

    full1, sub1 = get_mosaic_paths(img1, ctx.mosaics_root)
    full2, sub2 = get_mosaic_paths(img2, ctx.mosaics_root)

    # Shared pair DEM
    ref_utm, ref_blur, epsg = prep_pair_dem(ctx, img1, img2, paths)

    # Compute tile windows
    sub1_w, sub1_h = image_dims(sub1) if not ctx.args.dry_run else (21482, 1365)
    sub2_w, sub2_h = image_dims(sub2) if not ctx.args.dry_run else (21482, 1365)
    tile_width = getattr(ctx.args, "tile_width", DEFAULT_TILE_WIDTH_SUB16)
    overlap_pct = getattr(ctx.args, "tile_overlap_pct", DEFAULT_TILE_OVERLAP_PCT)
    overlap_frac = overlap_pct / 100.0

    n_tiles_1 = num_tiles_for_width(sub1_w, tile_width, overlap_frac)
    n_tiles_2 = num_tiles_for_width(sub2_w, tile_width, overlap_frac)
    n_tiles = max(n_tiles_1, n_tiles_2)

    windows_1 = compute_x_tiles(sub1_w, sub1_h, n_tiles, overlap_frac)
    windows_2 = compute_x_tiles(sub2_w, sub2_h, n_tiles, overlap_frac)

    _ok(f"Tile count: {n_tiles} (target ~{tile_width} sub16 cols, {overlap_pct}% overlap)")
    _ok(f"  {img1}: {sub1_w}x{sub1_h} -> {n_tiles} tiles")
    _ok(f"  {img2}: {sub2_w}x{sub2_h} -> {n_tiles} tiles")

    tiles_root = ctx.mosaic_tiles_root

    # ── Step 1: Create tile sub16 images + derive corners ──
    _section("Tile Creation + Corner Derivation")
    for image_id, sub_img, windows, sub_w, sub_h in [
        (img1, sub1, windows_1, sub1_w, sub1_h),
        (img2, sub2, windows_2, sub2_w, sub2_h),
    ]:
        img_tiles_dir = tiles_root / image_id / "tiles_sub16"
        corners_dir = tiles_root / image_id / "tile_corners"
        ensure_dir(img_tiles_dir)
        ensure_dir(corners_dir)

        for idx, (xoff, yoff, xsize, ysize) in enumerate(windows, 1):
            tile_tag = f"tile_{idx:02d}"
            tile_tif = img_tiles_dir / f"{image_id}_{tile_tag}_sub16.tif"
            if ctx.args.resume and is_valid_raster(tile_tif):
                _ok(f"Resume: reuse sub16 tile {tile_tif.name}")
            else:
                _step(f"Crop sub16 tile: {image_id} {tile_tag} ({xoff},{yoff} {xsize}x{ysize})")
                gdal_translate_crop(sub_img, tile_tif, xoff, yoff, xsize, ysize, ctx.args.dry_run)

            corners_file = corners_dir / f"{image_id}_{tile_tag}_corners.txt"
            if ctx.args.resume and is_nonempty_file(corners_file):
                _ok(f"Resume: reuse tile corners {corners_file.name}")
            else:
                corners = derive_tile_corners_from_mosaic(
                    ctx, image_id, xoff, yoff, xsize, ysize, sub_w, sub_h
                )
                if corners is None:
                    _warn(f"Cannot derive corners for {image_id} {tile_tag}. Aborting pair.")
                    return False
                write_camgen_corners(
                    corners_file, f"{image_id}_{tile_tag}", corners, "derived from mosaic georef"
                )

    # Write tile manifest
    import json as _json
    for image_id, windows, sub_w, sub_h in [
        (img1, windows_1, sub1_w, sub1_h),
        (img2, windows_2, sub2_w, sub2_h),
    ]:
        manifest_path = tiles_root / image_id / "tile_manifest.json"
        if not (ctx.args.resume and is_nonempty_file(manifest_path)):
            manifest = {
                "image_id": image_id,
                "sub16_width": sub_w,
                "sub16_height": sub_h,
                "tile_width_target": tile_width,
                "overlap_pct": overlap_pct,
                "n_tiles": n_tiles,
                "windows": [
                    {"idx": i, "xoff": xo, "yoff": yo, "xsize": xs, "ysize": ys}
                    for i, (xo, yo, xs, ys) in enumerate(windows, 1)
                ],
            }
            ensure_dir(manifest_path.parent)
            manifest_path.write_text(_json.dumps(manifest, indent=2), encoding="utf-8")

    # ── Step 2: Per-tile cam_gen + BA ──
    for tile_idx in range(1, n_tiles + 1):
        tile_tag = f"tile_{tile_idx:02d}"
        _section(f"Tile {tile_idx:02d}/{n_tiles:02d} - {pair_name}")

        # Sub16 tile paths
        tile1_sub16 = tiles_root / img1 / "tiles_sub16" / f"{img1}_{tile_tag}_sub16.tif"
        tile2_sub16 = tiles_root / img2 / "tiles_sub16" / f"{img2}_{tile_tag}_sub16.tif"
        c1_file = tiles_root / img1 / "tile_corners" / f"{img1}_{tile_tag}_corners.txt"
        c2_file = tiles_root / img2 / "tile_corners" / f"{img2}_{tile_tag}_corners.txt"

        # Tile-specific dirs under asp pair dir
        tile_dir = paths.asp_dir / tile_tag
        tile_cam_dir = tile_dir / "cameras"
        tile_ba1_dir = tile_dir / "ba_pass1"
        tile_ba2_dir = tile_dir / "ba_pass2"
        tile_val0_dir = tile_dir / "val0"
        tile_val1_dir = tile_dir / "val1"
        tile_val2_dir = tile_dir / "val2"
        for d in [tile_cam_dir, tile_ba1_dir, tile_ba2_dir, tile_val0_dir, tile_val1_dir, tile_val2_dir]:
            ensure_dir(d)

        # ── cam_gen ──
        init1 = tile_cam_dir / f"{img1}_{tile_tag}.tsai"
        init2 = tile_cam_dir / f"{img2}_{tile_tag}.tsai"
        gcp1 = tile_cam_dir / f"{img1}_{tile_tag}.gcp"
        gcp2 = tile_cam_dir / f"{img2}_{tile_tag}.gcp"

        # Compute tile center from tile corners (not full-mosaic metadata center)
        seed1 = _tile_center_seed(c1_file)
        seed2 = _tile_center_seed(c2_file)

        if (
            ctx.args.resume
            and is_nonempty_file(init1)
            and is_nonempty_file(init2)
            and is_nonempty_file(gcp1)
            and is_nonempty_file(gcp2)
        ):
            _ok(f"Resume: reuse cam_gen outputs for {tile_tag}")
        else:
            _step(f"cam_gen - {tile_tag}")
            run_cam_gen(
                tile1_sub16, c1_file, Path(ctx.args.sample_tsai), ref_utm, init1, gcp1,
                camera_center_llh=seed1,
                cam_ctr_weight=DEFAULT_CAMGEN_CENTER_WEIGHT if seed1 else 0.0,
                image_id=img1,
                dry_run=ctx.args.dry_run,
            )
            run_cam_gen(
                tile2_sub16, c2_file, Path(ctx.args.sample_tsai), ref_utm, init2, gcp2,
                camera_center_llh=seed2,
                cam_ctr_weight=DEFAULT_CAMGEN_CENTER_WEIGHT if seed2 else 0.0,
                image_id=img2,
                dry_run=ctx.args.dry_run,
            )

        # ── val0 mapproject ──
        map0_1 = tile_val0_dir / f"{img1}_{tile_tag}.map.tif"
        map0_2 = tile_val0_dir / f"{img2}_{tile_tag}.map.tif"
        if ctx.args.resume and is_valid_raster(map0_1) and is_valid_raster(map0_2):
            _ok(f"Resume: reuse val0 mapproject for {tile_tag}")
        else:
            _step(f"mapproject val0 - {tile_tag}")
            run_mapproject(ref_blur, tile1_sub16, init1, map0_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            run_mapproject(ref_blur, tile2_sub16, init2, map0_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)

        # GCPs for BA — auto-detect and prompt for measured GCPs
        gcp_files: List[Path] = [gcp1, gcp2]
        extra_gcp_files = discover_gcp_files_for_pair(
            ctx, img1, img2, tile1_sub16, tile2_sub16,
            paths.cam_dir / "gcp_measured",
        )
        for g in extra_gcp_files:
            if g not in gcp_files:
                gcp_files.append(g)

        # ── BA pass1 ──
        ba1_prefix = tile_ba1_dir / "run"
        ref1_p1_copy = tile_cam_dir / f"{img1}_{tile_tag}_sub16_refined_pass1.tsai"
        ref2_p1_copy = tile_cam_dir / f"{img2}_{tile_tag}_sub16_refined_pass1.tsai"
        if ctx.args.resume and is_nonempty_file(ref1_p1_copy) and is_nonempty_file(ref2_p1_copy):
            ref1_p1 = ref1_p1_copy
            ref2_p1 = ref2_p1_copy
            _ok(f"Resume: reuse BA pass1 refined cameras for {tile_tag}")
        else:
            _step(f"BA pass1 - {tile_tag}")
            run_ba_pass(
                pass_name="pass1",
                img1_sub16=tile1_sub16,
                img2_sub16=tile2_sub16,
                cam1=init1,
                cam2=init2,
                gcp_files=gcp_files,
                map1=map0_1,
                map2=map0_2,
                ref_blur=ref_blur,
                ref_utm=ref_utm,
                out_prefix=ba1_prefix,
                pass2_intrinsics=False,
                strong_pass2_intrinsics=False,
                camera_weight=ctx.args.camera_weight,
                dry_run=ctx.args.dry_run,
            )
            if ctx.args.dry_run:
                ref1_p1 = tile_ba1_dir / f"run-{img1}_{tile_tag}_sub16.tsai"
                ref2_p1 = tile_ba1_dir / f"run-{img2}_{tile_tag}_sub16.tsai"
            else:
                ref1_p1 = find_refined_cam(tile_ba1_dir, "run-", img1)
                ref2_p1 = find_refined_cam(tile_ba1_dir, "run-", img2)
                shutil.copy2(ref1_p1, ref1_p1_copy)
                shutil.copy2(ref2_p1, ref2_p1_copy)
                ref1_p1 = ref1_p1_copy
                ref2_p1 = ref2_p1_copy

        # ── val1 mapproject ──
        map1_1 = tile_val1_dir / f"{img1}_{tile_tag}.map_pass1.tif"
        map1_2 = tile_val1_dir / f"{img2}_{tile_tag}.map_pass1.tif"
        if ctx.args.resume and is_valid_raster(map1_1) and is_valid_raster(map1_2):
            _ok(f"Resume: reuse val1 mapproject for {tile_tag}")
        else:
            _step(f"mapproject val1 - {tile_tag}")
            run_mapproject(ref_blur, tile1_sub16, ref1_p1, map1_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            run_mapproject(ref_blur, tile2_sub16, ref2_p1, map1_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)

        # ── dem2gcp loop (between pass1 and pass2) ──
        if ctx.args.use_dem2gcp:
            dem2gcp_dir = tile_dir / "dem2gcp"
            dem2gcp_gcp = dem2gcp_dir / "dem2gcp.gcp"
            if ctx.args.resume and is_nonempty_file(dem2gcp_gcp):
                _ok(f"Resume: reuse dem2gcp GCPs for {tile_tag}")
            else:
                # 1) Stereo pass1
                stereo_prefix = dem2gcp_dir / "stereo" / "run"
                ensure_dir(stereo_prefix.parent)
                run_stereo_pass1(
                    map1=map1_1, map2=map1_2,
                    sub1=tile1_sub16, sub2=tile2_sub16,
                    cam1=ref1_p1, cam2=ref2_p1,
                    ref_dem=ref_blur,
                    out_prefix=stereo_prefix,
                    num_matches_from_disp=ctx.args.dem2gcp_num_matches,
                    dry_run=ctx.args.dry_run,
                )
                # 2) dem2gcp pipeline
                dem_tr = ctx.args.dem2gcp_dem_tr if ctx.args.dem2gcp_dem_tr else ctx.args.map_tr
                result = run_dem2gcp_pipeline(
                    stereo_prefix=stereo_prefix,
                    ba_prefix=ba1_prefix,
                    sub1=tile1_sub16, sub2=tile2_sub16,
                    cam1=ref1_p1, cam2=ref2_p1,
                    ref_utm=ref_utm,
                    dem2gcp_dir=dem2gcp_dir,
                    epsg=epsg,
                    dem_tr=dem_tr,
                    max_num_gcp=ctx.args.dem2gcp_max_gcp,
                    gcp_sigma=ctx.args.dem2gcp_gcp_sigma,
                    max_disp=ctx.args.dem2gcp_max_disp,
                    dry_run=ctx.args.dry_run,
                )
                if result is not None:
                    dem2gcp_gcp = result

            # Add dem2gcp GCPs to pass2 list
            if is_nonempty_file(dem2gcp_gcp) and dem2gcp_gcp not in gcp_files:
                # Create a local copy of gcp_files to avoid polluting other tiles
                # (though tiles loop over fresh gcp_files anyway)
                gcp_files = list(gcp_files)
                gcp_files.append(dem2gcp_gcp)
                _ok(f"dem2gcp GCPs added for {tile_tag} pass2: {dem2gcp_gcp.name}")

        # ── BA pass2 ──
        ba2_prefix = tile_ba2_dir / "run"
        ref1_p2_copy = tile_cam_dir / f"{img1}_{tile_tag}_sub16_refined_pass2.tsai"
        ref2_p2_copy = tile_cam_dir / f"{img2}_{tile_tag}_sub16_refined_pass2.tsai"
        if ctx.args.resume and is_nonempty_file(ref1_p2_copy) and is_nonempty_file(ref2_p2_copy):
            ref1_p2 = ref1_p2_copy
            ref2_p2 = ref2_p2_copy
            _ok(f"Resume: reuse BA pass2 refined cameras for {tile_tag}")
        else:
            _step(f"BA pass2 - {tile_tag}")
            run_ba_pass(
                pass_name="pass2",
                img1_sub16=tile1_sub16,
                img2_sub16=tile2_sub16,
                cam1=ref1_p1,
                cam2=ref2_p1,
                gcp_files=gcp_files,
                map1=map1_1,
                map2=map1_2,
                ref_blur=ref_blur,
                ref_utm=ref_utm,
                out_prefix=ba2_prefix,
                pass2_intrinsics=True,
                strong_pass2_intrinsics=ctx.args.strong_pass2_intrinsics,
                camera_weight=ctx.args.camera_weight,
                pass2_intrinsics_override=ctx.args.pass2_intrinsics_to_float,
                dry_run=ctx.args.dry_run,
            )
            if ctx.args.dry_run:
                ref1_p2 = tile_ba2_dir / f"run-run-{img1}_{tile_tag}_sub16.tsai"
                ref2_p2 = tile_ba2_dir / f"run-run-{img2}_{tile_tag}_sub16.tsai"
            else:
                ref1_p2 = find_refined_cam(tile_ba2_dir, "run-", img1)
                ref2_p2 = find_refined_cam(tile_ba2_dir, "run-", img2)
                shutil.copy2(ref1_p2, ref1_p2_copy)
                shutil.copy2(ref2_p2, ref2_p2_copy)
                ref1_p2 = ref1_p2_copy
                ref2_p2 = ref2_p2_copy

        # ── val2 mapproject ──
        map2_1 = tile_val2_dir / f"{img1}_{tile_tag}.map_pass2.tif"
        map2_2 = tile_val2_dir / f"{img2}_{tile_tag}.map_pass2.tif"
        if ctx.args.resume and is_valid_raster(map2_1) and is_valid_raster(map2_2):
            _ok(f"Resume: reuse val2 mapproject for {tile_tag}")
        else:
            _step(f"mapproject val2 - {tile_tag}")
            run_mapproject(ref_blur, tile1_sub16, ref1_p2, map2_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
            run_mapproject(ref_blur, tile2_sub16, ref2_p2, map2_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)

        # ── BA report ──
        report_md = paths.report_dir / f"BA_REPORT_{tile_tag}.md"
        if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(report_md)):
            write_ba_report(report_md, f"{pair_name}_{tile_tag}", ba1_prefix, ba2_prefix, gcp_files, epsg)
        _ok(f"BA report: {report_md.name}")

        # ── Infer full-res tile cameras ──
        xoff1, yoff1, xsize1, ysize1 = windows_1[tile_idx - 1]
        xoff2, yoff2, xsize2, ysize2 = windows_2[tile_idx - 1]

        fr_tile1 = tiles_root / img1 / "tiles_fullres" / f"{img1}_{tile_tag}.tif"
        fr_tile2 = tiles_root / img2 / "tiles_fullres" / f"{img2}_{tile_tag}.tif"
        ensure_dir(fr_tile1.parent)
        ensure_dir(fr_tile2.parent)

        if not ctx.args.dry_run:
            full1_w, full1_h = image_dims(full1)
            full2_w, full2_h = image_dims(full2)
            sx1 = full1_w / sub1_w
            sy1 = full1_h / sub1_h
            sx2 = full2_w / sub2_w
            sy2 = full2_h / sub2_h

            fr_xoff1 = int(round(xoff1 * sx1))
            fr_xsize1 = int(round(xsize1 * sx1))
            fr_xoff2 = int(round(xoff2 * sx2))
            fr_xsize2 = int(round(xsize2 * sx2))

            if not (ctx.args.resume and is_valid_raster(fr_tile1)):
                _step(f"Crop full-res tile: {img1} {tile_tag}")
                gdal_translate_crop(full1, fr_tile1, fr_xoff1, 0, fr_xsize1, full1_h, ctx.args.dry_run)
            if not (ctx.args.resume and is_valid_raster(fr_tile2)):
                _step(f"Crop full-res tile: {img2} {tile_tag}")
                gdal_translate_crop(full2, fr_tile2, fr_xoff2, 0, fr_xsize2, full2_h, ctx.args.dry_run)

        full_cam1 = tile_cam_dir / f"{img1}_{tile_tag}_fullres_refined.tsai"
        full_cam2 = tile_cam_dir / f"{img2}_{tile_tag}_fullres_refined.tsai"
        if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(full_cam1) and is_nonempty_file(full_cam2)):
            _step(f"Infer full-res tile cameras - {tile_tag}")
            infer_fullres_camera(ref1_p2, tile1_sub16, fr_tile1, full_cam1, preserve_scan_time=True)
            infer_fullres_camera(ref2_p2, tile2_sub16, fr_tile2, full_cam2, preserve_scan_time=True)
        _ok(f"Full-res tile cameras: {full_cam1.name}, {full_cam2.name}")

    # ── Stage scope guard ──
    if ctx.args.stage_scope == "processing_only":
        if not ctx.args.dry_run:
            processing_done = paths.report_dir / "PAIR_TILE_PROCESSING_DONE.txt"
            processing_done.write_text(
                f"pair={pair_name}\nmode=tile\nn_tiles={n_tiles}\ncompleted_at={datetime.now().isoformat()}\n",
                encoding="utf-8",
            )
        _ok("Stage scope processing_only: skipping RPC/NITF generation stage.")
        return True

    # ── Step 3: NITF/RPC per tile ──
    _section("Stage C1 - Tile NITF RPC Generation")
    cam2rpc_bin = find_cam2rpc(ctx.args.cam2rpc_bin)
    gdalinfo_bin = check_exe(ctx.args.gdalinfo_bin)
    gdaltransform_bin = check_exe(ctx.args.gdaltransform_bin)
    gdal_translate_bin = check_exe(ctx.args.gdal_translate_bin)

    for tile_idx in range(1, n_tiles + 1):
        tile_tag = f"tile_{tile_idx:02d}"
        tile_cam_dir = paths.asp_dir / tile_tag / "cameras"

        for image_id in [img1, img2]:
            fr_tile = tiles_root / image_id / "tiles_fullres" / f"{image_id}_{tile_tag}.tif"
            full_cam = tile_cam_dir / f"{image_id}_{tile_tag}_fullres_refined.tsai"
            by_img = paths.rpc_tiles_byimage_dir / image_id
            ensure_dir(by_img)
            ntf_out = by_img / f"{image_id}_{tile_tag}_rpc00b.ntf"
            shp = paths.rpc_footprints_dir / f"{image_id}_{tile_tag}_rpc00b.shp"

            if ctx.args.resume and is_nonempty_file(ntf_out) and is_nonempty_file(shp):
                _ok(f"Resume: reuse NITF/RPC {ntf_out.name}")
                continue

            corners = build_ntf_rpc(
                cam2rpc_bin=cam2rpc_bin,
                gdalinfo_bin=gdalinfo_bin,
                gdaltransform_bin=gdaltransform_bin,
                gdal_translate_bin=gdal_translate_bin,
                image_path=fr_tile,
                camera_path=full_cam,
                dem_path=ref_utm,
                out_ntf=ntf_out,
                tmp_dir=paths.tmp_rpc_dir,
                dry_run=ctx.args.dry_run,
            )
            if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, ntf_out.stem, corners)
            _ok(f"Tile RPC: {ntf_out.name}")

    remove_dir_if_empty(paths.rpc_mosaic_dir)

    if not ctx.args.dry_run:
        pair_done_stamp.write_text(
            f"pair={pair_name}\nmode=tile\nn_tiles={n_tiles}\ncompleted_at={datetime.now().isoformat()}\n",
            encoding="utf-8",
        )
    _ok(f"Tile pair completed: {pair_name} ({n_tiles} tiles)")
    return True


# -----------------------------------------------------------------------------
# CLI + main
# -----------------------------------------------------------------------------

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="KH-9 orchestrator for mosaic-first camera refinement + NITF RPC.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Examples:
              # Full mosaic pipeline
              # Pairing rule: use pair_config.yaml if present, else auto-pairing
              python KH_pipeline.py --mode mosaic

              # Run from existing pair_config.yaml
              python KH_pipeline.py --mode mosaic

              # Manual one-pair run
              python KH_pipeline.py --mode mosaic --img1 D3...F048 --img2 D3...A049

              # Optional tiling from mosaics (fixed 5% overlap)
              python KH_pipeline.py --mode mosaic --tile
              python KH_pipeline.py --mode mosaic --tile 4
            """
        ),
    )
    ap.add_argument("--mode", choices=["mosaic", "tile", "both"], default="mosaic")
    ap.add_argument(
        "--auto-pairing",
        action="store_true",
        help="(Legacy/optional) force overlap-based pairing and rewrite pair_config.yaml",
    )
    ap.add_argument("--img1", default=None, help="Manual pair image 1 id")
    ap.add_argument("--img2", default=None, help="Manual pair image 2 id")

    ap.add_argument("--tgz-dir", default=str(DEFAULT_TGZ_DIR), help="Directory containing raw .tgz/.tar.gz archives")
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="Input extracted subsets root")
    ap.add_argument("--cropped-dir", default=str(DEFAULT_CROPPED_DIR), help="Crop/rotate output root")
    ap.add_argument("--mosaics-dir", default=str(DEFAULT_MOSAIC_DIR), help="Mosaic output root")
    ap.add_argument("--aux-root", default=str(DEFAULT_AUX_ROOT), help="Aux root: metadata, footprints, GCPs, pair config")
    ap.add_argument("--pair-config", default=None, help="Pair config YAML path (default: <aux-root>/pair_config.yaml)")
    ap.add_argument(
        "--source-dem",
        default=None,
        help="Source DEM for pair clipping (if omitted, first .tif in data/dem is used)",
    )
    ap.add_argument(
        "--processing-srs",
        default=None,
        help="Override processing projected CRS (e.g. 2100 or EPSG:2100).",
    )
    ap.add_argument("--pairs-dem-root", default=str(DEFAULT_PAIRS_DEM_ROOT), help="Per-pair DEM output root")
    ap.add_argument("--results-asp-root", default=str(DEFAULT_RESULTS_ASP_ROOT), help="ASP results root")
    ap.add_argument("--results-rpc-root", default=str(DEFAULT_RESULTS_RPC_ROOT), help="NITF RPC results root")
    ap.add_argument("--sample-tsai", default=str(DEFAULT_TEMPLATE_SUB16), help="Sub16 sample TSAI template")

    ap.add_argument("--use-gcp", action="store_true", help="Use measured GCPs in BA (set by orchestrator prompt)")
    ap.add_argument("--gcp-dir", default=None, help="GCP root (default: <aux-root>/GCPs)")
    ap.add_argument("--post-translate", action="store_true", default=False,
                    help="After BA, shift camera centers (iC) to correct absolute position using measured GCPs.")

    ap.add_argument("--map-tr", type=float, default=12.0, help="Mapproject resolution for sub16 validation maps")
    ap.add_argument(
        "--strong-pass2-intrinsics",
        action="store_true",
        default=True,
        help="BA pass2: float focal_length + optical_center + other_intrinsics (default: on)",
    )
    ap.add_argument(
        "--no-strong-pass2-intrinsics",
        action="store_false",
        dest="strong_pass2_intrinsics",
        help="BA pass2: float only other_intrinsics (legacy behavior)",
    )
    ap.add_argument(
        "--pass2-intrinsics-to-float",
        default=None,
        help=(
            "Override which intrinsics to float in BA pass2. "
            "E.g. 'focal_length optical_center' or 'other_intrinsics' or "
            "'focal_length optical_center other_intrinsics'. "
            "Overrides --strong-pass2-intrinsics when set."
        ),
    )
    ap.add_argument("--use-dem2gcp", action="store_true", default=False,
                    help="Run stereo + dem2gcp between BA pass1 and pass2 to generate dense GCPs.")
    ap.add_argument("--dem2gcp-max-gcp", type=int, default=20000,
                    help="Maximum number of GCPs from dem2gcp (default: 20000).")
    ap.add_argument("--dem2gcp-gcp-sigma", type=float, default=1.0,
                    help="GCP sigma for dem2gcp in meters (default: 1.0).")
    ap.add_argument("--dem2gcp-max-disp", type=float, default=-1.0,
                    help="Max disparity norm for dem2gcp filtering. Negative=off (default: -1).")
    ap.add_argument("--dem2gcp-dem-tr", type=float, default=None,
                    help="DEM resolution for point2dem in dem2gcp. Default: same as --map-tr.")
    ap.add_argument("--dem2gcp-num-matches", type=int, default=100000,
                    help="Number of matches from disparity for stereo pass1 (default: 100000).")

    ap.add_argument(
        "--tile",
        nargs="?",
        const="auto",
        default=None,
        metavar="N",
        help=(
            "Tile full-res mosaics for RPC NITF export. "
            "Use --tile for auto tile count, or --tile N to force N tiles. "
            "All tiles use fixed 5%% overlap."
        ),
    )
    # Backward-compatible legacy alias; hidden from help.
    ap.add_argument("--tiles", type=int, default=None, help=argparse.SUPPRESS)

    ap.add_argument(
        "--camera-weight",
        type=float,
        default=None,
        help="BA camera weight (penalises large camera moves). None = ASP default (0).",
    )
    ap.add_argument(
        "--skip-pass2",
        action="store_true",
        default=False,
        help="Skip BA pass2 (positioning). Pass1 cameras go straight to dem2gcp/pass3.",
    )

    # Tile-mode args (--mode tile)
    ap.add_argument(
        "--mosaic-tiles-dir",
        default=str(DEFAULT_MOSAIC_TILES_ROOT),
        help="Root for tile sub16/fullres/corners outputs (default: data/images/mosaic_tiles)",
    )
    ap.add_argument(
        "--tile-width",
        type=int,
        default=DEFAULT_TILE_WIDTH_SUB16,
        help=f"Target sub16 tile width in columns (default: {DEFAULT_TILE_WIDTH_SUB16})",
    )
    ap.add_argument(
        "--tile-overlap-pct",
        type=float,
        default=DEFAULT_TILE_OVERLAP_PCT,
        help=f"Tile overlap percentage (default: {DEFAULT_TILE_OVERLAP_PCT})",
    )

    ap.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume mode: skip completed stages/outputs when possible (default: on)",
    )
    ap.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Disable resume; recompute all stages",
    )
    ap.add_argument("--magick-tmp-dir", default=str(DEFAULT_MAGICK_TMP), help="ImageMagick temporary spill directory")
    ap.add_argument("--magick-memory-limit", default="8GiB", help="MAGICK_MEMORY_LIMIT for preprocessing")
    ap.add_argument("--magick-map-limit", default="16GiB", help="MAGICK_MAP_LIMIT for preprocessing")
    ap.add_argument("--magick-area-limit", default="48GiB", help="MAGICK_AREA_LIMIT for preprocessing")
    ap.add_argument("--magick-disk-limit", default="120GiB", help="MAGICK_DISK_LIMIT for preprocessing")
    ap.add_argument("--magick-thread-limit", type=int, default=1, help="MAGICK_THREAD_LIMIT for preprocessing")
    ap.add_argument(
        "--cleanup-magick-tmp",
        action="store_true",
        default=True,
        help="Clear magick tmp per image in preprocessing scripts (default: on)",
    )
    ap.add_argument(
        "--no-cleanup-magick-tmp",
        action="store_false",
        dest="cleanup_magick_tmp",
        help="Do not clear magick tmp per image",
    )

    ap.add_argument("--testing", action="store_true", help="Write versioned runs (v1, v2, ...)")
    ap.add_argument("--run-label", default=None, help="Version label for testing mode (e.g. v3)")
    ap.add_argument("--skip-preprocess", action="store_true", help="Skip crop_rotate + mosaic build")

    ap.add_argument("--cam2rpc-bin", default=None, help="cam2rpc executable path")
    ap.add_argument("--gdalinfo-bin", default="gdalinfo", help="gdalinfo executable")
    ap.add_argument("--gdaltransform-bin", default="gdaltransform", help="gdaltransform executable")
    ap.add_argument("--gdal-translate-bin", default="gdal_translate", help="gdal_translate executable")

    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--stage-scope",
        choices=["all", "pair_selection_only", "processing_only", "postprocessing_only"],
        default="all",
        help=argparse.SUPPRESS,
    )
    ap.add_argument("--pairs-out-json", default=None, help=argparse.SUPPRESS)

    args = ap.parse_args(list(argv))

    # Legacy compatibility: --tiles N -> --tile N
    if args.tile is None and args.tiles is not None:
        args.tile = args.tiles

    if args.tile is not None:
        if isinstance(args.tile, str):
            token = args.tile.strip().lower()
            if token == "auto" or token == "":
                args.tile = "auto"
            else:
                try:
                    val = int(token)
                except ValueError:
                    ap.error("--tile must be used as '--tile' or '--tile N' with N > 0.")
                if val <= 0:
                    ap.error("--tile N requires N > 0.")
                args.tile = val
        elif isinstance(args.tile, int):
            if args.tile <= 0:
                ap.error("--tile N requires N > 0.")
        else:
            ap.error("--tile must be used as '--tile' or '--tile N' with N > 0.")

    args.processing_srs = normalize_processing_srs(args.processing_srs)

    return args


def build_context(args: argparse.Namespace) -> RunContext:
    aux_root = Path(args.aux_root).resolve()
    pair_cfg = Path(args.pair_config).resolve() if args.pair_config else (aux_root / "pair_config.yaml")
    source_dem_auto = False
    if args.source_dem:
        source_dem = Path(args.source_dem).resolve()
        if not source_dem.is_file():
            raise RuntimeError(f"DEM does not exist: {source_dem}")
    else:
        if not DEM_ROOT.is_dir():
            raise RuntimeError(
                f"DEM directory does not exist: {DEM_ROOT}. "
                "Pass --source-dem to select a DEM explicitly."
            )
        dem_candidates = sorted(
            [p for p in DEM_ROOT.iterdir() if p.is_file() and p.suffix.lower() == ".tif"],
            key=lambda p: p.name.lower(),
        )
        if not dem_candidates:
            raise RuntimeError(
                f"No DEM .tif found in {DEM_ROOT}. "
                "Pass --source-dem to select a DEM explicitly."
            )
        source_dem = dem_candidates[0].resolve()
        source_dem_auto = True
    return RunContext(
        args=args,
        aux_root=aux_root,
        pair_config=pair_cfg,
        source_dem=source_dem,
        source_dem_auto_selected=source_dem_auto,
        tgz_root=Path(args.tgz_dir).resolve(),
        gcp_root=Path(args.gcp_dir).resolve() if args.gcp_dir else (aux_root / "GCPs"),
        metadata_src=(aux_root / "metadata").resolve(),
        mosaics_root=Path(args.mosaics_dir).resolve(),
        input_root=Path(args.input_dir).resolve(),
        cropped_root=Path(args.cropped_dir).resolve(),
        pairs_dem_root=Path(args.pairs_dem_root).resolve(),
        results_asp_root=Path(args.results_asp_root).resolve(),
        results_rpc_root=Path(args.results_rpc_root).resolve(),
        mosaic_tiles_root=Path(getattr(args, "mosaic_tiles_dir", str(DEFAULT_MOSAIC_TILES_ROOT))).resolve(),
    )


def resolve_pairs(ctx: RunContext) -> List[PairCandidate]:
    a = ctx.args
    if a.img1 and a.img2:
        img1, img2 = normalize_pair(a.img1.strip(), a.img2.strip())
        cam1, f1 = parse_cam_frame(img1)
        cam2, f2 = parse_cam_frame(img2)
        if cam1 == cam2:
            raise RuntimeError("Manual pair must combine F and A images.")
        if f1 == f2:
            raise RuntimeError(f"Rejected same-frame manual pair: {img1} {img2}")
        _ok(f"Manual pair selected: {img1} {img2}")
        return [PairCandidate(img1=img1, img2=img2, overlap_area=0.0, overlap_ratio1=0.0, overlap_ratio2=0.0, overlap_iou=0.0)]

    if a.auto_pairing:
        _warn("⚠️ --auto-pairing enabled. Recomputing one-to-one pairs from mosaics.")
        pairs = compute_auto_pairs(ctx.mosaics_root)
        write_pair_config(ctx.pair_config, pairs)
        _ok(f"Auto-pairing wrote config: {ctx.pair_config}")
        return [p for p in pairs if p.enabled]

    if ctx.pair_config.is_file():
        _warn("⚠️ pair_config.yaml found. Using imagery pairing according to this file")
        _ok(f"Loading enabled pairs from config: {ctx.pair_config}")
        return load_pairs_from_config(ctx.pair_config)

    _warn("⚠️ pair_config.yaml not found. Using auto image pairing method")
    pairs = compute_auto_pairs(ctx.mosaics_root)
    write_pair_config(ctx.pair_config, pairs)
    _ok(f"Auto-pairing fallback wrote config: {ctx.pair_config}")
    return [p for p in pairs if p.enabled]


def run_mosaic_pipeline(ctx: RunContext) -> None:
    run_start = time.perf_counter()
    _section("KH Pipeline - Mosaic Mode")
    _ok(f"Repository root: {REPO_ROOT}")
    _ok(f"Resume mode: {ctx.args.resume}")
    _ok(f"Strong pass2 intrinsics: {ctx.args.strong_pass2_intrinsics}")
    if ctx.args.processing_srs:
        _ok(f"Processing CRS override: {ctx.args.processing_srs}")
    _ok(f"TGZ dir: {ctx.tgz_root}")
    _ok(f"Extracted input dir: {ctx.input_root}")
    _ok(f"Metadata source dir: {ctx.metadata_src}")
    _ok(f"Metadata footprint dir: {ctx.aux_root / DEFAULT_IM_FP_FROM_META_DIRNAME}")
    _ok(f"Magick tmp dir: {Path(ctx.args.magick_tmp_dir).resolve()}")
    _ok(f"Pair config: {ctx.pair_config}")
    _ok(f"Aux root: {ctx.aux_root}")
    if ctx.source_dem_auto_selected:
        _warn(
            f"Using DEM {ctx.source_dem.name}"
        )
    else:
        _ok(f"Using DEM {ctx.source_dem}")
    _ok(f"Results ASP root: {ctx.results_asp_root}")
    _ok(f"Results RPC root: {ctx.results_rpc_root}")
    if ctx.log_root is not None:
        _ok(f"Stage logs root: {ctx.log_root}")
        _ok(f"Per-image logs root: {ctx.log_root / 'images'}")

    known_image_ids = set(discover_pipeline_image_ids(ctx))
    stage_timings: List[Tuple[str, float]] = []
    image_total_seconds: Dict[str, float] = {}

    def _run_stage(
        stage_id: str,
        title: str,
        fn,
        target_image_ids: Optional[Sequence[str]] = None,
    ):
        stage_start = time.perf_counter()
        stage_failed = False
        slog: Optional[Path] = None
        try:
            with stage_log(ctx, stage_id, title) as _slog:
                slog = _slog
                return fn()
        except Exception:
            stage_failed = True
            raise
        finally:
            elapsed = time.perf_counter() - stage_start
            stage_timings.append((title, elapsed))
            if target_image_ids is None:
                known_image_ids.update(discover_pipeline_image_ids(ctx))
                ids_for_log = sorted(known_image_ids)
            else:
                ids_for_log = sorted({i for i in target_image_ids if i and i.strip()})
            for image_id in ids_for_log:
                image_total_seconds[image_id] = image_total_seconds.get(image_id, 0.0) + elapsed
            status = "FAILED" if stage_failed else "OK"
            if stage_failed:
                _warn(f"{title} [{status}] in {_format_duration(elapsed)} ({elapsed:.3f}s)")
            else:
                _ok(f"{title} [{status}] in {_format_duration(elapsed)} ({elapsed:.3f}s)")
            if slog is not None and ids_for_log:
                append_section_to_image_logs(ctx, ids_for_log, title, src_log=slog)

    processed_pairs = 0
    skipped_pairs = 0
    try:
        if not ctx.args.skip_preprocess:
            _run_stage("A1_extract_tgz", "Stage A1 - Extract TGZ Archives", lambda: run_tgz_extraction(ctx))
            _run_stage(
                "A2_metadata_footprints",
                "Stage A2 - Build Footprints From Metadata",
                lambda: run_metadata_footprints_build(ctx),
            )
            _run_stage("A3_crop_rotate", "Stage A3 - Crop/Rotate Subsets", lambda: run_crop_rotate(ctx))
            _run_stage("A4_build_mosaics", "Stage A4 - Build Mosaics + Sub16", lambda: run_mosaic_build(ctx))
        else:
            _warn("Skipping preprocess stages (--skip-preprocess).")
            append_section_to_image_logs(
                ctx,
                sorted(known_image_ids),
                "Preprocess Skipped",
                lines=["Skipping preprocess stages (--skip-preprocess)."],
            )

        _run_stage("sync_aux", "Sync Aux Files", lambda: sync_aux_files(ctx))
        pairs = _run_stage("B1_pairing", "Stage B1 - Pair Selection", lambda: resolve_pairs(ctx))
        known_image_ids.update(discover_pipeline_image_ids(ctx, pairs=pairs))
        if not pairs:
            raise RuntimeError("No valid pairs to process.")

        if ctx.args.stage_scope == "pair_selection_only":
            if ctx.args.pairs_out_json:
                import json

                out_path = Path(ctx.args.pairs_out_json).resolve()
                ensure_dir(out_path.parent)
                payload = [
                    {
                        "img1": p.img1,
                        "img2": p.img2,
                        "enabled": p.enabled,
                        "overlap_area": p.overlap_area,
                        "overlap_ratio1": p.overlap_ratio1,
                        "overlap_ratio2": p.overlap_ratio2,
                        "overlap_iou": p.overlap_iou,
                    }
                    for p in pairs
                ]
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                _ok(f"Wrote selected pairs JSON: {out_path}")
            _ok("Stage scope pair_selection_only: stopping after pair selection.")
            return

        _section(f"Stage B2 - Process Pairs ({len(pairs)})")
        iterable = tqdm(pairs, desc="Pairs", unit="pair") if tqdm else pairs
        for pair in iterable:
            p1, p2 = normalize_pair(pair.img1, pair.img2)
            pair_name = f"{p1}_{p2}"
            stage_id = f"B2_pair_{pair_name}"
            ok = _run_stage(
                stage_id,
                f"Stage B2 - Pair {pair_name}",
                lambda: process_pair(ctx, pair),
                target_image_ids=[p1, p2],
            )
            if ok:
                processed_pairs += 1
            else:
                skipped_pairs += 1

        if processed_pairs == 0:
            raise RuntimeError(
                "No pairs could be processed. "
                "No valid initial corner coordinates were found for any pair images "
                "(checked refinement georef, metadata TXT, initial footprints, and metadata-derived footprints)."
            )

        _section("Pipeline Complete")
        _ok(f"Processed pairs: {processed_pairs}")
        _ok(f"Skipped pairs: {skipped_pairs}")
        append_section_to_image_logs(
            ctx,
            sorted(known_image_ids),
            "Pipeline Complete",
            lines=[
                f"Processed pairs: {processed_pairs}",
                f"Skipped pairs: {skipped_pairs}",
            ],
        )
    finally:
        total_elapsed = time.perf_counter() - run_start
        total_line = f"Total pipeline runtime: {_format_duration(total_elapsed)} ({total_elapsed:.3f}s)"

        _section("Stage Timing Summary")
        stage_summary_lines: List[str] = []
        for idx, (title, seconds) in enumerate(stage_timings, start=1):
            line = f"{idx:02d}. {title}: {_format_duration(seconds)} ({seconds:.3f}s)"
            _ok(line)
            stage_summary_lines.append(line)
        _ok(total_line)
        stage_summary_lines.append(total_line)
        if known_image_ids:
            append_section_to_image_logs(
                ctx,
                sorted(known_image_ids),
                "Stage Timing Summary",
                lines=stage_summary_lines,
            )

        _section("Per-Image Processing Time")
        for image_id in sorted(known_image_ids):
            seconds = image_total_seconds.get(image_id, 0.0)
            line = f"{image_id}: {_format_duration(seconds)} ({seconds:.3f}s)"
            _ok(line)
            append_section_to_image_logs(
                ctx,
                [image_id],
                "Total Processing Time",
                lines=[
                    f"image: {image_id}",
                    f"total_processing_time: {_format_duration(seconds)}",
                    f"total_processing_seconds: {seconds:.3f}",
                ],
            )


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    ctx = build_context(args)

    try:
        ensure_dir(ctx.aux_root)
        ensure_dir(ctx.results_asp_root)
        ensure_dir(ctx.results_rpc_root)
        if args.mode not in {"mosaic", "tile", "both"}:
            _warn(f"Stage B2 does not support mode '{args.mode}'.")
            return 0

        args.stage_scope = getattr(args, "stage_scope", "processing_only")
        if args.stage_scope != "processing_only":
            args.stage_scope = "processing_only"
        pairs = resolve_pairs(ctx)
        if not pairs:
            raise RuntimeError("No valid pairs to process.")

        use_tiles = args.mode in {"tile", "both"}
        mode_label = "Tile" if use_tiles else "Mosaic"
        _section(f"Stage B2 - Process Pairs [{mode_label}] ({len(pairs)})")
        processed_pairs = 0
        skipped_pairs = 0
        iterable = tqdm(pairs, desc="Pairs", unit="pair") if tqdm else pairs
        for pair in iterable:
            if use_tiles:
                ok = process_pair_tiles(ctx, pair)
            else:
                ok = process_pair(ctx, pair)
            if ok:
                processed_pairs += 1
            else:
                skipped_pairs += 1

        if processed_pairs == 0:
            raise RuntimeError(
                "No pairs could be processed. "
                "No valid initial corner coordinates were found for any pair images "
                "(checked refinement georef, metadata TXT, initial footprints, and metadata-derived footprints)."
            )
        _ok(f"Processed pairs: {processed_pairs}")
        _ok(f"Skipped pairs: {skipped_pairs}")

    except subprocess.CalledProcessError as exc:
        _err(f"Command failed with exit code {exc.returncode}: {_cmd_str(exc.cmd)}")
        return 1
    except Exception as exc:
        _err(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
