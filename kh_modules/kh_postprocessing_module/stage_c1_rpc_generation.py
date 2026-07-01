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
  - All valid pairs are kept, sorted by overlap score.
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
from typing import Dict, Iterable, List, Optional, Sequence, TextIO, Tuple

import numpy as np
import yaml
from osgeo import gdal, ogr, osr

try:
    from shapely.geometry import Polygon as _ShapelyPolygon
    from shapely import wkt as _shapely_wkt
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False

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
MAX_NITF_LENGTH_M = 55_000.0
DEFAULT_RPC_OVEREXTEND_M = 7_000.0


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
    val_pt_dir: Path
    val3_dir: Path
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


def remove_dir_tree_if_empty(path: Path) -> None:
    """Remove *path* if it contains only empty subdirectories (no files)."""
    if not path.is_dir():
        return
    # If any file exists anywhere in the tree, keep the whole thing.
    for _root, _dirs, _files in os.walk(path):
        if _files:
            return
    # Tree has only empty dirs — remove the whole thing.
    try:
        shutil.rmtree(path)
        _ok(f"Removed empty directory tree: {path}")
    except OSError as e:
        _warn(f"Could not remove empty directory tree {path}: {e}")


def is_valid_raster(path: Path) -> bool:
    if not path.is_file():
        return False
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return False
    ok = int(ds.RasterXSize) > 0 and int(ds.RasterYSize) > 0
    ds = None
    return ok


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

    lon_span_deg = max(lons) - min(lons)
    actual_width_km = lon_span_deg * 111.32 * math.cos(math.radians(mean_lat))

    total_scan_angle = image_width_px * sample_pitch / focal_length
    model_width_km = 2 * (ref_altitude_m / 1000.0) * math.tan(total_scan_angle / 2)

    ratio = actual_width_km / model_width_km if model_width_km > 0 else 999.0

    if abs(ratio - 1.0) <= 0.15:
        return None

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

    pairs: List[PairCandidate] = []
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
        pairs.append(
            PairCandidate(
                img1=f_id,
                img2=a_id,
                overlap_area=inter_area,
                overlap_ratio1=r1,
                overlap_ratio2=r2,
                overlap_iou=iou,
            )
        )

    pairs.sort(key=lambda p: (p.overlap_iou, p.overlap_area), reverse=True)
    _ok(f"Auto-pairing produced {len(pairs)} valid pair(s).")
    return pairs


def write_pair_config(path: Path, pairs: List[PairCandidate]) -> None:
    ensure_dir(path.parent)
    payload = {
        "version": 1,
        "generated_at": datetime.now().isoformat(),
        "rules": {
            "reject_same_frame_number": True,
            "camera_combo": "F-A only",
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


def corners_from_metadata(aux_meta_dir: Path, image_id: str) -> Optional[List[Tuple[float, float]]]:
    p = aux_meta_dir / f"{image_id}.txt"
    if not p.is_file():
        return None
    kv: Dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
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


def resolve_corners_for_image(ctx: RunContext, image_id: str, out_file: Path) -> Optional[str]:
    corner_sources = [
        ("for_footprint_refinement tfwx+aux.xml", lambda: corners_from_refinement_georef(image_id, ctx.mosaics_root)),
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
    if not (ctx.args.resume and pair_dem.is_file()):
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
        run_cmd(cmd, dry_run=ctx.args.dry_run)
        if not ctx.args.dry_run and not pair_dem.is_file():
            raise RuntimeError(f"Pair DEM not found after build_dem_pair: {pair_dem}")
    else:
        _ok(f"Resume: reuse pair DEM {pair_dem}")

    epsg = detect_utm_epsg_from_raster(pair_dem) if not ctx.args.dry_run else "EPSG:32634"

    ensure_dir(pair_paths.dem_dir)
    ref_prefix = pair_paths.dem_dir / "ref_ellipsoid.tif"
    ref_adj = pair_paths.dem_dir / "ref_ellipsoid.tif-adj.tif"
    ref_utm = pair_paths.dem_dir / "ref_utm.tif"
    ref_blur = pair_paths.dem_dir / "ref_blur.tif"

    if ctx.args.resume and is_valid_raster(ref_utm) and is_valid_raster(ref_blur):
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
    sigma_ll: float = 5.0,
    sigma_h: float = 10.0,
    sigma_px: float = 1.0,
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
        f.write("# id lon lat h sigma_lon sigma_lat sigma_h image_path col row sigma_col sigma_row\n")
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
                f"{pid} {lon:.12f} {lat:.12f} {hgt:.6f} "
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
# BA camera refinement stages
# -----------------------------------------------------------------------------

def run_cam_gen(
    image_sub16: Path,
    corners_file: Path,
    sample_tsai: Path,
    ref_utm: Path,
    out_cam: Path,
    out_gcp: Path,
    *,
    dry_run: bool,
) -> None:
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
        "1",
        "--reference-dem",
        str(ref_utm),
        str(image_sub16),
        "-o",
        str(out_cam),
    ]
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
    dry_run: bool,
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
    if pass2_intrinsics:
        cmd.extend(
            [
                "--solve-intrinsics",
                "--intrinsics-to-float",
                "other_intrinsics",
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
) -> None:
    p1_log = _find_ba_log(pass1_prefix)
    p2_log = _find_ba_log(pass2_prefix)
    p1_term, p1_term_desc = parse_ba_termination(p1_log)
    p2_term, p2_term_desc = parse_ba_termination(p2_log)
    p1_i, p1_f = parse_ba_cost(p1_log)
    p2_i, p2_f = parse_ba_cost(p2_log)

    p1_stats = parse_residual_stats(pass1_prefix.parent / f"{pass1_prefix.name}-final_residuals_stats.txt")
    p2_stats = parse_residual_stats(pass2_prefix.parent / f"{pass2_prefix.name}-final_residuals_stats.txt")

    ensure_dir(out_md.parent)
    lines: List[str] = []
    lines.append(f"# BA Report - {pair_name}")
    lines.append("")
    lines.append(f"- Generated: {datetime.now().isoformat()}")
    lines.append(f"- Working CRS: {epsg}")
    lines.append(f"- Pass 1 prefix: `{pass1_prefix}`")
    lines.append(f"- Pass 2 prefix: `{pass2_prefix}`")
    lines.append("")
    lines.append("## GCP Usage")
    if used_gcp_files:
        for g in used_gcp_files:
            lines.append(f"- `{g}`")
    else:
        lines.append("- No GCP files used")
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
    lon_lat_range: Optional[Tuple[float, float, float, float]] = None,
    height_range: Optional[Tuple[float, float]] = None,
    num_samples: Optional[int] = None,
) -> List[Tuple[float, float]]:
    """Build NITF with RPC00B from an OpticalBar camera.

    When *lon_lat_range* (lon_min, lat_min, lon_max, lat_max) and
    *height_range* (h_min, h_max) are provided, cam2rpc uses
    ``--lon-lat-range`` + ``--height-range`` + ``--datum WGS_1984``
    instead of ``--dem-file``.  This restricts the RPC fitting domain
    to a tight geographic area, which is critical for edge tiles where
    the OpticalBar camera projects far beyond the tile content.
    """
    ensure_dir(out_ntf.parent)
    ensure_dir(tmp_dir)

    base = out_ntf.stem
    tmp_xml = tmp_dir / f"{base}.xml"
    tmp_tif = tmp_dir / f"{base}.tif"

    cam2rpc_cmd = [
        cam2rpc_bin,
        "-t",
        "opticalbar",
        str(image_path),
        str(camera_path),
        str(tmp_xml),
    ]
    if lon_lat_range is not None and height_range is not None:
        cam2rpc_cmd += [
            "--datum", "WGS_1984",
            "--lon-lat-range",
            str(lon_lat_range[0]), str(lon_lat_range[1]),
            str(lon_lat_range[2]), str(lon_lat_range[3]),
            "--height-range",
            str(height_range[0]), str(height_range[1]),
        ]
    else:
        cam2rpc_cmd += ["--dem-file", str(dem_path)]
    if num_samples is not None:
        cam2rpc_cmd += ["--num-samples", str(num_samples)]
    cam2rpc_cmd.append("--save-tif-image")

    run_cmd(cam2rpc_cmd, dry_run=dry_run)

    corners = corners_from_rpc_raster(
        gdalinfo_bin, gdaltransform_bin, tmp_tif, dry_run=dry_run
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
        # Cleanup intermediate cam2rpc raster once NITF is validated.
        if tmp_tif.exists():
            try:
                tmp_tif.unlink()
            except OSError as e:
                _warn(f"Could not remove intermediate TIFF {tmp_tif}: {e}")
    return corners


def _dem_height_range(dem_path: Path, buffer: float = 100.0) -> Optional[Tuple[float, float]]:
    """Return (h_min - buffer, h_max + buffer) from the DEM raster."""
    try:
        ds = gdal.Open(str(dem_path))
        if ds is None:
            return None
        band = ds.GetRasterBand(1)
        stats = band.ComputeStatistics(False)  # min, max, mean, std
        nd = band.GetNoDataValue()
        h_min, h_max = stats[0], stats[1]
        if nd is not None and (h_min == nd or h_max == nd):
            # Fallback: read array and mask nodata
            arr = band.ReadAsArray()
            valid = arr[arr != nd] if nd is not None else arr.ravel()
            if valid.size == 0:
                return None
            h_min, h_max = float(valid.min()), float(valid.max())
        ds = None
        return (h_min - buffer, h_max + buffer)
    except Exception:
        return None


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


def crop_dem_to_tile_extent(
    dem_path: Path,
    fm_rpc_tif: Path,
    gdaltransform_bin: str,
    xoff: int, yoff: int, xsize: int, ysize: int,
    h_avg: float,
    out_dem: Path,
    buffer_deg: float = 0.15,
    dry_run: bool = False,
) -> Path:
    """Crop a DEM to the geographic extent of a tile using forward RPC.

    cam2rpc uses the DEM extent to determine the RPC domain. When the DEM is
    much larger than the tile's actual coverage, the resulting RPC polynomial
    is fit over too wide an area and becomes inaccurate. Cropping the DEM to
    the tile's geographic extent (with a buffer) constrains cam2rpc's RPC
    domain to match the tile.
    """
    if dry_run:
        return dem_path
    # Forward-project tile corners via full-mosaic RPC
    corners_px = (
        f"{xoff} {yoff} {h_avg}\n"
        f"{xoff + xsize} {yoff} {h_avg}\n"
        f"{xoff + xsize} {yoff + ysize} {h_avg}\n"
        f"{xoff} {yoff + ysize} {h_avg}\n"
    )
    fwd = subprocess.run(
        [gdaltransform_bin, "-rpc", str(fm_rpc_tif)],
        input=corners_px, capture_output=True, text=True,
    )
    pts = []
    for ln in fwd.stdout.strip().split("\n"):
        if "failed" in ln.lower():
            continue
        parts = ln.split()
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if len(pts) < 2:
        _warn("Could not forward-project tile corners for DEM crop — using full DEM.")
        return dem_path
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    te = [
        min(lons) - buffer_deg,
        min(lats) - buffer_deg,
        max(lons) + buffer_deg,
        max(lats) + buffer_deg,
    ]
    ensure_dir(out_dem.parent)
    run_cmd(
        [
            "gdalwarp", "-overwrite",
            "-te", str(te[0]), str(te[1]), str(te[2]), str(te[3]),
            "-te_srs", "EPSG:4326",
            str(dem_path), str(out_dem),
        ],
        dry_run=False,
    )
    if not out_dem.is_file():
        _warn(f"DEM crop failed — using full DEM.")
        return dem_path
    return out_dem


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
# AOI helpers
# -----------------------------------------------------------------------------

def _set_traditional_axis(srs: Optional[osr.SpatialReference]) -> None:
    if srs is None:
        return
    if hasattr(srs, "SetAxisMappingStrategy"):
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)


def _clone_srs(srs: osr.SpatialReference) -> osr.SpatialReference:
    out = srs.Clone()
    _set_traditional_axis(out)
    return out


def _read_union_aoi_geometry(aoi_path: Path, layer_name: Optional[str]) -> Tuple[ogr.Geometry, osr.SpatialReference]:
    ds = ogr.Open(str(aoi_path))
    if ds is None:
        raise RuntimeError(f"Cannot open AOI vector: {aoi_path}")
    lyr = ds.GetLayerByName(layer_name) if layer_name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError(f"AOI layer not found in {aoi_path}: {layer_name}")
    lyr_srs = lyr.GetSpatialRef()
    if lyr_srs is None:
        raise RuntimeError(f"AOI layer has no CRS: {aoi_path}")
    _set_traditional_axis(lyr_srs)

    geom_union: Optional[ogr.Geometry] = None
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None:
            continue
        g2 = g.Clone()
        if geom_union is None:
            geom_union = g2
        else:
            geom_union = geom_union.Union(g2)
    ds = None

    if geom_union is None or geom_union.IsEmpty():
        raise RuntimeError(f"AOI has no valid geometry features: {aoi_path}")
    if not geom_union.IsValid():
        geom_union = geom_union.Buffer(0)
    if geom_union is None or geom_union.IsEmpty():
        raise RuntimeError(f"AOI union is empty after geometry fix: {aoi_path}")
    return geom_union, _clone_srs(lyr_srs)


def _raster_spatial_info(raster_path: Path) -> Tuple[int, int, Tuple[float, float, float, float, float, float], osr.SpatialReference]:
    ds = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {raster_path}")
    width = int(ds.RasterXSize)
    height = int(ds.RasterYSize)
    gt = ds.GetGeoTransform(can_return_null=True)
    proj_wkt = ds.GetProjectionRef()
    ds = None
    if gt is None:
        raise RuntimeError(f"Raster has no geotransform: {raster_path}")
    if not proj_wkt:
        raise RuntimeError(f"Raster has no projection: {raster_path}")
    srs = osr.SpatialReference()
    if srs.ImportFromWkt(proj_wkt) != 0:
        raise RuntimeError(f"Cannot parse raster projection: {raster_path}")
    _set_traditional_axis(srs)
    return width, height, gt, srs


def _pixel_to_geo(gt: Tuple[float, float, float, float, float, float], x: float, y: float) -> Tuple[float, float]:
    gx = gt[0] + x * gt[1] + y * gt[2]
    gy = gt[3] + x * gt[4] + y * gt[5]
    return float(gx), float(gy)


def _polygon_from_ring(points_xy: List[Tuple[float, float]]) -> ogr.Geometry:
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in points_xy:
        ring.AddPoint(float(x), float(y))
    ring.AddPoint(float(points_xy[0][0]), float(points_xy[0][1]))
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    if not poly.IsValid():
        poly = poly.Buffer(0)
    return poly


def _transform_geometry(geom: ogr.Geometry, src_srs: osr.SpatialReference, dst_srs: osr.SpatialReference) -> ogr.Geometry:
    src = _clone_srs(src_srs)
    dst = _clone_srs(dst_srs)
    if src.IsSame(dst):
        return geom.Clone()
    out = geom.Clone()
    ct = osr.CoordinateTransformation(src, dst)
    out.Transform(ct)
    if not out.IsValid():
        out = out.Buffer(0)
    return out


def _read_tiling_scheme(
    scheme_path: Path,
) -> Tuple[List[ogr.Geometry], osr.SpatialReference]:
    """Read all polygon features from a tiling scheme shapefile.

    Returns a list of (cloned) polygon geometries and the layer CRS.
    """
    ds = ogr.Open(str(scheme_path))
    if ds is None:
        raise RuntimeError(f"Cannot open tiling scheme: {scheme_path}")
    lyr = ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError(f"No layer in tiling scheme: {scheme_path}")
    lyr_srs = lyr.GetSpatialRef()
    if lyr_srs is None:
        raise RuntimeError(f"Tiling scheme has no CRS: {scheme_path}")
    _set_traditional_axis(lyr_srs)

    polys: List[ogr.Geometry] = []
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None or g.IsEmpty():
            continue
        gc = g.Clone()
        if not gc.IsValid():
            gc = gc.Buffer(0)
        polys.append(gc)
    ds = None

    if not polys:
        raise RuntimeError(f"Tiling scheme has no valid polygon features: {scheme_path}")
    return polys, _clone_srs(lyr_srs)


def _scheme_polygon_to_pixel_window(
    poly_ll: ogr.Geometry,
    fm_rpc_tif: Path,
    gdaltransform_bin: str,
    img_w: int,
    img_h: int,
    h_avg: float,
    fp_poly: Optional[ogr.Geometry],
    safety_margin_deg: float = 0.07,
) -> Optional[Tuple[int, int, int, int]]:
    """Convert a scheme polygon (WGS84) to a pixel window via inverse RPC.

    Inverse-projects the polygon envelope at 3 latitudes × 2 longitudes
    to capture the strip tilt, then computes the X pixel range.
    Returns (xoff, 0, width, img_h) clamped to image bounds, or None
    if the polygon does not intersect the image footprint.
    """
    # Check that ≥70% of the scheme polygon area falls within the image
    # footprint — scheme features from adjacent images may partially
    # overlap but should not be used for this image.  The threshold is
    # 70% (not higher) because the image footprint is a convex hull of
    # forward-projected edge points, and when the DEM does not cover the
    # full strip, the hull can be significantly smaller than the true
    # image extent.
    if fp_poly is not None:
        if not poly_ll.Intersects(fp_poly):
            return None
        isect = poly_ll.Intersection(fp_poly)
        poly_area = poly_ll.GetArea()
        if poly_area > 0 and isect.GetArea() / poly_area < 0.70:
            return None

    # Get polygon envelope: minX, maxX, minY, maxY
    env = poly_ll.GetEnvelope()
    lon_min, lon_max = env[0], env[1]
    lat_min, lat_max = env[2], env[3]
    lat_center = (lat_min + lat_max) / 2.0

    # Inverse-project at 3 latitudes × 2 longitudes to capture strip tilt
    lonlat_h_str = ""
    for lat in (lat_min, lat_center, lat_max):
        lonlat_h_str += f"{lon_min} {lat} {h_avg}\n"
        lonlat_h_str += f"{lon_max} {lat} {h_avg}\n"

    inv_result = subprocess.run(
        [gdaltransform_bin, "-rpc", "-i", str(fm_rpc_tif)],
        input=lonlat_h_str, capture_output=True, text=True, check=True,
    )
    pixels = []
    for ln in inv_result.stdout.strip().split("\n"):
        parts = ln.split()
        if len(parts) >= 2:
            pixels.append((float(parts[0]), float(parts[1])))
    if len(pixels) < 6:
        return None

    all_px_x = [p[0] for p in pixels]
    raw_start = min(all_px_x)
    raw_end = max(all_px_x)
    raw_width = raw_end - raw_start

    # Compute overlap of projected range with actual image [0, img_w]
    overlap_start = max(0.0, raw_start)
    overlap_end = min(float(img_w), raw_end)
    overlap_width = overlap_end - overlap_start

    # Skip if less than 40% of the projected range falls within the image.
    if raw_width < 1 or overlap_width / raw_width < 0.40:
        return None

    px_start = max(0, int(math.floor(raw_start)))
    px_end = min(img_w, int(math.ceil(raw_end)))

    if px_end <= px_start:
        return None

    return (px_start, 0, px_end - px_start, img_h)


def _window_polygon_utm(
    *,
    gt: Tuple[float, float, float, float, float, float],
    image_srs: osr.SpatialReference,
    utm_srs: osr.SpatialReference,
    xoff: int,
    yoff: int,
    xsize: int,
    ysize: int,
) -> ogr.Geometry:
    p00 = _pixel_to_geo(gt, xoff, yoff)
    p10 = _pixel_to_geo(gt, xoff + xsize, yoff)
    p11 = _pixel_to_geo(gt, xoff + xsize, yoff + ysize)
    p01 = _pixel_to_geo(gt, xoff, yoff + ysize)
    poly_img = _polygon_from_ring([p00, p10, p11, p01])
    return _transform_geometry(poly_img, image_srs, utm_srs)


def _coverage_ratio(target_geom: ogr.Geometry, cover_polys: List[ogr.Geometry]) -> float:
    if target_geom is None or target_geom.IsEmpty():
        return 1.0
    target_area = float(target_geom.Area())
    if target_area <= 0.0:
        return 1.0
    union_cov: Optional[ogr.Geometry] = None
    for g in cover_polys:
        if g is None or g.IsEmpty():
            continue
        if union_cov is None:
            union_cov = g.Clone()
        else:
            union_cov = union_cov.Union(g)
    if union_cov is None or union_cov.IsEmpty():
        return 0.0
    inter = union_cov.Intersection(target_geom)
    if inter is None or inter.IsEmpty():
        return 0.0
    inter_area = float(inter.Area())
    if inter_area <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter_area / target_area))


def _raster_bounds_polygon(raster_path: Path) -> Tuple[ogr.Geometry, osr.SpatialReference]:
    w, h, gt, srs = _raster_spatial_info(raster_path)
    p00 = _pixel_to_geo(gt, 0, 0)
    p10 = _pixel_to_geo(gt, w, 0)
    p11 = _pixel_to_geo(gt, w, h)
    p01 = _pixel_to_geo(gt, 0, h)
    return _polygon_from_ring([p00, p10, p11, p01]), srs


def _length_m_from_raster_bounds(
    raster_path: Path, target_metric_srs: osr.SpatialReference
) -> Optional[float]:
    try:
        poly, src_srs = _raster_bounds_polygon(raster_path)
        poly_m = _transform_geometry(poly, src_srs, target_metric_srs)
        minx, maxx, _, _ = poly_m.GetEnvelope()
        length_m = float(maxx - minx)
        if not math.isfinite(length_m):
            return None
        return max(0.0, length_m)
    except Exception:
        return None


def _compute_scan_direction(
    fp_geom_utm: ogr.Geometry,
) -> Tuple[float, float, float]:
    """Compute scan direction unit vector and scan-axis length from footprint.

    Uses Shapely's minimum_rotated_rectangle to find the long axis of the
    footprint polygon (= the scan direction for KH-9 panoramic imagery).

    Returns (scan_dx, scan_dy, scan_length_m).
    Raises RuntimeError if Shapely unavailable or MRR fails.
    """
    if not _HAS_SHAPELY:
        raise RuntimeError("Shapely required for scan-direction tiling but not installed.")
    shp = _shapely_wkt.loads(fp_geom_utm.ExportToWkt())
    mrr = shp.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    # Two candidate edges
    e1 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e2 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    len1 = math.hypot(*e1)
    len2 = math.hypot(*e2)
    if len1 >= len2:
        dx, dy, length = e1[0] / len1, e1[1] / len1, len1
    else:
        dx, dy, length = e2[0] / len2, e2[1] / len2, len2
    # Ensure scan direction points roughly east (positive dx)
    if dx < 0:
        dx, dy = -dx, -dy
    return dx, dy, length


def _project_geom_onto_axis(
    geom_utm: ogr.Geometry, axis_dx: float, axis_dy: float
) -> Tuple[float, float]:
    """Project an OGR geometry's vertices onto a direction axis.

    Returns (min_proj, max_proj) — the extent along the axis in metres.
    """
    wkt_str = geom_utm.ExportToWkt()
    if _HAS_SHAPELY:
        shp = _shapely_wkt.loads(wkt_str)
        if hasattr(shp, 'exterior'):
            coords = list(shp.exterior.coords)
        else:
            # MultiPolygon or GeometryCollection — union all coords
            coords = []
            for g in shp.geoms if hasattr(shp, 'geoms') else [shp]:
                if hasattr(g, 'exterior'):
                    coords.extend(g.exterior.coords)
    else:
        # Fallback: parse ring from OGR
        ring = geom_utm.GetGeometryRef(0) if geom_utm.GetGeometryCount() > 0 else geom_utm
        coords = [ring.GetPoint(i)[:2] for i in range(ring.GetPointCount())]
    projections = [x * axis_dx + y * axis_dy for x, y in coords]
    return min(projections), max(projections)


def _resolve_image_footprint_shp(image_id: str, mosaics_root: Path, aux_root: Path) -> Path:
    candidates = [
        mosaics_root / image_id / "footprint" / f"{image_id}_footprint.shp",
        mosaics_root / image_id / "footprint" / f"{image_id}.shp",
        aux_root / DEFAULT_IM_FP_FROM_META_DIRNAME / f"{image_id}.shp",
    ]
    for p in candidates:
        if p.is_file():
            return p
    tried = "\n  - ".join(str(p) for p in candidates)
    raise RuntimeError(f"No footprint shapefile found for {image_id}. Tried:\n  - {tried}")


def _read_polygon_geom(path: Path) -> Tuple[ogr.Geometry, osr.SpatialReference]:
    ds = ogr.Open(str(path))
    if ds is None:
        raise RuntimeError(f"Cannot open footprint shapefile: {path}")
    lyr = ds.GetLayer(0)
    if lyr is None:
        ds = None
        raise RuntimeError(f"No layer found in footprint shapefile: {path}")
    srs = lyr.GetSpatialRef()
    if srs is None:
        ds = None
        raise RuntimeError(f"Footprint shapefile has no CRS: {path}")
    _set_traditional_axis(srs)
    geom_union: Optional[ogr.Geometry] = None
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None:
            continue
        g2 = g.Clone()
        if geom_union is None:
            geom_union = g2
        else:
            geom_union = geom_union.Union(g2)
    ds = None
    if geom_union is None or geom_union.IsEmpty():
        raise RuntimeError(f"Footprint shapefile has no valid geometry: {path}")
    if not geom_union.IsValid():
        geom_union = geom_union.Buffer(0)
    if geom_union is None or geom_union.IsEmpty():
        raise RuntimeError(f"Footprint geometry empty after fix: {path}")
    return geom_union, _clone_srs(srs)


def _quad_corners_lonlat_from_footprint(path: Path) -> List[Tuple[float, float]]:
    geom, srs = _read_polygon_geom(path)
    ll = osr.SpatialReference()
    ll.ImportFromEPSG(4326)
    _set_traditional_axis(ll)
    geom_ll = _transform_geometry(geom, srs, ll)

    poly = geom_ll
    if geom_ll.GetGeometryType() in (ogr.wkbMultiPolygon, ogr.wkbMultiPolygon25D):
        if geom_ll.GetGeometryCount() < 1:
            raise RuntimeError(f"Empty MultiPolygon footprint: {path}")
        poly = geom_ll.GetGeometryRef(0).Clone()
    ring = poly.GetGeometryRef(0)
    if ring is None:
        raise RuntimeError(f"Footprint polygon has no exterior ring: {path}")

    pts: List[Tuple[float, float]] = []
    n = ring.GetPointCount()
    for i in range(max(0, n - 1)):
        x, y, _ = ring.GetPoint(i)
        pts.append((float(x), float(y)))
    if len(pts) != 4:
        raise RuntimeError(
            f"Footprint for {path.name} must have exactly 4 corners, got {len(pts)}. "
            "Use a 4-corner strip footprint polygon."
        )
    return pts


def _lerp_xy(a: Tuple[float, float], b: Tuple[float, float], t: float) -> Tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _tile_polygon_from_quad_lonlat(
    quad_ll: List[Tuple[float, float]],
    s0: float,
    s1: float,
) -> ogr.Geometry:
    p0, p1, p2, p3 = quad_ll
    q0 = _lerp_xy(p0, p1, s0)
    q1 = _lerp_xy(p0, p1, s1)
    q2 = _lerp_xy(p3, p2, s1)
    q3 = _lerp_xy(p3, p2, s0)
    return _polygon_from_ring([q0, q1, q2, q3])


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
        val2_dir=asp_dir / "val2",
        val_pt_dir=asp_dir / "val_post_translate",
        val3_dir=asp_dir / "val3",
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
        paths.val2_dir,
        paths.report_dir,
    ]:
        ensure_dir(p)
    # rpc_dir, rpc_tiles_byimage_dir, rpc_footprints_dir, tmp_rpc_dir are
    # created on demand — in AOI mode they live under <rpc_root>/<aoi>/<pair>/
    # instead of <rpc_root>/<pair>/.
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
    if ctx.args.aoi_path:
        _aoi_p = Path(ctx.args.aoi_path)
        _aoi_nm = _aoi_p.parent.name if _aoi_p.stem.lower() == "boundary" else _aoi_p.stem
        _ok(f"RPC output dir: {ctx.results_rpc_root / _aoi_nm / pair_name}")
    else:
        _ok(f"RPC output dir: {paths.rpc_dir}")
    pair_done_stamp = paths.report_dir / "PAIR_PIPELINE_DONE.txt"
    if ctx.args.stage_scope != "postprocessing_only" and ctx.args.resume and is_nonempty_file(pair_done_stamp):
        _ok(f"Resume: pair already completed ({pair_done_stamp})")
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

        # ── Adaptive pitch ────────────────────────────────────────────
        base_sample = Path(ctx.args.sample_tsai)
        sample_pitch = 0.000112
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
            dry_run=ctx.args.dry_run,
        )
        run_cam_gen(
            sub2,
            c2_file,
            adapted_sample,
            ref_utm,
            init2,
            camgen_gcp2,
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

    # Always use corner GCPs generated by cam_gen. Optionally append external GCPs.
    gcp_files: List[Path] = [camgen_gcp1, camgen_gcp2]
    if ctx.args.use_gcp:
        extra_gcp_files = discover_gcp_files_for_pair(
            ctx,
            img1,
            img2,
            sub1,
            sub2,
            paths.cam_dir / "gcp_generated",
        )
        for g in extra_gcp_files:
            if g not in gcp_files:
                gcp_files.append(g)
        if extra_gcp_files:
            _ok(f"External GCPs added: {len(extra_gcp_files)}")
    _ok(f"Using {len(gcp_files)} GCP file(s) in BA (including cam_gen corner GCPs).")

    # BA pass1
    ba1_prefix = paths.ba1_dir / "run"
    ref1_p1_copy = paths.cam_dir / f"{img1}_sub16_refined_pass1.tsai"
    ref2_p1_copy = paths.cam_dir / f"{img2}_sub16_refined_pass1.tsai"
    if ctx.args.resume and is_nonempty_file(ref1_p1_copy) and is_nonempty_file(ref2_p1_copy):
        ref1_p1 = ref1_p1_copy
        ref2_p1 = ref2_p1_copy
        _ok("Resume: reuse BA pass1 refined cameras")
    else:
        run_ba_pass(
            pass_name="pass1",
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
            pass2_intrinsics=False,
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

    # BA pass2
    ba2_prefix = paths.ba2_dir / "run"
    ref1_p2_copy = paths.cam_dir / f"{img1}_sub16_refined_pass2.tsai"
    ref2_p2_copy = paths.cam_dir / f"{img2}_sub16_refined_pass2.tsai"
    if ctx.args.resume and is_nonempty_file(ref1_p2_copy) and is_nonempty_file(ref2_p2_copy):
        ref1_p2 = ref1_p2_copy
        ref2_p2 = ref2_p2_copy
        _ok("Resume: reuse BA pass2 refined cameras")
    else:
        run_ba_pass(
            pass_name="pass2",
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
            pass2_intrinsics=True,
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

    # val2 mapproject
    map2_1 = paths.val2_dir / f"{img1}.map_pass2.tif"
    map2_2 = paths.val2_dir / f"{img2}.map_pass2.tif"
    if ctx.args.resume and is_valid_raster(map2_1) and is_valid_raster(map2_2):
        _ok("Resume: reuse val2 mapproject outputs")
    else:
        _step("mapproject - val2")
        run_mapproject(ref_blur, sub1, ref1_p2, map2_1, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)
        run_mapproject(ref_blur, sub2, ref2_p2, map2_2, epsg, ctx.args.map_tr, dry_run=ctx.args.dry_run)

    # BA report
    report_md = paths.report_dir / "BA_REPORT.md"
    if not ctx.args.dry_run and (not (ctx.args.resume and is_nonempty_file(report_md))):
        write_ba_report(report_md, pair_name, ba1_prefix, ba2_prefix, gcp_files, epsg)
    elif ctx.args.resume and is_nonempty_file(report_md):
        _ok("Resume: reuse BA report")
    _ok(f"BA report: {report_md}")

    # Infer full-res cameras from refined sub16 cameras
    full_cam1 = paths.cam_dir / f"{img1}_fullres_refined.tsai"
    full_cam2 = paths.cam_dir / f"{img2}_fullres_refined.tsai"
    if ctx.args.resume and is_nonempty_file(full_cam1) and is_nonempty_file(full_cam2):
        _ok("Resume: reuse full-resolution refined cameras")
    else:
        _step("Infer full-resolution mosaic cameras")
    if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(full_cam1) and is_nonempty_file(full_cam2)):
        infer_fullres_camera(ref1_p2, sub1, full1, full_cam1, preserve_scan_time=True)
        infer_fullres_camera(ref2_p2, sub2, full2, full_cam2, preserve_scan_time=True)
    _ok(f"Full-res camera: {full_cam1.name}")
    _ok(f"Full-res camera: {full_cam2.name}")

    if ctx.args.stage_scope == "processing_only":
        if not ctx.args.dry_run:
            processing_done = paths.report_dir / "PAIR_PROCESSING_DONE.txt"
            processing_done.write_text(
                f"pair={pair_name}\ncompleted_at={datetime.now().isoformat()}\n",
                encoding="utf-8",
            )
        _ok("Stage scope processing_only: skipping RPC/NITF generation stage.")
        return True

    # RPC/NITF for mosaics (full mosaic when valid; auto-tiles when oversized)
    if ctx.args.aoi_path:
        _s_aoi_p = Path(ctx.args.aoi_path)
        _s_aoi_nm = _s_aoi_p.parent.name if _s_aoi_p.stem.lower() == "boundary" else _s_aoi_p.stem
        _nitf_sentinel = ctx.results_rpc_root / _s_aoi_nm / pair_name / "COPIED_TO_WINDOWS.txt"
    else:
        _nitf_sentinel = paths.rpc_dir / "COPIED_TO_WINDOWS.txt"
    if ctx.args.resume and is_nonempty_file(_nitf_sentinel):
        _ok(f"Resume: NITF already copied to Windows ({_nitf_sentinel}). Skipping.")
        return True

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
        ensure_dir(paths.rpc_tiles_byimage_dir)
        m_ntf = paths.rpc_tiles_byimage_dir / f"{image_id}_rpc00b.ntf"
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
            ensure_dir(paths.rpc_footprints_dir)
            shp = paths.rpc_footprints_dir / f"{m_ntf.stem}.shp"
            if not (ctx.args.resume and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, m_ntf.stem, corners)
        _ok(f"Mosaic RPC output: {m_ntf.name}")

    def _build_tile_rpc(image_id: str, full_img: Path, full_cam: Path, num_tiles: int) -> None:
        _open_tile_stage_once()
        by_img = paths.rpc_tiles_byimage_dir
        ensure_dir(by_img)
        ensure_dir(paths.rpc_footprints_dir)
        tile_cam_dir = paths.cam_dir / "tiles" / image_id
        ensure_dir(tile_cam_dir)
        w, h = image_dims(full_img)
        windows = compute_x_tiles(w, h, num_tiles, FORCED_TILE_OVERLAP)
        keep_indices = middle_only_tile_indices(num_tiles)
        _warn("Computing RPC for middle tiles only, due to cam2rpc limitations for KH9 imagery")
        selected = [(idx, windows[idx - 1]) for idx in keep_indices]
        iterable = tqdm(selected, desc=f"Tile RPC {image_id}", unit="tile") if tqdm else selected
        for idx, (xoff, yoff, xsize, ysize) in iterable:
            tile_base = f"{image_id}_tile{idx}"
            tile_tif = by_img / f"{tile_base}.tif"
            tile_cam = tile_cam_dir / f"{tile_base}.tsai"
            tile_ntf = by_img / f"{tile_base}_rpc00b.ntf"
            shp = paths.rpc_footprints_dir / f"{tile_ntf.stem}.shp"

            if ctx.args.resume and is_nonempty_file(tile_ntf) and is_nonempty_file(shp):
                if not ctx.args.dry_run and tile_tif.exists():
                    try:
                        tile_tif.unlink()
                    except OSError as e:
                        _warn(f"Could not remove intermediate tile TIFF {tile_tif}: {e}")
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
            if not ctx.args.dry_run and tile_tif.exists():
                try:
                    tile_tif.unlink()
                except OSError as e:
                    _warn(f"Could not remove intermediate tile TIFF {tile_tif}: {e}")
        _ok(f"Tiling complete for {image_id}: {len(selected)} tile(s) processed (of {len(windows)} total)")

    _, _, _, utm_srs = _raster_spatial_info(ref_utm)

    _nitf_candidates_pp = []
    for _iid, _fimg, _fcam in [
        (img1, full1, full_cam1),
        (img2, full2, full_cam2),
    ]:
        _cam_letter, _ = parse_cam_frame(_iid)
        if _cam_letter == "F" and not ctx.args.tile_F_cam:
            _ok(f"Skipping NITF for {_iid} (--no-tile-F-cam)")
            continue
        if _cam_letter == "A" and not ctx.args.tile_A_cam:
            _ok(f"Skipping NITF for {_iid} (--no-tile-A-cam)")
            continue
        _nitf_candidates_pp.append((_iid, _fimg, _fcam))

    if not _nitf_candidates_pp:
        _warn("No images selected for NITF generation (check --tile-F-cam / --tile-A-cam).")

    for image_id, full_img, full_cam in _nitf_candidates_pp:
        w, h = image_dims(full_img)
        dims_ok = rpc00b_dims_supported(w, h, RPC00B_MAX_OFF_DEFAULT)
        map2_img = paths.val2_dir / f"{image_id}.map_pass2.tif"
        length_m = _length_m_from_raster_bounds(map2_img, utm_srs) if is_valid_raster(map2_img) else None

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

        if length_m is not None and length_m > MAX_NITF_LENGTH_M:
            if tile_count_satisfies_rpc00b(w, h, 2, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT):
                _warn(
                    f"Estimated NITF length for {image_id} is {length_m/1000.0:.1f} km (> 55.0 km). "
                    "Tiling mosaic in 2 tiles and generating NITF RPC for each tile."
                )
                _build_tile_rpc(image_id, full_img, full_cam, 2)
            else:
                min_tiles = min_tiles_for_rpc00b(w, h, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT)
                _warn(
                    f"Estimated NITF length for {image_id} is {length_m/1000.0:.1f} km (> 55.0 km), "
                    f"but 2 tiles are not RPC00B-safe. Using {min_tiles} tiles instead."
                )
                _build_tile_rpc(image_id, full_img, full_cam, min_tiles)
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

    if not ctx.args.dry_run:
        pair_done_stamp.write_text(
            f"pair={pair_name}\ncompleted_at={datetime.now().isoformat()}\n",
            encoding="utf-8",
        )
        remove_dir_if_empty(paths.rpc_mosaic_dir)

    # ── Copy NITF outputs to final destination (e.g. Windows path) ────
    if not ctx.args.dry_run and ctx.args.final_nitf_root:
        final_root = Path(ctx.args.final_nitf_root)
        final_pair_dir = final_root / pair_name
        sentinel_path = paths.rpc_dir / "COPIED_TO_WINDOWS.txt"
        _section(f"Copying NITFs to {final_pair_dir}")

        copied_count = 0
        for subdir_name, src_dir in [
            ("NITF_Images", paths.rpc_tiles_byimage_dir),
            ("NITF_footprints", paths.rpc_footprints_dir),
        ]:
            if not src_dir.is_dir():
                continue
            dst_dir = final_pair_dir / subdir_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_file in sorted(src_dir.iterdir()):
                if src_file.is_file():
                    shutil.copy2(src_file, dst_dir / src_file.name)
                    copied_count += 1
        _ok(f"Copied {copied_count} file(s) to {final_pair_dir}")

        if copied_count > 0:
            # Delete NITF dirs from WSL
            for d in (paths.rpc_tiles_byimage_dir, paths.rpc_footprints_dir):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)

            entry = (
                f"pair={pair_name}\n"
                f"copied_to={final_pair_dir}\n"
                f"copied_at={datetime.now().isoformat()}\n"
                f"files_copied={copied_count}\n\n"
            )
            with open(sentinel_path, "a", encoding="utf-8") as f:
                f.write(entry)
            _ok(f"Sentinel updated: {sentinel_path.name}")
        else:
            # Check: NITFs may already exist at destination from a prior copy
            _final_nitf_imgs = final_pair_dir / "NITF_Images"
            _already_at_dest = (
                sorted(_final_nitf_imgs.glob(f"*_rpc00b.ntf"))
                if _final_nitf_imgs.is_dir()
                else []
            )
            if _already_at_dest:
                _ok(
                    f"NITFs for {pair_name} already at destination "
                    f"({len(_already_at_dest)} file(s)). Nothing to copy."
                )
            else:
                _warn(
                    f"No NITF files produced for {pair_name} — "
                    f"sentinel NOT written, pair will be retried on next run."
                )

    _ok(f"Pair completed: {pair_name}")
    return True


# -----------------------------------------------------------------------------
# C1-only orchestration
# -----------------------------------------------------------------------------

def process_pair_rpc_only(ctx: RunContext, pair: PairCandidate) -> bool:
    """
    Run only RPC/NITF generation using existing B2 outputs.
    This intentionally avoids re-running camera refinement.
    """
    img1, img2 = normalize_pair(pair.img1, pair.img2)
    cam1, frame1 = parse_cam_frame(img1)
    cam2, frame2 = parse_cam_frame(img2)
    if cam1 == cam2:
        raise RuntimeError(f"Invalid pair with same camera type: {img1}, {img2}")
    if frame1 == frame2:
        raise RuntimeError(f"Invalid same-frame pair rejected: {img1}, {img2}")

    pair_name = f"{img1}_{img2}"
    _section(f"Pair RPC Pipeline - {pair_name}")
    paths = build_pair_paths(ctx, pair_name)
    _ok(f"ASP output dir: {paths.asp_dir}")
    if ctx.args.aoi_path:
        _aoi_p = Path(ctx.args.aoi_path)
        _aoi_nm = _aoi_p.parent.name if _aoi_p.stem.lower() == "boundary" else _aoi_p.stem
        _ok(f"RPC output dir: {ctx.results_rpc_root / _aoi_nm / pair_name}")
    else:
        _ok(f"RPC output dir: {paths.rpc_dir}")

    if ctx.args.aoi_path:
        _s_aoi_p = Path(ctx.args.aoi_path)
        _s_aoi_nm = _s_aoi_p.parent.name if _s_aoi_p.stem.lower() == "boundary" else _s_aoi_p.stem
        sentinel_path = ctx.results_rpc_root / _s_aoi_nm / pair_name / "COPIED_TO_WINDOWS.txt"
    else:
        sentinel_path = paths.rpc_dir / "COPIED_TO_WINDOWS.txt"
    if ctx.args.resume and is_nonempty_file(sentinel_path):
        _ok(f"Resume: NITF already copied to Windows ({sentinel_path}). Skipping.")
        return True

    full1, _ = get_mosaic_paths(img1, ctx.mosaics_root)
    full2, _ = get_mosaic_paths(img2, ctx.mosaics_root)
    ref_utm = paths.dem_dir / "ref_utm.tif"
    if not is_valid_raster(ref_utm):
        _warn(f"DEM prep raster missing for {pair_name}: {ref_utm}. Regenerating...")
        ref_utm, _, _ = prep_pair_dem(ctx, img1, img2, paths)
        if not is_valid_raster(ref_utm):
            raise RuntimeError(
                f"Failed to regenerate DEM prep raster for {pair_name}: {ref_utm}."
            )

    full_cam1 = paths.cam_dir / f"{img1}_fullres_refined.tsai"
    full_cam2 = paths.cam_dir / f"{img2}_fullres_refined.tsai"
    missing_cams = [p for p in [full_cam1, full_cam2] if not is_nonempty_file(p)]
    if missing_cams:
        missing_txt = ", ".join(str(p) for p in missing_cams)
        raise RuntimeError(
            f"Missing full-resolution refined camera(s) for {pair_name}: {missing_txt}. "
            "Run Stage B2 first."
        )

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
        ensure_dir(paths.rpc_tiles_byimage_dir)
        m_ntf = paths.rpc_tiles_byimage_dir / f"{image_id}_rpc00b.ntf"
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
            ensure_dir(paths.rpc_footprints_dir)
            shp = paths.rpc_footprints_dir / f"{m_ntf.stem}.shp"
            if not (ctx.args.resume and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, m_ntf.stem, corners)
        _ok(f"Mosaic RPC output: {m_ntf.name}")

    def _build_tile_rpc(
        image_id: str,
        full_img: Path,
        full_cam: Path,
        num_tiles: int,
        *,
        keep_indices: Optional[List[int]] = None,
        use_middle_only: bool = True,
        resume_mode: Optional[bool] = None,
    ) -> None:
        _open_tile_stage_once()
        by_img = paths.rpc_tiles_byimage_dir
        ensure_dir(by_img)
        ensure_dir(paths.rpc_footprints_dir)
        tile_cam_dir = paths.cam_dir / "tiles" / image_id
        ensure_dir(tile_cam_dir)
        w, h = image_dims(full_img)
        windows = compute_x_tiles(w, h, num_tiles, FORCED_TILE_OVERLAP)

        if keep_indices is None:
            keep_indices = middle_only_tile_indices(num_tiles) if use_middle_only else list(range(1, len(windows) + 1))
        keep_indices = sorted({i for i in keep_indices if 1 <= i <= len(windows)})
        if not keep_indices:
            raise RuntimeError(f"No tile indices selected for {image_id} (num_tiles={num_tiles}).")

        if use_middle_only:
            _warn("Computing RPC for middle tiles only, due to cam2rpc limitations for KH9 imagery")

        selected = [(idx, windows[idx - 1]) for idx in keep_indices]
        iterable = tqdm(selected, desc=f"Tile RPC {image_id}", unit="tile") if tqdm else selected
        resume_on = ctx.args.resume if resume_mode is None else bool(resume_mode)

        for idx, (xoff, yoff, xsize, ysize) in iterable:
            tile_base = f"{image_id}_tile{idx}"
            tile_tif = by_img / f"{tile_base}.tif"
            tile_cam = tile_cam_dir / f"{tile_base}.tsai"
            tile_ntf = by_img / f"{tile_base}_rpc00b.ntf"
            shp = paths.rpc_footprints_dir / f"{tile_ntf.stem}.shp"

            if resume_on and is_nonempty_file(tile_ntf) and is_nonempty_file(shp):
                continue

            if not (resume_on and is_valid_raster(tile_tif)):
                gdal_translate_crop(full_img, tile_tif, xoff, yoff, xsize, ysize, ctx.args.dry_run)
            if not ctx.args.dry_run and not (resume_on and is_nonempty_file(tile_cam)):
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
            if resume_on and is_nonempty_file(tile_ntf):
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
            if not ctx.args.dry_run and not (resume_on and is_nonempty_file(shp)):
                write_single_footprint_shp(shp, tile_ntf.stem, corners_tile)
        _ok(f"Tiling complete for {image_id}: {len(selected)} tile(s) processed (of {len(windows)} total)")

    def _cleanup_tile_attempt_outputs(image_id: str, mosaic_stem: str, tile_indices: List[int]) -> None:
        by_img = paths.rpc_tiles_byimage_dir
        tile_cam_dir = paths.cam_dir / "tiles" / image_id
        exts = [".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".fix"]
        for idx in sorted(set(tile_indices)):
            base = f"{mosaic_stem}_tile{idx}"
            for p in [
                by_img / f"{base}.tif",
                by_img / f"{base}_rpc00b.ntf",
                tile_cam_dir / f"{base}.tsai",
            ]:
                if p.exists():
                    p.unlink()
            shp_stem = paths.rpc_footprints_dir / f"{base}_rpc00b"
            for ext in exts:
                p = Path(f"{shp_stem}{ext}")
                if p.exists():
                    p.unlink()

    _, _, _, utm_srs = _raster_spatial_info(ref_utm)

    aoi_geom_utm: Optional[ogr.Geometry] = None
    aoi_geom_utm_unbuffered: Optional[ogr.Geometry] = None  # for tiling easting range
    aoi_utm_srs: Optional[osr.SpatialReference] = None
    if ctx.args.aoi_path:
        aoi_path = Path(ctx.args.aoi_path)
        if not aoi_path.is_file():
            raise RuntimeError(f"AOI vector does not exist: {aoi_path}")
        # Derive AOI name: if file is boundary.*, use parent dir name
        if aoi_path.stem.lower() == "boundary":
            aoi_name = aoi_path.parent.name
        else:
            aoi_name = aoi_path.stem
        aoi_union, aoi_srs = _read_union_aoi_geometry(aoi_path, ctx.args.aoi_layer)
        aoi_geom_utm_unbuffered = _transform_geometry(aoi_union, aoi_srs, utm_srs)
        if aoi_geom_utm_unbuffered is None or aoi_geom_utm_unbuffered.IsEmpty():
            raise RuntimeError("AOI geometry is empty after reprojection.")
        if not aoi_geom_utm_unbuffered.IsValid():
            aoi_geom_utm_unbuffered = aoi_geom_utm_unbuffered.Buffer(0)
        # Buffered version for intersection/coverage checks
        if ctx.args.aoi_buffer_m > 0:
            aoi_geom_utm = aoi_geom_utm_unbuffered.Buffer(float(ctx.args.aoi_buffer_m))
        else:
            aoi_geom_utm = aoi_geom_utm_unbuffered.Clone()
        if aoi_geom_utm is None or aoi_geom_utm.IsEmpty():
            raise RuntimeError("AOI geometry is empty after buffer.")
        if not aoi_geom_utm.IsValid():
            aoi_geom_utm = aoi_geom_utm.Buffer(0)
        if aoi_geom_utm is None or aoi_geom_utm.IsEmpty():
            raise RuntimeError("AOI geometry became empty after validity fix.")
        aoi_utm_srs = utm_srs
        # In AOI mode, tmp_rpc lives under the AOI/pair dir, not the pair-only dir
        aoi_pair_base = ctx.results_rpc_root / aoi_name / paths.pair_name
        paths.tmp_rpc_dir = aoi_pair_base / "tmp_rpc"
        ensure_dir(paths.tmp_rpc_dir)
        # Remove the stale pair-level rpc_dir (and its empty subdirs) that
        # may have been created by stage_b1 in older runs.
        _pair_rpc_dir = ctx.results_rpc_root / paths.pair_name
        if _pair_rpc_dir.is_dir():
            remove_dir_tree_if_empty(_pair_rpc_dir)
        _warn(
            f"AOI mode enabled: {aoi_path.name}, buffer={ctx.args.aoi_buffer_m:.1f} m, "
            f"rpc_overextend={ctx.args.rpc_overextend_m:.0f} m/side, "
            f"coverage>={ctx.args.aoi_coverage_threshold:.3f}"
        )

    ll_srs = osr.SpatialReference()
    ll_srs.ImportFromEPSG(4326)
    _set_traditional_axis(ll_srs)

    _nitf_candidates = []
    for _iid, _fimg, _fcam in [
        (img1, full1, full_cam1),
        (img2, full2, full_cam2),
    ]:
        _cam_letter, _ = parse_cam_frame(_iid)
        if _cam_letter == "F" and not ctx.args.tile_F_cam:
            _ok(f"Skipping NITF for {_iid} (--no-tile-F-cam)")
            continue
        if _cam_letter == "A" and not ctx.args.tile_A_cam:
            _ok(f"Skipping NITF for {_iid} (--no-tile-A-cam)")
            continue
        _nitf_candidates.append((_iid, _fimg, _fcam))

    if not _nitf_candidates:
        _warn("No images selected for NITF generation (check --tile-F-cam / --tile-A-cam).")

    for image_id, full_img, full_cam in _nitf_candidates:
        w, h = image_dims(full_img)
        dims_ok = rpc00b_dims_supported(w, h, RPC00B_MAX_OFF_DEFAULT)
        map2_img = paths.val2_dir / f"{image_id}.map_pass2.tif"
        length_m = _length_m_from_raster_bounds(map2_img, utm_srs) if is_valid_raster(map2_img) else None

        if aoi_geom_utm is not None and aoi_utm_srs is not None:
            # ── RPC-guided AOI tiling ────────────────────────────────
            # Uses full-mosaic RPC + inverse RPC to project AOI polygon
            # to exact pixel coordinates, then tiles with configurable
            # overlap.  Replaces legacy scan-direction approach.
            #
            # Steps:
            #   1) cam2rpc on full mosaic → full-mosaic RPC TIF
            #   2) Inverse RPC: project buffered AOI vertices → pixel coords
            #   3) Compute pixel bounding box, split into tiles ≤ 55 km
            #      with user-specified overlap (--aoi-overlap-m)
            #   4) Per tile: chip, infer camera, cam2rpc, build NITF RPC00B

            # ── Resume: skip image entirely if tile NITFs already exist ──
            _aoi_pair_dir_early = ctx.results_rpc_root / aoi_name / paths.pair_name
            _aoi_nitf_dir_early = _aoi_pair_dir_early / "NITF_Images"
            _aoi_fp_dir_early = _aoi_pair_dir_early / "NITF_footprints"
            if ctx.args.resume:
                _skip_image = False
                # Check 1: local NITF dir
                if _aoi_nitf_dir_early.is_dir():
                    existing_ntfs = sorted(_aoi_nitf_dir_early.glob(f"{image_id}__*_rpc00b.ntf"))
                    if existing_ntfs:
                        all_have_fp = all(
                            (_aoi_fp_dir_early / f"{ntf.stem}.shp").is_file()
                            for ntf in existing_ntfs
                        )
                        if all_have_fp:
                            _ok(
                                f"Resume: {len(existing_ntfs)} NITF tile(s) already exist "
                                f"for {image_id} in {_aoi_nitf_dir_early.name}/ — skipping."
                            )
                            _skip_image = True
                # Check 2: final-nitf-root (NITFs may have been copied and removed locally)
                if not _skip_image and ctx.args.final_nitf_root:
                    final_nitf_imgs = Path(ctx.args.final_nitf_root) / aoi_name / "NITF_Images"
                    if final_nitf_imgs.is_dir():
                        final_ntfs = sorted(final_nitf_imgs.glob(f"{image_id}__*_rpc00b.ntf"))
                        if final_ntfs:
                            final_fp_dir = Path(ctx.args.final_nitf_root) / aoi_name / "NITF_footprints"
                            all_have_fp = all(
                                (final_fp_dir / f"{ntf.stem}.shp").is_file()
                                for ntf in final_ntfs
                            )
                            if all_have_fp:
                                _ok(
                                    f"Resume: {len(final_ntfs)} NITF tile(s) for {image_id} "
                                    f"found in final-nitf-root — skipping."
                                )
                                _skip_image = True
                if _skip_image:
                    continue

            # ── Step 1: Full-mosaic RPC ──────────────────────────────
            _step(f"Computing full-mosaic RPC for {image_id}")
            rpc_tmp_dir = paths.tmp_rpc_dir / f"fullmosaic_rpc_{image_id}"
            ensure_dir(rpc_tmp_dir)
            fm_rpc_xml = rpc_tmp_dir / f"{image_id}_fullmosaic_rpc.xml"
            fm_rpc_tif = fm_rpc_xml.with_suffix(".tif")

            if ctx.args.resume and is_nonempty_file(fm_rpc_tif):
                _ok(f"Resume: reuse full-mosaic RPC: {fm_rpc_tif.name}")
            else:
                run_cmd(
                    [
                        cam2rpc_bin, "-t", "opticalbar",
                        str(full_img), str(full_cam), str(fm_rpc_xml),
                        "--dem-file", str(ref_utm),
                        "--save-tif-image",
                    ],
                    dry_run=ctx.args.dry_run,
                )
            if not ctx.args.dry_run and not is_nonempty_file(fm_rpc_tif):
                raise RuntimeError(f"cam2rpc did not produce full-mosaic RPC TIF: {fm_rpc_tif}")

            # ── Step 2: AOI → pixel bounds via inverse RPC ───────────
            _step(f"Projecting AOI to pixel space for {image_id}")

            # Get AOI in lon/lat, apply buffer
            aoi_ll = _transform_geometry(aoi_geom_utm_unbuffered, aoi_utm_srs, ll_srs)
            if ctx.args.aoi_buffer_m > 0:
                aoi_ll_buffered = _transform_geometry(
                    aoi_geom_utm_unbuffered.Buffer(float(ctx.args.aoi_buffer_m)),
                    aoi_utm_srs, ll_srs,
                )
            else:
                aoi_ll_buffered = aoi_ll.Clone()

            # Get average height from DEM at AOI centroid
            centroid_ll = aoi_ll.Centroid()
            h_avg = 500.0
            try:
                dem_ds = gdal.Open(str(ref_utm), gdal.GA_ReadOnly)
                if dem_ds:
                    dem_gt = dem_ds.GetGeoTransform()
                    dem_srs_tmp = osr.SpatialReference()
                    dem_srs_tmp.ImportFromWkt(dem_ds.GetProjectionRef())
                    _set_traditional_axis(dem_srs_tmp)
                    c_in_dem = _transform_geometry(centroid_ll, ll_srs, dem_srs_tmp)
                    col_d = int((c_in_dem.GetX() - dem_gt[0]) / dem_gt[1])
                    row_d = int((c_in_dem.GetY() - dem_gt[3]) / dem_gt[5])
                    col_d = max(0, min(dem_ds.RasterXSize - 1, col_d))
                    row_d = max(0, min(dem_ds.RasterYSize - 1, row_d))
                    val = float(dem_ds.GetRasterBand(1).ReadAsArray(col_d, row_d, 1, 1)[0, 0])
                    dem_ds = None
                    if math.isfinite(val) and val > -500:
                        h_avg = val
            except Exception:
                pass
            _ok(f"AOI centroid height from DEM: {h_avg:.0f} m")

            # Compute image footprint in lon/lat from RPC metadata
            # (LONG_OFF ± LONG_SCALE, LAT_OFF ± LAT_SCALE), then clip AOI
            # to it so we only inverse-project vertices within image coverage.
            # Using RPC metadata bounds instead of forward-projecting pixel
            # corners, because gdaltransform -rpc forward can fail for
            # corners outside the DEM used during cam2rpc.
            if not ctx.args.dry_run:
                rpc_md, rpc_w, rpc_h = load_rpc_metadata(gdalinfo_bin, fm_rpc_tif, dry_run=False)
                lon_off = float(rpc_md.get("LONG_OFF", 22.0))
                lon_scale = float(rpc_md.get("LONG_SCALE", 2.0))
                lat_off = float(rpc_md.get("LAT_OFF", 41.0))
                lat_scale = float(rpc_md.get("LAT_SCALE", 0.5))
                fp_min_lon = lon_off - lon_scale
                fp_max_lon = lon_off + lon_scale
                fp_min_lat = lat_off - lat_scale
                fp_max_lat = lat_off + lat_scale

                fp_ring = ogr.Geometry(ogr.wkbLinearRing)
                fp_ring.AddPoint(fp_min_lon, fp_max_lat)  # UL
                fp_ring.AddPoint(fp_max_lon, fp_max_lat)  # UR
                fp_ring.AddPoint(fp_max_lon, fp_min_lat)  # LR
                fp_ring.AddPoint(fp_min_lon, fp_min_lat)  # LL
                fp_ring.AddPoint(fp_min_lon, fp_max_lat)  # close
                fp_poly = ogr.Geometry(ogr.wkbPolygon)
                fp_poly.AddGeometry(fp_ring)
                fp_poly.AssignSpatialReference(ll_srs)
                _ok(
                    f"Image RPC domain for {image_id}: "
                    f"lon=[{fp_min_lon:.3f}, {fp_max_lon:.3f}], "
                    f"lat=[{fp_min_lat:.3f}, {fp_max_lat:.3f}]"
                )

                # Clip buffered AOI to image footprint
                clipped_aoi = aoi_ll_buffered.Intersection(fp_poly)
                if clipped_aoi is None or clipped_aoi.IsEmpty():
                    _warn(f"AOI does not intersect image footprint for {image_id}. Skipping.")
                    continue
                if not clipped_aoi.IsValid():
                    clipped_aoi = clipped_aoi.Buffer(0)
                clipped_env = clipped_aoi.GetEnvelope()
                _ok(
                    f"Clipped AOI extent: lon=[{clipped_env[0]:.4f}, {clipped_env[1]:.4f}], "
                    f"lat=[{clipped_env[2]:.4f}, {clipped_env[3]:.4f}]"
                )
            else:
                clipped_aoi = aoi_ll_buffered

            # ── AOI mode: output under <rpc_root>/<aoi_name>/<pair_name>/ ──
            aoi_pair_dir = ctx.results_rpc_root / aoi_name / paths.pair_name
            aoi_nitf_dir = aoi_pair_dir / "NITF_Images"
            aoi_fp_dir = aoi_pair_dir / "NITF_footprints"

            ensure_dir(aoi_nitf_dir)
            ensure_dir(aoi_fp_dir)
            by_img = aoi_nitf_dir
            # Tile cameras are intermediate — put in tmp_rpc for cleanup
            tile_cam_dir = paths.tmp_rpc_dir / f"tile_cams_{image_id}"
            ensure_dir(tile_cam_dir)

            # ── Build tile windows ────────────────────────────────────
            # Each entry: (xoff, yoff, width, height, scheme_poly_ll_or_None)
            windows_to_build: List[Tuple[int, int, int, int, Optional[ogr.Geometry]]] = []

            if ctx.args.nitf_tiling_scheme and not ctx.args.dry_run:
                # ── Scheme-based tiling ───────────────────────────────
                _step(f"Building tiles from tiling scheme for {image_id}")
                scheme_path = Path(ctx.args.nitf_tiling_scheme)
                scheme_polys, scheme_srs = _read_tiling_scheme(scheme_path)
                _ok(f"Tiling scheme: {scheme_path.name}, {len(scheme_polys)} polygons")

                # Reproject scheme polygons to WGS84 if needed
                scheme_polys_ll: List[ogr.Geometry] = []
                for sp in scheme_polys:
                    sp_ll = _transform_geometry(sp, scheme_srs, ll_srs)
                    scheme_polys_ll.append(sp_ll)

                # Load the image's initial footprint shapefile and select
                # only scheme tiles with sufficient containment (--min-scheme-containment).
                # The tiling scheme is hand-crafted from init footprints,
                # so each tile belongs to exactly one image.  This replaces
                # the unreliable forward-projected convex hull approach.
                _step(f"Loading init footprint for {image_id}")
                try:
                    init_fp = open_footprint_geom(ctx.mosaics_root, image_id)
                    init_fp_ll = _transform_geometry(
                        init_fp,
                        init_fp.GetSpatialReference() or ll_srs,
                        ll_srs,
                    )
                    if not init_fp_ll.IsValid():
                        init_fp_ll = init_fp_ll.Buffer(0)
                    env_fp = init_fp_ll.GetEnvelope()
                    _ok(
                        f"Init footprint for {image_id}: "
                        f"lon=[{env_fp[0]:.4f}, {env_fp[1]:.4f}], "
                        f"lat=[{env_fp[2]:.4f}, {env_fp[3]:.4f}]"
                    )
                except Exception as exc:
                    _warn(
                        f"Cannot load init footprint for {image_id}: {exc}. "
                        f"Falling back to RPC bounding box."
                    )
                    init_fp_ll = fp_poly

                skipped = 0
                for si, sp_ll in enumerate(scheme_polys_ll, start=1):
                    # Check if ≥95% of the scheme tile area falls within
                    # the image's init footprint.
                    if not sp_ll.Intersects(init_fp_ll):
                        skipped += 1
                        continue
                    isect = sp_ll.Intersection(init_fp_ll)
                    tile_area = sp_ll.GetArea()
                    containment = isect.GetArea() / tile_area if tile_area > 0 else 0.0
                    if containment < ctx.args.min_scheme_containment:
                        skipped += 1
                        continue
                    _ok(f"  scheme tile {si}: {containment*100:.0f}% inside {image_id} footprint")

                    win = _scheme_polygon_to_pixel_window(
                        sp_ll, fm_rpc_tif, gdaltransform_bin,
                        img_w=w, img_h=h, h_avg=h_avg,
                        fp_poly=init_fp_ll,
                        safety_margin_deg=0.0,
                    )
                    if win is None:
                        skipped += 1
                        continue
                    txoff, tyoff, tw, th = win
                    # RPC00B safety check
                    if not rpc00b_dims_supported(tw, th, RPC00B_MAX_OFF_DEFAULT):
                        _warn(
                            f"  scheme tile {si}: {tw}px wide exceeds RPC00B limit, skipping."
                        )
                        skipped += 1
                        continue
                    windows_to_build.append((txoff, tyoff, tw, th, sp_ll))
                    _ok(
                        f"  scheme tile {si}: px x={txoff}:{txoff+tw} "
                        f"({tw}px), full height={th}px"
                    )

                _ok(
                    f"Scheme tiling for {image_id}: "
                    f"{len(windows_to_build)} tiles from scheme, {skipped} skipped "
                    f"(no intersection or too wide)"
                )

            else:
                # ── Auto tiling ───────────────────────────────────────
                # Project AOI W/E bounding-box edges to pixel space via inverse RPC.
                # Project at multiple latitudes (min, center, max) to capture full
                # pixel X extent despite strip tilt (~6 km shift across image height).
                # Tiles are always full image height, so only X range matters.
                if not ctx.args.dry_run:
                    clipped_env = clipped_aoi.GetEnvelope()  # minX, maxX, minY, maxY
                    lat_min, lat_max = clipped_env[2], clipped_env[3]
                    lat_center = (lat_min + lat_max) / 2.0
                    # Build inverse-projection queries at 3 latitudes × 2 longitudes
                    lonlat_h_str = ""
                    for lat in (lat_min, lat_center, lat_max):
                        lonlat_h_str += f"{clipped_env[0]} {lat} {h_avg}\n"
                        lonlat_h_str += f"{clipped_env[1]} {lat} {h_avg}\n"
                    inv_result = subprocess.run(
                        [gdaltransform_bin, "-rpc", "-i", str(fm_rpc_tif)],
                        input=lonlat_h_str, capture_output=True, text=True, check=True,
                    )
                    pixels = []
                    for ln in inv_result.stdout.strip().split("\n"):
                        parts = ln.split()
                        if len(parts) >= 2:
                            pixels.append((float(parts[0]), float(parts[1])))
                    if len(pixels) < 6:
                        raise RuntimeError(
                            f"Inverse RPC returned {len(pixels)} points for {image_id}, expected 6."
                        )

                    # Take widest X range across all latitudes
                    all_px_x = [p[0] for p in pixels]
                    aoi_px_start = max(0, int(math.floor(min(all_px_x))))
                    aoi_px_end = min(w, int(math.ceil(max(all_px_x))))
                    aoi_py_start = 0
                    aoi_py_end = h
                else:
                    aoi_px_start, aoi_px_end = 0, w
                    aoi_py_start, aoi_py_end = 0, h

                total_px_w = max(1, aoi_px_end - aoi_px_start)
                _ok(
                    f"AOI pixel bounds for {image_id}: "
                    f"x={aoi_px_start}:{aoi_px_end} ({total_px_w}px), "
                    f"y={aoi_py_start}:{aoi_py_end} ({aoi_py_end - aoi_py_start}px)"
                )

                # ── GSD from RPC metadata (already loaded above) ─────────
                if not ctx.args.dry_run:
                    rpc_md, rpc_w, rpc_h = load_rpc_metadata(gdalinfo_bin, fm_rpc_tif, dry_run=False)
                    lon_off = float(rpc_md.get("LONG_OFF", 22.0))
                    lon_scale = float(rpc_md.get("LONG_SCALE", 2.0))
                    lat_off = float(rpc_md.get("LAT_OFF", 41.0))
                    samp_scale = float(rpc_md.get("SAMP_SCALE", w / 2))
                    deg_per_px = lon_scale / samp_scale
                    gsd_m = deg_per_px * 111_000 * math.cos(math.radians(lat_off))
                else:
                    gsd_m = 0.875  # fallback for dry-run display

                # Apply rpc_overextend_m to pixel range
                if ctx.args.rpc_overextend_m > 0 and not ctx.args.dry_run:
                    overextend_px = int(math.ceil(ctx.args.rpc_overextend_m / gsd_m))
                    aoi_px_start = max(0, aoi_px_start - overextend_px)
                    aoi_px_end = min(w, aoi_px_end + overextend_px)
                    total_px_w = max(1, aoi_px_end - aoi_px_start)
                    _ok(f"After rpc_overextend ({ctx.args.rpc_overextend_m:.0f} m = {overextend_px}px/side): "
                        f"x={aoi_px_start}:{aoi_px_end} ({total_px_w}px)")

                max_tile_px = int(math.floor(MAX_NITF_LENGTH_M / gsd_m))
                overlap_px = max(0, int(round(ctx.args.tile_overlap_m / gsd_m)))
                _ok(f"GSD={gsd_m:.3f} m/px, max_tile={max_tile_px}px ({MAX_NITF_LENGTH_M/1000:.0f} km), "
                    f"overlap={overlap_px}px ({ctx.args.tile_overlap_m:.0f} m)")

                # ── Tile computation with overlap + 10% tolerance ────────
                if total_px_w <= max_tile_px:
                    n_sub = 1
                else:
                    effective_step = max(1, max_tile_px - overlap_px)
                    n_sub = max(1, math.ceil((total_px_w - overlap_px) / effective_step))

                # Try N-1 tiles if each stays within 110% of max
                if n_sub > 1:
                    fewer = n_sub - 1
                    fewer_w = int(math.ceil((total_px_w + (fewer - 1) * overlap_px) / fewer))
                    if fewer_w <= max_tile_px * 1.10:
                        _ok(f"Tiling: {total_px_w}px fits in {fewer} tiles of {fewer_w}px "
                            f"({fewer_w / max_tile_px * 100:.0f}% of max) instead of {n_sub}")
                        n_sub = fewer

                if n_sub > ctx.args.aoi_max_tiles:
                    raise RuntimeError(
                        f"AOI tiling for {image_id} requires {n_sub} tiles, "
                        f"exceeding --aoi-max-tiles={ctx.args.aoi_max_tiles}. "
                        "Reduce --tile-overlap-m or increase --aoi-max-tiles."
                    )

                # Compute actual tile width and stride
                if n_sub == 1:
                    tile_px_w = total_px_w
                    stride_px = total_px_w
                else:
                    tile_px_w = int(math.ceil((total_px_w + (n_sub - 1) * overlap_px) / n_sub))
                    tile_px_w = min(tile_px_w, int(max_tile_px * 1.10))
                    stride_px = max(1, tile_px_w - overlap_px)

                _warn(
                    f"AOI tiling for {image_id}: {total_px_w}px AOI width, "
                    f"GSD={gsd_m:.3f} m/px, max_tile={max_tile_px}px "
                    f"({MAX_NITF_LENGTH_M/1000:.0f} km)"
                )
                _warn(
                    f"  tiles={n_sub}, tile_w={tile_px_w}px ~{tile_px_w * gsd_m / 1000:.1f} km, "
                    f"stride={stride_px}px, overlap={overlap_px}px ~{overlap_px * gsd_m / 1000:.1f} km"
                )

                for ti in range(n_sub):
                    txoff = aoi_px_start + ti * stride_px
                    tw = tile_px_w
                    # Last tile: extend to cover remaining
                    if ti == n_sub - 1:
                        tw = aoi_px_end - txoff
                    # Clamp to image bounds
                    txoff = max(0, min(w - 1, txoff))
                    tw = max(1, min(w - txoff, tw))
                    # Final RPC00B safety check
                    if not rpc00b_dims_supported(tw, h, RPC00B_MAX_OFF_DEFAULT):
                        raise RuntimeError(
                            f"AOI tile {ti+1} for {image_id} is {tw}px wide, "
                            f"exceeding RPC00B limit."
                        )
                    windows_to_build.append((txoff, 0, tw, h, None))
                    _warn(
                        f"  tile {ti+1}/{n_sub}: px x={txoff}:{txoff+tw} "
                        f"({tw}px ~{tw * gsd_m / 1000:.1f} km)"
                    )

            if not windows_to_build:
                _warn(f"No tiles to build for {image_id}. Skipping.")
                continue

            iterable_windows = (
                tqdm(list(enumerate(windows_to_build, start=1)), desc=f"AOI RPC {image_id}", unit="tile")
                if tqdm
                else list(enumerate(windows_to_build, start=1))
            )
            for idx, (gxoff, gyoff, gxsize, gysize, scheme_poly_ll) in iterable_windows:
                if len(windows_to_build) == 1:
                    tile_base = f"{image_id}__{aoi_name}"
                else:
                    tile_base = f"{image_id}__{aoi_name}_tile{idx}"
                tile_tif = by_img / f"{tile_base}.tif"
                tile_cam = tile_cam_dir / f"{tile_base}.tsai"
                tile_ntf = by_img / f"{tile_base}_rpc00b.ntf"
                shp = aoi_fp_dir / f"{tile_ntf.stem}.shp"

                if ctx.args.resume and is_nonempty_file(tile_ntf) and is_nonempty_file(shp):
                    if not ctx.args.dry_run and tile_tif.exists():
                        try:
                            tile_tif.unlink()
                        except OSError as e:
                            _warn(f"Could not remove intermediate tile TIFF {tile_tif}: {e}")
                    continue

                if not (ctx.args.resume and is_valid_raster(tile_tif)):
                    gdal_translate_crop(full_img, tile_tif, gxoff, gyoff, gxsize, gysize, ctx.args.dry_run)
                if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(tile_cam)):
                    infer_tile_camera_from_mosaic_camera(
                        full_cam,
                        full_width=w,
                        full_height=h,
                        xoff=gxoff,
                        yoff=gyoff,
                        tile_w=gxsize,
                        tile_h=gysize,
                        out_cam=tile_cam,
                    )
                # Crop DEM to tile extent so cam2rpc fits the RPC over
                # only this tile's geographic area (not the full-strip DEM).
                tile_dem = paths.tmp_rpc_dir / f"tile_dem_{tile_base}.tif"
                if not ctx.args.dry_run and not (ctx.args.resume and is_valid_raster(tile_dem)):
                    if scheme_poly_ll is not None:
                        # Use scheme polygon envelope directly — more reliable
                        # than forward-projecting pixel corners which can fail
                        # for tiles near the edge of the RPC's valid domain.
                        sp_env = scheme_poly_ll.GetEnvelope()  # minX, maxX, minY, maxY
                        buf = 0.15
                        te = [sp_env[0] - buf, sp_env[2] - buf,
                              sp_env[1] + buf, sp_env[3] + buf]
                        ensure_dir(tile_dem.parent)
                        run_cmd(
                            [
                                "gdalwarp", "-overwrite",
                                "-te", str(te[0]), str(te[1]), str(te[2]), str(te[3]),
                                "-te_srs", "EPSG:4326",
                                str(ref_utm), str(tile_dem),
                            ],
                            dry_run=False,
                        )
                        if not tile_dem.is_file():
                            _warn("Scheme-based DEM crop failed — using full DEM.")
                            tile_dem = ref_utm
                    else:
                        tile_dem = crop_dem_to_tile_extent(
                            ref_utm, fm_rpc_tif, gdaltransform_bin,
                            gxoff, gyoff, gxsize, gysize,
                            h_avg, tile_dem, buffer_deg=0.15,
                            dry_run=ctx.args.dry_run,
                        )
                tile_dem_for_rpc = tile_dem if (not ctx.args.dry_run and tile_dem.is_file()) else ref_utm

                # Compute lon-lat-range from scheme polygon for cam2rpc.
                # This restricts the RPC fitting domain to the tile's
                # geographic area, which is critical for edge tiles where
                # the OpticalBar camera projects far beyond the tile content.
                tile_lonlat_range = None
                tile_height_range = None
                if scheme_poly_ll is not None:
                    sp_env = scheme_poly_ll.GetEnvelope()  # minX, maxX, minY, maxY
                    buf_llr = 0.15
                    tile_lonlat_range = (
                        sp_env[0] - buf_llr, sp_env[2] - buf_llr,
                        sp_env[1] + buf_llr, sp_env[3] + buf_llr,
                    )
                    if not ctx.args.dry_run and tile_dem_for_rpc.is_file():
                        tile_height_range = _dem_height_range(tile_dem_for_rpc)
                    if tile_height_range is None:
                        tile_height_range = (0.0, 3000.0)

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
                        dem_path=tile_dem_for_rpc,
                        out_ntf=tile_ntf,
                        tmp_dir=paths.tmp_rpc_dir,
                        dry_run=ctx.args.dry_run,
                        lon_lat_range=tile_lonlat_range,
                        height_range=tile_height_range,
                        num_samples=100,
                    )
                if not ctx.args.dry_run and not (ctx.args.resume and is_nonempty_file(shp)):
                    write_single_footprint_shp(shp, tile_ntf.stem, corners_tile)
                # Cleanup per-tile intermediates
                if not ctx.args.dry_run:
                    for _tmp_f in (tile_tif, tile_dem):
                        if _tmp_f.is_file():
                            try:
                                _tmp_f.unlink()
                            except OSError:
                                pass

            # Cleanup intermediates: full-mosaic RPC + tile cameras
            if not ctx.args.dry_run:
                for _tmp in [fm_rpc_tif, fm_rpc_xml]:
                    if _tmp.exists():
                        try:
                            _tmp.unlink()
                        except OSError:
                            pass
                try:
                    rpc_tmp_dir.rmdir()
                except OSError:
                    pass
                if tile_cam_dir.is_dir():
                    shutil.rmtree(tile_cam_dir, ignore_errors=True)

            _ok(f"AOI RPC complete for {image_id}: {len(windows_to_build)} output image(s).")
            continue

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

        if length_m is not None and length_m > MAX_NITF_LENGTH_M:
            if tile_count_satisfies_rpc00b(w, h, 2, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT):
                _warn(
                    f"Estimated NITF length for {image_id} is {length_m/1000.0:.1f} km (> 55.0 km). "
                    "Tiling mosaic in 2 tiles and generating NITF RPC for each tile."
                )
                _build_tile_rpc(image_id, full_img, full_cam, 2)
            else:
                min_tiles = min_tiles_for_rpc00b(w, h, FORCED_TILE_OVERLAP, RPC00B_MAX_OFF_DEFAULT)
                _warn(
                    f"Estimated NITF length for {image_id} is {length_m/1000.0:.1f} km (> 55.0 km), "
                    f"but 2 tiles are not RPC00B-safe. Using {min_tiles} tiles instead."
                )
                _build_tile_rpc(image_id, full_img, full_cam, min_tiles)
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

    if not ctx.args.dry_run:
        post_done = paths.report_dir / "PAIR_POSTPROCESSING_DONE.txt"
        post_done.write_text(
            f"pair={pair_name}\ncompleted_at={datetime.now().isoformat()}\n",
            encoding="utf-8",
        )
        remove_dir_if_empty(paths.rpc_mosaic_dir)
        # Final cleanup of tmp_rpc
        if paths.tmp_rpc_dir.is_dir():
            shutil.rmtree(paths.tmp_rpc_dir, ignore_errors=True)

    # ── Copy NITF outputs to final destination (e.g. Windows path) ────
    if not ctx.args.dry_run and ctx.args.final_nitf_root:
        final_root = Path(ctx.args.final_nitf_root)
        sentinel_path = paths.rpc_dir / "COPIED_TO_WINDOWS.txt"

        if ctx.args.aoi_path:
            # AOI mode: copy from <rpc_root>/<aoi>/<pair>/ to Windows <final_root>/<aoi>/
            _aoi_p = Path(ctx.args.aoi_path)
            aoi_name_copy = _aoi_p.parent.name if _aoi_p.stem.lower() == "boundary" else _aoi_p.stem
            aoi_src_dir = ctx.results_rpc_root / aoi_name_copy / pair_name
            final_dst = final_root / aoi_name_copy
            sentinel_path = aoi_src_dir / "COPIED_TO_WINDOWS.txt"
            _section(f"Copying NITFs to {final_dst}")

            copied_count = 0
            for subdir_name in ("NITF_Images", "NITF_footprints"):
                src_sub = aoi_src_dir / subdir_name
                if not src_sub.is_dir():
                    continue
                dst_sub = final_dst / subdir_name
                dst_sub.mkdir(parents=True, exist_ok=True)
                for src_file in sorted(src_sub.iterdir()):
                    if src_file.is_file():
                        shutil.copy2(src_file, dst_sub / src_file.name)
                        copied_count += 1
            _ok(f"Copied {copied_count} file(s) to {final_dst}")

            if copied_count > 0:
                # Delete NITF dirs from WSL, leave sentinel
                for subdir_name in ("NITF_Images", "NITF_footprints"):
                    d = aoi_src_dir / subdir_name
                    if d.is_dir():
                        shutil.rmtree(d, ignore_errors=True)
                _ok(f"Removed NITF dirs from WSL: {aoi_src_dir}")

                # Append to sentinel
                entry = (
                    f"pair={pair_name}\n"
                    f"aoi={aoi_name_copy}\n"
                    f"copied_to={final_dst}\n"
                    f"copied_at={datetime.now().isoformat()}\n"
                    f"files_copied={copied_count}\n\n"
                )
                with open(sentinel_path, "a", encoding="utf-8") as f:
                    f.write(entry)
                _ok(f"Sentinel updated: {sentinel_path.name}")
            else:
                # Check: NITFs may already exist at destination from a prior copy
                _final_nitf_imgs = final_dst / "NITF_Images"
                _already_at_dest = (
                    sorted(_final_nitf_imgs.glob(f"*_rpc00b.ntf"))
                    if _final_nitf_imgs.is_dir()
                    else []
                )
                if _already_at_dest:
                    _ok(
                        f"NITFs for {pair_name} already at destination "
                        f"({len(_already_at_dest)} file(s) in {final_dst.name}/). "
                        f"Nothing to copy."
                    )
                else:
                    _warn(
                        f"No NITF files produced for {pair_name} — "
                        f"sentinel NOT written, pair will be retried on next run."
                    )
        else:
            # Non-AOI mode: copy flat NITF_Images/ + NITF_footprints/
            final_pair_dir = final_root / pair_name
            _section(f"Copying NITFs to {final_pair_dir}")

            copied_count = 0
            for subdir_name, src_dir in [
                ("NITF_Images", paths.rpc_tiles_byimage_dir),
                ("NITF_footprints", paths.rpc_footprints_dir),
            ]:
                if not src_dir.is_dir():
                    continue
                dst_dir = final_pair_dir / subdir_name
                dst_dir.mkdir(parents=True, exist_ok=True)
                for src_file in sorted(src_dir.iterdir()):
                    if src_file.is_file():
                        shutil.copy2(src_file, dst_dir / src_file.name)
                        copied_count += 1
            _ok(f"Copied {copied_count} file(s) to {final_pair_dir}")

            if copied_count > 0:
                # Delete NITF dirs from WSL
                for d in (paths.rpc_tiles_byimage_dir, paths.rpc_footprints_dir):
                    if d.is_dir():
                        shutil.rmtree(d, ignore_errors=True)

                entry = (
                    f"pair={pair_name}\n"
                    f"copied_to={final_pair_dir}\n"
                    f"copied_at={datetime.now().isoformat()}\n"
                    f"files_copied={copied_count}\n\n"
                )
                with open(sentinel_path, "a", encoding="utf-8") as f:
                    f.write(entry)
                _ok(f"Sentinel updated: {sentinel_path.name}")
            else:
                # Check: NITFs may already exist at destination from a prior copy
                _final_nitf_imgs = final_pair_dir / "NITF_Images"
                _already_at_dest = (
                    sorted(_final_nitf_imgs.glob(f"*_rpc00b.ntf"))
                    if _final_nitf_imgs.is_dir()
                    else []
                )
                if _already_at_dest:
                    _ok(
                        f"NITFs for {pair_name} already at destination "
                        f"({len(_already_at_dest)} file(s)). Nothing to copy."
                    )
                else:
                    _warn(
                        f"No NITF files produced for {pair_name} — "
                        f"sentinel NOT written, pair will be retried on next run."
                    )

    _ok(f"Pair RPC completed: {pair_name}")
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
    ap.add_argument("--pairs-dem-root", default=str(DEFAULT_PAIRS_DEM_ROOT), help="Per-pair DEM output root")
    ap.add_argument("--results-asp-root", default=str(DEFAULT_RESULTS_ASP_ROOT), help="ASP results root")
    ap.add_argument("--results-rpc-root", default=str(DEFAULT_RESULTS_RPC_ROOT), help="NITF RPC results root")
    ap.add_argument("--sample-tsai", default=str(DEFAULT_TEMPLATE_SUB16), help="Sub16 sample TSAI template")

    ap.add_argument("--use-gcp", action="store_true", help="Use GCPs if available in aux GCP dir")
    ap.add_argument("--gcp-dir", default=None, help="GCP root (default: <aux-root>/GCPs)")

    ap.add_argument("--map-tr", type=float, default=12.0, help="Mapproject resolution for sub16 validation maps")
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
        "--aoi-path",
        default=None,
        help=(
            "Optional AOI vector (shp/geojson/gpkg). If set, run AOI-driven minimum-tile "
            "RPC generation with buffered AOI coverage checks."
        ),
    )
    ap.add_argument(
        "--aoi-layer",
        default=None,
        help="Optional AOI layer name (for multi-layer vector datasets).",
    )
    ap.add_argument(
        "--aoi-buffer-m",
        type=float,
        default=5000.0,
        help="AOI buffer distance in meters applied to AOI geometry before intersection (default: 5000).",
    )
    ap.add_argument(
        "--rpc-overextend-m",
        type=float,
        default=DEFAULT_RPC_OVEREXTEND_M,
        help=(
            "Extra meters to add on each side of each AOI tile to compensate for cam2rpc "
            "edge loss (default: 7000). Tiles are sized so AOI coverage + 2*overextend <= MAX_NITF_LENGTH."
        ),
    )
    ap.add_argument(
        "--aoi-max-tiles",
        type=int,
        default=32,
        help="Maximum X-tiles to try in AOI optimization (default: 32).",
    )
    ap.add_argument(
        "--aoi-coverage-threshold",
        type=float,
        default=0.995,
        help="Minimum AOI coverage ratio required by selected tiles (default: 0.995).",
    )
    ap.add_argument(
        "--tile-overlap-m",
        type=float,
        default=3000.0,
        help="Tile overlap in meters for AOI-driven tiling (default: 3000).",
    )
    ap.add_argument(
        "--nitf-tiling-scheme",
        default=None,
        help=(
            "Optional path to a shapefile (.shp) defining the NITF tiling layout. "
            "Each polygon becomes one NITF tile per intersecting image. "
            "When provided, auto-tiling options (--tile-overlap-m, --rpc-overextend-m) are ignored."
        ),
    )
    ap.add_argument(
        "--min-scheme-containment",
        type=float,
        default=0.85,
        help=(
            "Minimum fraction of a scheme tile that must fall inside the image "
            "footprint for the tile to be assigned to that image (default: 0.85)."
        ),
    )

    ap.add_argument("--tile-F-cam", action="store_true", default=True,
                    help="Generate NITF tiles for F-camera images (default: yes).")
    ap.add_argument("--no-tile-F-cam", action="store_false", dest="tile_F_cam",
                    help="Skip NITF generation for F-camera images.")
    ap.add_argument("--tile-A-cam", action="store_true", default=False,
                    help="Generate NITF tiles for A-camera images (default: no).")
    ap.add_argument("--no-tile-A-cam", action="store_false", dest="tile_A_cam",
                    help="Skip NITF generation for A-camera images.")
    ap.add_argument(
        "--no-rpc-west-shift", action="store_true", default=False,
        help=(
            "Disable the 0.07° westward safety margin applied during inverse RPC "
            "projection of scheme tile bounds. Use this for AOIs near the western "
            "edge of the image strip where the shift causes tile windows to extend "
            "beyond the image boundary, resulting in truncated NITFs."
        ),
    )

    ap.add_argument(
        "--final-nitf-root",
        default=None,
        help=(
            "Optional final destination for NITF outputs (e.g. a Windows path). "
            "After processing, NITF_Images/ and NITF_footprints/ are copied there "
            "under <pair_name>/, and a sentinel .txt is left in the WSL source dir."
        ),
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

    if args.aoi_path is not None:
        args.aoi_path = str(Path(args.aoi_path).resolve())
    if args.aoi_buffer_m < 0:
        ap.error("--aoi-buffer-m must be >= 0.")
    if args.aoi_max_tiles < 1:
        ap.error("--aoi-max-tiles must be >= 1.")
    if not (0.0 < args.aoi_coverage_threshold <= 1.0):
        ap.error("--aoi-coverage-threshold must be in (0, 1].")
    if not (0.0 < args.min_scheme_containment <= 1.0):
        ap.error("--min-scheme-containment must be in (0, 1].")
    if args.tile_overlap_m < 0:
        ap.error("--tile-overlap-m must be >= 0.")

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
        if args.mode not in {"mosaic", "both"}:
            _warn("Stage C1 supports only mosaic mode.")
            return 0

        args.stage_scope = "postprocessing_only"
        pairs = resolve_pairs(ctx)
        if not pairs:
            raise RuntimeError("No valid pairs to process.")

        _section(f"Stage C1 - Process Pairs ({len(pairs)})")
        processed_pairs = 0
        skipped_pairs = 0
        iterable = tqdm(pairs, desc="Pairs", unit="pair") if tqdm else pairs
        for pair in iterable:
            ok = process_pair_rpc_only(ctx, pair)
            if ok:
                processed_pairs += 1
            else:
                skipped_pairs += 1

        if processed_pairs == 0:
            raise RuntimeError("No pairs could be postprocessed for RPC/NITF generation.")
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
