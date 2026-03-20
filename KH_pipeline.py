#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# Author Signature
# -----------------------------------------------------------------------------
# Panagiotis Fragkos, PhDc
# NTUA/SRSE-GE/Photogrammetry Lab,  2026

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "data"

DEFAULT_TGZ_DIR = DATA_ROOT / "images" / "tgz"
DEFAULT_MOSAIC_TILES_DIR = DATA_ROOT / "images" / "mosaic_tiles"
LEGACY_TGZ_DIR = DATA_ROOT / "images" / "raw_images" / "tgz"
DEFAULT_INPUT_DIR = DATA_ROOT / "images" / "extracted"
DEFAULT_CROPPED_DIR = DATA_ROOT / "images" / "cropped_rotated_subsets"
DEFAULT_MOSAIC_DIR = DATA_ROOT / "images" / "mosaics"
DEFAULT_AUX_ROOT = DATA_ROOT / "aux_files"
DEFAULT_SUBSET_CORNER_COORDS_DIR = DEFAULT_AUX_ROOT / "subset_corner_coords_measurements"
DEFAULT_PAIRS_DEM_ROOT = DATA_ROOT / "dem" / "pairs_dem"
DEFAULT_RESULTS_ASP_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_ASP"
DEFAULT_RESULTS_RPC_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_NITF-RPC"
DEFAULT_TEMPLATE_SUB16 = REPO_ROOT / "kh_modules" / "kh_processing_module" / "files" / "KH9_cam_template_sub16.tsai"
DEFAULT_DEM_ROOT = DATA_ROOT / "dem"
DEFAULT_GCP_DIR = DATA_ROOT / "aux_files" / "GCPs"
DEFAULT_MAGICK_TMP = REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "tmp_magick"
DEFAULT_IM_FP_FROM_METADATA = "im_footprints_from_metadata"


# ----------------------------------------------------------------------------
# Logging helpers
# ----------------------------------------------------------------------------

CLR_RESET = "\033[0m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"
CLR_MAGENTA = "\033[1;35m"


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def section(title: str) -> None:
    bar = "=" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}{title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")


def ok(msg: str) -> None:
    print(f"{CLR_GREEN}[{ts()}] OK  {msg}{CLR_RESET}")


def warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{ts()}] WARN {msg}{CLR_RESET}")


def err(msg: str) -> None:
    print(f"{CLR_RED}[{ts()}] ERROR {msg}{CLR_RESET}", file=sys.stderr)


def fmt_duration(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{seconds:.1f}s"


def run_cmd(cmd: List[str]) -> None:
    print(f"[{ts()}] CMD {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


# ----------------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------------


def first_dem_in_dir(dem_root: Path) -> Path:
    if not dem_root.is_dir():
        raise RuntimeError(f"DEM directory does not exist: {dem_root}")
    cands = sorted([p for p in dem_root.iterdir() if p.is_file() and p.suffix.lower() == ".tif"], key=lambda p: p.name)
    if not cands:
        raise RuntimeError(f"No DEM .tif found in {dem_root}")
    return cands[0].resolve()


def has_tgz_archives(tgz_dir: Path) -> bool:
    if not tgz_dir.is_dir():
        return False
    return any(tgz_dir.glob("*.tgz")) or any(tgz_dir.glob("*.tar.gz"))


def has_extracted_images(input_dir: Path) -> bool:
    if not input_dir.is_dir():
        return False
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}:
            return True
    return False


def has_extracted_images_for_image(input_dir: Path, image_id: str) -> bool:
    img_dir = input_dir / image_id
    if not img_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        for p in img_dir.rglob("*")
    )


def _has_tif_any(root_dir: Path) -> bool:
    if not root_dir.is_dir():
        return False
    for p in root_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}:
            return True
    return False


def _has_tif_for_image(root_dir: Path, image_id: str) -> bool:
    d = root_dir / image_id
    if not d.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        for p in d.rglob("*")
    )


def _has_mosaic_for_image(mosaics_dir: Path, image_id: str) -> bool:
    d = mosaics_dir / image_id
    if not d.is_dir():
        return False
    preferred = [
        d / f"{image_id}_mosaic_sub16.tif",
        d / f"{image_id}_mosaic.tif",
    ]
    if any(p.is_file() for p in preferred):
        return True
    return any(
        p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        for p in d.rglob("*")
    )


def has_existing_preprocess_outputs(
    input_dir: Path,
    cropped_dir: Path,
    mosaics_dir: Path,
    image_ids: List[str],
) -> bool:
    if image_ids:
        for iid in image_ids:
            if (
                has_extracted_images_for_image(input_dir, iid)
                or _has_tif_for_image(cropped_dir, iid)
                or _has_mosaic_for_image(mosaics_dir, iid)
            ):
                return True
        return False
    return (
        has_extracted_images(input_dir)
        or _has_tif_any(cropped_dir)
        or _has_tif_any(mosaics_dir)
    )


def ask_yes_no(prompt: str) -> bool:
    while True:
        ans = input(prompt).strip().lower()
        if ans in {"y", "yes"}:
            return True
        if ans in {"n", "no"}:
            return False
        print(f"{CLR_YELLOW}Please answer with 'y' or 'n'.{CLR_RESET}")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                continue
    return total


def _format_gb(num_bytes: int) -> str:
    return f"{(float(num_bytes) / (1024.0 ** 3)):.2f} GB"


def _path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    if path.is_dir():
        return _dir_size_bytes(path)
    return 0


def _delete_path(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return True
    except OSError as e:
        warn(f"Could not remove {path}: {e}")
        return False


def _image_id_from_archive(path: Path) -> str:
    name = path.name
    if name.endswith(".tar.gz"):
        return name[: -len(".tar.gz")]
    if name.endswith(".tgz"):
        return name[: -len(".tgz")]
    return path.stem


def _has_archive_for_image(tgz_dir: Path, image_id: str) -> bool:
    return (tgz_dir / f"{image_id}.tgz").is_file() or (tgz_dir / f"{image_id}.tar.gz").is_file()


def discover_preprocess_image_ids(
    tgz_dir: Path,
    input_dir: Path,
    requested_image_ids: List[str],
) -> List[str]:
    if requested_image_ids:
        return [iid for iid in requested_image_ids if iid and iid.strip()]

    ids: set[str] = set()

    if tgz_dir.is_dir():
        for arc in sorted(list(tgz_dir.glob("*.tgz")) + list(tgz_dir.glob("*.tar.gz"))):
            ids.add(_image_id_from_archive(arc))

    if input_dir.is_dir():
        for child in sorted(input_dir.iterdir()):
            if not child.is_dir():
                continue
            iid = child.name
            if has_extracted_images_for_image(input_dir, iid):
                ids.add(iid)

    return sorted(ids)


def _cleanup_preprocess_safe(
    input_dir: Path,
    cropped_dir: Path,
    image_ids: List[str],
) -> tuple[int, int]:
    removed_bytes = 0
    removed_items = 0
    targets: List[Path] = []

    if image_ids:
        targets.extend([input_dir / iid for iid in image_ids])
        targets.extend([cropped_dir / iid for iid in image_ids])
    else:
        if input_dir.exists():
            targets.extend(list(input_dir.iterdir()))
        if cropped_dir.exists():
            targets.extend(list(cropped_dir.iterdir()))

    # Deduplicate while preserving order
    uniq: List[Path] = []
    seen: set[str] = set()
    for t in targets:
        key = str(t.resolve()) if t.exists() else str(t)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(t)

    for t in uniq:
        if not t.exists():
            continue
        removed_bytes += _path_size_bytes(t)
        if _delete_path(t):
            removed_items += 1

    return removed_bytes, removed_items


def _cleanup_tgz_archives(tgz_dir: Path, image_ids: List[str]) -> tuple[int, int]:
    removed_bytes = 0
    removed_items = 0
    wanted = {iid.strip() for iid in image_ids if iid and iid.strip()}
    archives = sorted(list(tgz_dir.glob("*.tgz")) + list(tgz_dir.glob("*.tar.gz")))
    for arc in archives:
        if wanted and _image_id_from_archive(arc) not in wanted:
            continue
        removed_bytes += _path_size_bytes(arc)
        if _delete_path(arc):
            removed_items += 1
    return removed_bytes, removed_items


def _quick_validate_raster(path: Path, gdalinfo_bin: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing file"
    try:
        if path.stat().st_size <= 0:
            return False, "empty file"
    except OSError as e:
        return False, f"stat error: {e}"

    try:
        cp = subprocess.run(
            [gdalinfo_bin, str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        # gdalinfo unavailable; fallback to existence/size-only validation.
        return True, "ok (size-only check; gdalinfo not found)"

    if cp.returncode != 0:
        msg = (cp.stderr or "").strip().splitlines()
        short = msg[-1] if msg else f"gdalinfo exit code {cp.returncode}"
        return False, short
    return True, "ok"


def _auto_validate_mosaic_outputs(
    image_id: str,
    mosaics_dir: Path,
    gdalinfo_bin: str,
) -> tuple[bool, List[str], List[str]]:
    issues: List[str] = []
    notes: List[str] = []
    image_dir = mosaics_dir / image_id
    mosaic = image_dir / f"{image_id}_mosaic.tif"
    sub16 = image_dir / f"{image_id}_mosaic_sub16.tif"

    for p in [mosaic, sub16]:
        ok_r, msg = _quick_validate_raster(p, gdalinfo_bin)
        if ok_r:
            if msg != "ok":
                notes.append(f"{p.name}: {msg}")
        else:
            issues.append(f"{p.name}: {msg}")

    if mosaic.is_file() and sub16.is_file():
        try:
            if sub16.stat().st_size >= mosaic.stat().st_size:
                notes.append(
                    f"{sub16.name} size >= {mosaic.name}; verify expected sub16 downsample."
                )
        except OSError:
            pass

    return len(issues) == 0, issues, notes


def _cleanup_pair_safe(pair_asp_dir: Path, pair_rpc_dir: Path) -> tuple[int, int]:
    removed_bytes = 0
    removed_items = 0
    targets: List[Path] = []

    # Keep final/refined products (cameras, BA reports, val2/val3, final RPC/NITF).
    # Remove heavy intermediates that can be regenerated.
    targets.extend([
        pair_asp_dir / "val0",
        pair_asp_dir / "val1",
        pair_asp_dir / "stereo_pass1",
        pair_asp_dir / "stereo_pass2",
        pair_rpc_dir / "tmp_rpc",
    ])

    dem_dir = pair_asp_dir / "dem"
    targets.extend([
        dem_dir / "ref_blur.tif",
        dem_dir / "ref_ellipsoid.tif-adj.tif",
    ])
    if dem_dir.is_dir():
        targets.extend(sorted(dem_dir.glob("ref_ellipsoid.tif-log-dem_geoid-*.txt")))

    for t in targets:
        if not t.exists():
            continue
        removed_bytes += _path_size_bytes(t)
        if _delete_path(t):
            removed_items += 1

    # Remove empty non-essential directories under RPC pair outputs.
    for d in [
        pair_rpc_dir / "mosaic",
        pair_rpc_dir / "tmp_rpc",
        pair_rpc_dir / "tiles",
        pair_rpc_dir / "tile_footprints",
        pair_rpc_dir / "NITF_Images",
        pair_rpc_dir / "NITF_footprints",
    ]:
        if d.is_dir():
            try:
                next(d.iterdir())
            except StopIteration:
                if _delete_path(d):
                    removed_items += 1

    return removed_bytes, removed_items


def discover_aoi_vectors(aoi_dir: Path) -> List[Path]:
    if not aoi_dir.is_dir():
        return []
    exts = {".shp", ".geojson", ".gpkg", ".json"}
    out: List[Path] = []
    for p in sorted(aoi_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        out.append(p.resolve())
    return out


def choose_aoi_interactive(aoi_candidates: List[Path], aoi_dir: Path) -> Path:
    section("Available AOIs")
    print(f"{CLR_CYAN}[INFO] Detected {len(aoi_candidates)} AOI candidate(s) in {aoi_dir}{CLR_RESET}")
    for i, p in enumerate(aoi_candidates, start=1):
        rel = p
        try:
            rel = p.relative_to(aoi_dir)
        except Exception:
            pass
        print(f"  {CLR_MAGENTA}{i}.{CLR_RESET} {rel}")

    while True:
        raw = input(f"{CLR_CYAN}\nSelect AOI number: {CLR_RESET}").strip()
        try:
            idx = int(raw)
        except Exception:
            warn("Invalid input. Enter a number.")
            continue
        if idx < 1 or idx > len(aoi_candidates):
            warn(f"Out of range. Choose 1..{len(aoi_candidates)}")
            continue
        picked = aoi_candidates[idx - 1]
        ok(f"Selected AOI: {picked.name}")
        return picked


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KH-9 pipeline orchestrator (stage-script based).")
    ap.add_argument("--mode", choices=["mosaic", "tile", "both"], default="mosaic")

    ap.add_argument("--img1", default=None)
    ap.add_argument("--img2", default=None)

    ap.add_argument("--tgz-dir", default=str(DEFAULT_TGZ_DIR))
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    ap.add_argument("--cropped-dir", default=str(DEFAULT_CROPPED_DIR))
    ap.add_argument("--mosaics-dir", default=str(DEFAULT_MOSAIC_DIR))
    ap.add_argument("--aux-root", default=str(DEFAULT_AUX_ROOT))
    ap.add_argument("--pair-config", default=None)
    ap.add_argument("--source-dem", default=None)
    ap.add_argument(
        "--processing-srs",
        default=None,
        help="Override processing projected CRS for B2 (e.g. 2100 or EPSG:2100).",
    )
    ap.add_argument("--pairs-dem-root", default=str(DEFAULT_PAIRS_DEM_ROOT))
    ap.add_argument("--results-asp-root", default=str(DEFAULT_RESULTS_ASP_ROOT))
    ap.add_argument("--results-rpc-root", default=str(DEFAULT_RESULTS_RPC_ROOT))
    ap.add_argument(
        "--final-nitf-root",
        default=None,
        help=(
            "Optional final destination for NITF outputs (e.g. a Windows path). "
            "After C1 completes, NITF files are copied there and a sentinel is left in WSL."
        ),
    )
    ap.add_argument("--sample-tsai", default=str(DEFAULT_TEMPLATE_SUB16))

    ap.add_argument("--gcp-dir", default=None)
    ap.add_argument("--use-dem2gcp", action="store_true",
                    help="Run stereo + dem2gcp between BA pass1 and pass2 for dense GCPs.")
    ap.add_argument("--dem2gcp-max-gcp", type=int, default=20000)
    ap.add_argument("--dem2gcp-gcp-sigma", type=float, default=1.0)
    ap.add_argument("--dem2gcp-max-disp", type=float, default=-1.0)
    ap.add_argument("--dem2gcp-dem-tr", type=float, default=None)
    ap.add_argument("--dem2gcp-num-matches", type=int, default=100000)
    ap.add_argument("--map-tr", type=float, default=12.0)
    ap.add_argument(
        "--strong-pass2-intrinsics",
        action="store_true",
        default=True,
        help="BA pass2: float focal_length + optical_center + other_intrinsics (default: on).",
    )

    ap.add_argument(
        "--camera-weight",
        type=float,
        default=1.0,
        help="BA camera weight (penalises large camera moves). Default: 1.0.",
    )
    ap.add_argument(
        "--pass2-intrinsics-to-float",
        default=None,
        help=(
            "Override which intrinsics to float in BA pass2. "
            "E.g. 'focal_length optical_center' or 'other_intrinsics'."
        ),
    )
    ap.add_argument("--skip-pass2", action="store_true", default=False,
                    help="Skip BA pass2 (positioning anchor). Pass1 cameras go directly to dem2gcp/pass3.")
    ap.add_argument("--post-translate", action="store_true", default=False,
                    help="After BA, shift camera centers using measured GCPs to fix absolute position.")
    ap.add_argument("--tile", nargs="?", const="auto", default=None, metavar="N")
    ap.add_argument("--tiles", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--aoi-path", default=None, help="Optional AOI vector for AOI-driven RPC tiling.")
    ap.add_argument(
        "--aoi-dir",
        default=str(DATA_ROOT / "aoi"),
        help="Directory to scan for interactive AOI selection when --aoi-path is not given.",
    )
    ap.add_argument("--aoi-layer", default=None, help="Optional AOI layer name.")
    ap.add_argument("--aoi-buffer-m", type=float, default=5000.0, help="AOI buffer in meters (default: 5000).")
    ap.add_argument("--aoi-max-tiles", type=int, default=32, help="Max tiles to try in AOI mode (default: 32).")
    ap.add_argument(
        "--aoi-coverage-threshold",
        type=float,
        default=0.995,
        help="Minimum AOI coverage ratio [0,1] for selected tiles (default: 0.995).",
    )
    ap.add_argument(
        "--aoi-overlap-m",
        type=float,
        default=3000.0,
        help="Tile overlap in meters for AOI-driven tiling (default: 3000).",
    )

    ap.add_argument("--tile-F-cam", action="store_true", default=True,
                    help="Generate NITF tiles for F-camera images (default: yes).")
    ap.add_argument("--no-tile-F-cam", action="store_false", dest="tile_F_cam",
                    help="Skip NITF generation for F-camera images.")
    ap.add_argument("--tile-A-cam", action="store_true", default=False,
                    help="Generate NITF tiles for A-camera images (default: no).")
    ap.add_argument("--no-tile-A-cam", action="store_false", dest="tile_A_cam",
                    help="Skip NITF generation for A-camera images.")

    # Tile-mode args (--mode tile)
    ap.add_argument(
        "--mosaic-tiles-dir",
        default=str(DEFAULT_MOSAIC_TILES_DIR),
        help="Root for tile sub16/fullres/corners (default: data/images/mosaic_tiles)",
    )
    ap.add_argument("--tile-width", type=int, default=4300, help="Target sub16 tile width in columns (default: 4300)")
    ap.add_argument("--tile-overlap-pct", type=float, default=5.0, help="Tile overlap percentage (default: 5.0)")

    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")

    ap.add_argument("--magick-tmp-dir", default=str(DEFAULT_MAGICK_TMP))
    ap.add_argument("--magick-memory-limit", default="8GiB")
    ap.add_argument("--magick-map-limit", default="16GiB")
    ap.add_argument("--magick-area-limit", default="48GiB")
    ap.add_argument("--magick-disk-limit", default="120GiB")
    ap.add_argument("--magick-thread-limit", type=int, default=1)
    ap.add_argument("--cleanup-magick-tmp", action="store_true", default=True)
    ap.add_argument("--no-cleanup-magick-tmp", action="store_false", dest="cleanup_magick_tmp")
    ap.add_argument(
        "--measure-border",
        "--measure_border",
        action="store_true",
        dest="measure_border",
        help="Stage A3 only: interactive border measurement with stereo_gui + historical_helper rotate-crop.",
    )
    ap.add_argument("--stereo-gui-bin", default="stereo_gui")
    ap.add_argument("--historical-helper-bin", default="historical_helper.py")
    ap.add_argument("--convert-bin", default="convert")
    ap.add_argument("--measure-prefix-root", default="/tmp/kh_stereo_gui_measure")
    ap.add_argument("--subset-corner-coords-dir", default=str(DEFAULT_SUBSET_CORNER_COORDS_DIR))

    ap.add_argument("--testing", action="store_true")
    ap.add_argument("--run-label", default=None)
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument(
        "--cleanup-policy",
        choices=["none", "safe", "aggressive"],
        default="safe",
        help=(
            "Automatic cleanup policy for disk control. "
            "safe=remove extracted/cropped + heavy intermediates, "
            "aggressive=safe + remove processed tgz archives, "
            "none=disable automatic cleanup."
        ),
    )
    ap.add_argument(
        "--skip-process",
        action="store_true",
        help="Skip Stage B2 camera refinement and reuse existing refined cameras for RPC/NITF generation.",
    )
    ap.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Skip Stage C1 (RPC/NITF generation). Run only B1 + B2.",
    )
    ap.add_argument(
        "--rpc-refinement",
        dest="rpc_refinement",
        action="store_true",
        default=True,
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--no-rpc-refinement",
        "--no-RPC-refinement",
        dest="rpc_refinement",
        action="store_false",
        help="Skip Stage C2 RPC refinement.",
    )
    ap.add_argument(
        "--rpc-refinement-order",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Stage C2 polynomial order (1=affine, 2=2nd, 3=3rd; default: 1).",
    )
    ap.add_argument(
        "--rpc-refinement-max-gcp",
        type=int,
        default=200,
        help="Stage C2 max GCPs per tile after subsampling (default: 200).",
    )
    ap.add_argument(
        "--rpc-refinement-dem2gcp-file",
        default=None,
        help="Optional explicit dem2gcp .gcp file for Stage C2.",
    )

    ap.add_argument("--cam2rpc-bin", default=None)
    ap.add_argument("--gdalinfo-bin", default="gdalinfo")
    ap.add_argument("--gdaltransform-bin", default="gdaltransform")
    ap.add_argument("--gdal-translate-bin", default="gdal_translate")

    ap.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)

    if args.tile is None and args.tiles is not None:
        args.tile = args.tiles
    if args.tile is not None:
        if isinstance(args.tile, str):
            tok = args.tile.strip().lower()
            if tok == "" or tok == "auto":
                args.tile = "auto"
            else:
                try:
                    v = int(tok)
                except ValueError:
                    ap.error("--tile must be used as '--tile' or '--tile N' with N > 0.")
                if v <= 0:
                    ap.error("--tile N requires N > 0.")
                args.tile = v
        elif isinstance(args.tile, int):
            if args.tile <= 0:
                ap.error("--tile N requires N > 0.")
    if args.aoi_path is not None:
        args.aoi_path = str(Path(args.aoi_path).resolve())
    if args.aoi_buffer_m < 0:
        ap.error("--aoi-buffer-m must be >= 0.")
    if args.aoi_max_tiles < 1:
        ap.error("--aoi-max-tiles must be >= 1.")
    if not (0.0 < args.aoi_coverage_threshold <= 1.0):
        ap.error("--aoi-coverage-threshold must be in (0, 1].")
    if args.aoi_overlap_m < 0:
        ap.error("--aoi-overlap-m must be >= 0.")
    if args.rpc_refinement_max_gcp < 1:
        ap.error("--rpc-refinement-max-gcp must be >= 1.")

    return args


def main(argv: List[str]) -> int:
    args = parse_args(argv)

    img1_arg = (args.img1 or "").strip()
    img2_arg = (args.img2 or "").strip()
    if bool(img1_arg) != bool(img2_arg):
        raise RuntimeError("Provide both --img1 and --img2 together, or omit both.")
    args.img1 = img1_arg or None
    args.img2 = img2_arg or None

    # --- Upfront GCP auto-detection and interactive prompt ---
    # Skip all GCP prompting when processing stage is skipped.
    gcp_dir = Path(args.gcp_dir).resolve() if args.gcp_dir else DEFAULT_GCP_DIR
    args._use_gcp = False  # internal flag, not a CLI arg
    if args.skip_process:
        warn("Skipping GCP detection/prompt because --skip-process is enabled.")
    elif gcp_dir.is_dir():
        gcp_files = sorted(
            list(gcp_dir.glob("*.gcp")) + list(gcp_dir.glob("*.csv"))
        )
        if gcp_files:
            gcp_names = ", ".join(f.name for f in gcp_files[:10])
            if len(gcp_files) > 10:
                gcp_names += f" ... ({len(gcp_files)} total)"
            print(
                f"\n{CLR_YELLOW}⚠️  Measured GCP files detected in {gcp_dir}:{CLR_RESET}\n"
                f"  {gcp_names}\n"
                f"  (CSV files will be auto-converted to ASP .gcp format)\n"
                f"  GCPs will be used in {CLR_CYAN}Stage B2 — Bundle Adjustment (all passes){CLR_RESET}\n"
                f"  to improve absolute camera positioning.\n"
            )
            if sys.stdin is not None and sys.stdin.isatty():
                while True:
                    ans = input(
                        f"{CLR_YELLOW}Use these GCP files in Bundle Adjustment? [y/n]: {CLR_RESET}"
                    ).strip().lower()
                    if ans in {"y", "yes"}:
                        args._use_gcp = True
                        ok(f"External GCPs enabled from {gcp_dir}")
                        break
                    if ans in {"n", "no"}:
                        ok("External GCPs skipped by user choice.")
                        break
                    print(f"{CLR_YELLOW}Please answer with 'y' or 'n'.{CLR_RESET}")
            else:
                warn(
                    f"Non-interactive session: GCP files found in {gcp_dir} but cannot prompt. "
                    "Skipping measured GCPs."
                )
        else:
            warn(f"No measured GCPs found in {gcp_dir}. Proceeding with metadata corner GCPs only.")
    else:
        warn(f"No measured GCPs found (dir not present: {gcp_dir}). Proceeding with metadata corner GCPs only.")

    py = sys.executable
    aux_root = Path(args.aux_root).resolve()
    aoi_dir = Path(args.aoi_dir).resolve()
    pair_config = Path(args.pair_config).resolve() if args.pair_config else (aux_root / "pair_config.yaml")
    tgz_dir = Path(args.tgz_dir).resolve()
    input_dir = Path(args.input_dir).resolve()
    if (tgz_dir == DEFAULT_TGZ_DIR.resolve()) and (not has_tgz_archives(tgz_dir)):
        legacy_tgz = LEGACY_TGZ_DIR.resolve()
        if has_tgz_archives(legacy_tgz):
            warn(f"No archives in default tgz dir {tgz_dir}. Falling back to legacy tgz dir {legacy_tgz}.")
            tgz_dir = legacy_tgz

    source_dem = Path(args.source_dem).resolve() if args.source_dem else first_dem_in_dir(DEFAULT_DEM_ROOT)
    if args.source_dem is None:
        warn(f"No --source-dem provided. Using default: {source_dem.name}")
    if not source_dem.is_file():
        raise RuntimeError(f"DEM does not exist: {source_dem}")

    results_asp_root = Path(args.results_asp_root).resolve()
    results_rpc_root = Path(args.results_rpc_root).resolve()
    results_asp_root.mkdir(parents=True, exist_ok=True)
    results_rpc_root.mkdir(parents=True, exist_ok=True)

    stage_scripts: Dict[str, Path] = {
        "A1": REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a1_extract_tgz.py",
        "A2": REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a2_build_metadata_footprints.py",
        "A3": REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a3_crop_rotate.py",
        "A4": REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a4_build_mosaics.py",
        "A5": REPO_ROOT / "kh_modules" / "kh_preprocessing_module" / "stage_a5_sync_aux.py",
        "B1": REPO_ROOT / "kh_modules" / "kh_processing_module" / "stage_b1_pair_selection.py",
        "B2": REPO_ROOT / "kh_modules" / "kh_processing_module" / "stage_b2_pair_refinement.py",
        "C1": REPO_ROOT / "kh_modules" / "kh_postprocessing_module" / "stage_c1_rpc_generation.py",
        "C2": REPO_ROOT / "kh_modules" / "kh_postprocessing_module" / "stage_c2_rpc_refinement.py",
    }
    for key, path in stage_scripts.items():
        if not path.is_file():
            raise RuntimeError(f"Missing stage script {key}: {path}")

    stage_times: List[tuple[str, float]] = []
    run_start = time.perf_counter()
    extract_from_tgz: bool = False
    selected_preprocess_images: List[str] = []
    for raw_iid in [args.img1, args.img2]:
        iid = (raw_iid or "").strip()
        if iid and iid not in selected_preprocess_images:
            selected_preprocess_images.append(iid)

    try:
        section("KH Pipeline - Orchestrator")
        ok(f"Repository root: {REPO_ROOT}")
        ok(f"Resume mode: {args.resume}")
        ok(f"Skip process (B2): {args.skip_process}")
        ok(f"Skip postprocess (C1): {args.skip_postprocess}")
        ok(f"RPC refinement (C2): {args.rpc_refinement}")
        ok(f"RPC refinement order: {args.rpc_refinement_order}")
        ok(f"RPC refinement max GCP: {args.rpc_refinement_max_gcp}")
        ok(f"Cleanup policy: {args.cleanup_policy}")
        ok(f"Strong pass2 intrinsics: {args.strong_pass2_intrinsics}")
        ok(f"Measure border mode (A3): {args.measure_border}")
        if args.measure_border:
            ok(f"Subset corner coords dir: {Path(args.subset_corner_coords_dir).resolve()}")
        ok(f"GCP dir: {Path(args.gcp_dir).resolve() if args.gcp_dir else (aux_root / 'GCPs')} (auto-detect)")
        ok(f"Pair config: {pair_config}")
        ok(f"Aux root: {aux_root}")
        ok(f"AOI dir: {aoi_dir}")
        ok(f"TGZ dir: {tgz_dir}")
        if selected_preprocess_images:
            ok(f"Preprocess image scope: {', '.join(selected_preprocess_images)}")
        ok(f"Results ASP root: {results_asp_root}")
        ok(f"Results RPC root: {results_rpc_root}")
        if args.processing_srs:
            ok(f"Processing CRS override (B2): {args.processing_srs}")

        if not args.skip_preprocess:
            cropped_dir = Path(args.cropped_dir).resolve()
            mosaics_dir = Path(args.mosaics_dir).resolve()

            if (
                args.resume
                and sys.stdin is not None
                and sys.stdin.isatty()
                and has_existing_preprocess_outputs(
                    input_dir=input_dir,
                    cropped_dir=cropped_dir,
                    mosaics_dir=mosaics_dir,
                    image_ids=selected_preprocess_images,
                )
            ):
                use_resume = ask_yes_no(
                    f"{CLR_YELLOW}[WARN] Existing preprocessed outputs detected. "
                    f"Skip preprocessing these outputs? [y/n]: {CLR_RESET}"
                )
                if use_resume:
                    ok("Resume mode confirmed. Existing preprocessing outputs may be skipped.")
                else:
                    args.resume = False
                    warn("Resume disabled by user. Preprocessing stages will rerun outputs.")

            tgz_available = has_tgz_archives(tgz_dir)
            extracted_available = has_extracted_images(input_dir)
            if not tgz_available and not extracted_available:
                raise RuntimeError(
                    "No images found to start preprocessing. "
                    f"No raw archives in {tgz_dir} and no extracted images in {input_dir}."
                )

            extract_from_tgz = tgz_available
            if extract_from_tgz:
                ok(f"Raw archives detected in {tgz_dir}. Starting preprocessing from TGZ extraction.")
            else:
                warn(f"No raw archives found in {tgz_dir}. Using extracted images from {input_dir}.")
            preprocess_ids = discover_preprocess_image_ids(
                tgz_dir=tgz_dir,
                input_dir=input_dir,
                requested_image_ids=selected_preprocess_images,
            )
            if not preprocess_ids:
                raise RuntimeError(
                    "Could not resolve any image IDs for preprocessing from requested IDs, tgz archives, or extracted images."
                )
            ok(f"Preprocess queue: {len(preprocess_ids)} image(s): {', '.join(preprocess_ids)}")

            for idx, iid in enumerate(preprocess_ids, start=1):
                section(f"Preprocess Image {idx}/{len(preprocess_ids)} - {iid}")

                if args.resume and _has_mosaic_for_image(mosaics_dir, iid):
                    warn(f"Resume: mosaic already exists for {iid}. Skipping Stage A1-A4 for this image.")
                    stage_times.append((f"Stage A1-A4 - Preprocess ({iid}) [SKIPPED: mosaic exists]", 0.0))
                    continue

                if extract_from_tgz and _has_archive_for_image(tgz_dir, iid):
                    section(f"Stage A1 - Extract TGZ Archives ({iid})")
                    t0 = time.perf_counter()
                    a1_cmd = [
                        py, str(stage_scripts["A1"]),
                        "--python-bin", py,
                        "--tgz-dir", str(tgz_dir),
                        "--out-dir", str(input_dir),
                        "--resume" if args.resume else "--no-resume",
                        "--only-images", iid,
                    ]
                    run_cmd(a1_cmd)
                    stage_times.append((f"Stage A1 - Extract TGZ Archives ({iid})", time.perf_counter() - t0))
                elif has_extracted_images_for_image(input_dir, iid):
                    warn(f"Stage A1 skipped for {iid}: using already extracted images from {input_dir / iid}.")
                    stage_times.append((f"Stage A1 - Extract TGZ Archives ({iid}) [SKIPPED]", 0.0))
                else:
                    raise RuntimeError(
                        f"Cannot preprocess {iid}: no archive in {tgz_dir} and no extracted images in {input_dir / iid}."
                    )

                section(f"Stage A2 - Build Footprints From Metadata ({iid})")
                t0 = time.perf_counter()
                a2_cmd = [
                    py, str(stage_scripts["A2"]),
                    "--python-bin", py,
                    "--metadata-dir", str((aux_root / "metadata").resolve()),
                    "--out-dir", str((aux_root / DEFAULT_IM_FP_FROM_METADATA).resolve()),
                    "--only-images", iid,
                ]
                run_cmd(a2_cmd)
                stage_times.append((f"Stage A2 - Build Footprints From Metadata ({iid})", time.perf_counter() - t0))

                section(f"Stage A3 - Crop/Rotate Subsets ({iid})")
                t0 = time.perf_counter()
                a3_cmd = [
                    py, str(stage_scripts["A3"]),
                    "--python-bin", py,
                    "--input-root", str(input_dir),
                    "--output-root", str(cropped_dir),
                    "--magick-tmp-dir", str(Path(args.magick_tmp_dir).resolve()),
                    "--magick-memory-limit", args.magick_memory_limit,
                    "--magick-map-limit", args.magick_map_limit,
                    "--magick-area-limit", args.magick_area_limit,
                    "--magick-disk-limit", args.magick_disk_limit,
                    "--magick-thread-limit", str(args.magick_thread_limit),
                    "--cleanup-magick-tmp" if args.cleanup_magick_tmp else "--no-cleanup-magick-tmp",
                    "--resume" if args.resume else "--no-resume",
                    "--only-images", iid,
                ]
                if args.measure_border:
                    a3_cmd.extend(
                        [
                            "--measure-border",
                            "--stereo-gui-bin",
                            args.stereo_gui_bin,
                            "--historical-helper-bin",
                            args.historical_helper_bin,
                            "--convert-bin",
                            args.convert_bin,
                            "--measure-prefix-root",
                            str(Path(args.measure_prefix_root).resolve()),
                            "--subset-corner-coords-dir",
                            str(Path(args.subset_corner_coords_dir).resolve()),
                        ]
                    )
                run_cmd(a3_cmd + (["--dry-run"] if args.dry_run else []))
                stage_times.append((f"Stage A3 - Crop/Rotate Subsets ({iid})", time.perf_counter() - t0))

                section(f"Stage A4 - Build Mosaics + Sub16 ({iid})")
                t0 = time.perf_counter()
                a4_cmd = [
                    py, str(stage_scripts["A4"]),
                    "--python-bin", py,
                    "--input-root", str(cropped_dir),
                    "--metadata-dir", str((aux_root / "metadata").resolve()),
                    "--output-root", str(mosaics_dir),
                    "--magick-tmp-dir", str(Path(args.magick_tmp_dir).resolve()),
                    "--magick-memory-limit", args.magick_memory_limit,
                    "--magick-map-limit", args.magick_map_limit,
                    "--magick-area-limit", args.magick_area_limit,
                    "--magick-disk-limit", args.magick_disk_limit,
                    "--magick-thread-limit", str(args.magick_thread_limit),
                    "--cleanup-magick-tmp" if args.cleanup_magick_tmp else "--no-cleanup-magick-tmp",
                    "--resume" if args.resume else "--no-resume",
                    "--only-images", iid,
                ]
                run_cmd(a4_cmd + (["--dry-run"] if args.dry_run else []))
                stage_times.append((f"Stage A4 - Build Mosaics + Sub16 ({iid})", time.perf_counter() - t0))

                section(f"Stage A4a - Validate Mosaic ({iid})")
                mosaic_dir = mosaics_dir / iid
                if args.dry_run:
                    warn(f"Dry-run mode: auto-validation skipped for {iid}. Mosaic path: {mosaic_dir}")
                else:
                    valid, issues, notes = _auto_validate_mosaic_outputs(
                        image_id=iid,
                        mosaics_dir=mosaics_dir,
                        gdalinfo_bin=args.gdalinfo_bin,
                    )
                    if valid:
                        ok(f"Auto-validation passed for {iid}: mosaic + sub16 outputs look valid.")
                    else:
                        warn(f"Auto-validation failed for {iid}.")
                        for it in issues:
                            warn(f"  - {it}")
                        if sys.stdin is not None and sys.stdin.isatty():
                            proceed = ask_yes_no(
                                f"{CLR_YELLOW}[WARN] Mosaic validation issues for {iid}. Continue anyway? [y/n]: {CLR_RESET}"
                            )
                            if not proceed:
                                raise RuntimeError(f"User aborted after mosaic validation issues for {iid}.")
                            warn(f"Proceeding for {iid} by user confirmation despite validation warnings.")
                        else:
                            raise RuntimeError(
                                f"Mosaic validation failed for {iid} in non-interactive mode. Fix outputs and rerun."
                            )
                    if notes:
                        for n in notes:
                            warn(f"Auto-validation note for {iid}: {n}")

                section(f"Stage A4b - Cleanup ({iid})")
                if args.cleanup_policy == "none":
                    warn(f"Cleanup policy 'none': skipping preprocess cleanup for {iid}.")
                elif args.dry_run:
                    warn(f"Dry-run mode: cleanup actions skipped for {iid}.")
                else:
                    rm_bytes, rm_items = _cleanup_preprocess_safe(
                        input_dir=input_dir,
                        cropped_dir=cropped_dir,
                        image_ids=[iid],
                    )
                    ok(
                        f"Safe cleanup {iid}: removed {rm_items} item(s), freed {_format_gb(rm_bytes)} "
                        "(extracted + cropped/rotated; mosaics retained)."
                    )
                    if args.cleanup_policy == "aggressive":
                        tgz_bytes, tgz_items = _cleanup_tgz_archives(tgz_dir, [iid])
                        ok(
                            f"Aggressive cleanup {iid}: removed {tgz_items} archive(s), freed {_format_gb(tgz_bytes)}."
                        )
        else:
            warn("Skipping preprocess stages (--skip-preprocess).")

        section("Stage A5 - Sync Aux Files")
        t0 = time.perf_counter()
        run_cmd([
            py, str(stage_scripts["A5"]),
            "--metadata-src", str((aux_root / "metadata").resolve()),
            "--metadata-dst", str((aux_root / "metadata").resolve()),
            "--footprints-src", str((aux_root / DEFAULT_IM_FP_FROM_METADATA).resolve()),
            "--footprints-dst", str((aux_root / "initial_footprints").resolve()),
        ])
        stage_times.append(("Stage A5 - Sync Aux Files", time.perf_counter() - t0))

        section("Stage B1 - Pair Selection")
        t0 = time.perf_counter()
        pairs_json = (results_asp_root / "_pipeline_logs" / f"pairs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json").resolve()
        pairs_json.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([
            py, str(stage_scripts["B1"]),
            "--mode", "mosaic",
            "--skip-preprocess",
            "--stage-scope", "pair_selection_only",
            "--pairs-out-json", str(pairs_json),
            "--aux-root", str(aux_root),
            "--mosaics-dir", str(Path(args.mosaics_dir).resolve()),
            "--pair-config", str(pair_config),
            "--source-dem", str(source_dem),
            "--pairs-dem-root", str(Path(args.pairs_dem_root).resolve()),
            "--results-asp-root", str(results_asp_root),
            "--results-rpc-root", str(results_rpc_root),
            "--resume" if args.resume else "--no-resume",
        ] + (["--img1", args.img1] if args.img1 else [])
          + (["--img2", args.img2] if args.img2 else [])
          + (["--testing"] if args.testing else [])
          + (["--run-label", args.run_label] if args.run_label else [])
          + (["--dry-run"] if args.dry_run else []))
        stage_times.append(("Stage B1 - Pair Selection", time.perf_counter() - t0))

        pairs = json.loads(pairs_json.read_text(encoding="utf-8"))
        if not pairs:
            raise RuntimeError("No valid pairs to process.")
        if args.img1 and args.img2:
            expected = {args.img1, args.img2}
            if len(pairs) != 1 or {pairs[0].get("img1", ""), pairs[0].get("img2", "")} != expected:
                raise RuntimeError(
                    "Manual pair enforcement failed. "
                    f"Requested pair: {args.img1} {args.img2}. "
                    f"Selected pairs from B1: {pairs}. "
                    "This indicates argument forwarding mismatch; aborting to avoid wrong run."
                )

        if (
            args.mode != "tile"
            and not args.skip_postprocess
            and args.aoi_path is None
            and args.tile is None
        ):
            aoi_candidates = discover_aoi_vectors(aoi_dir)
            if aoi_candidates:
                if sys.stdin is not None and sys.stdin.isatty():
                    selected_aoi = choose_aoi_interactive(aoi_candidates, aoi_dir)
                    args.aoi_path = str(selected_aoi.resolve())
                else:
                    warn(
                        "AOI selection is interactive but this is a non-interactive session. "
                        "Pass --aoi-path explicitly."
                    )
            else:
                warn(f"No AOI vectors found in {aoi_dir}.")

        def _run_c2_rpc_refinement(img1: str, img2: str, pair_name: str, pair_asp_dir: Path) -> None:
            if not args.rpc_refinement:
                ok(f"Skipping Stage C2 for {pair_name} (--no-rpc-refinement).")
                stage_times.append((f"Stage C2 - Pair {pair_name} [SKIPPED]", 0.0))
                return

            pair_rpc_dir_local = results_rpc_root / pair_name
            candidate_dirs = [
                pair_rpc_dir_local / "NITF_Images" / img1,
                pair_rpc_dir_local / "NITF_Images" / img2,
                pair_rpc_dir_local / "tiles" / img1,
                pair_rpc_dir_local / "tiles" / img2,
            ]
            if not any(d.is_dir() for d in candidate_dirs):
                warn(
                    f"Skipping Stage C2 for {pair_name}: no NITF tile directories found "
                    f"under {pair_rpc_dir_local}."
                )
                stage_times.append((f"Stage C2 - Pair {pair_name} [SKIPPED: no NITF tiles]", 0.0))
                return

            section(f"Stage C2 - Pair {pair_name} RPC Refinement")
            t3 = time.perf_counter()
            c2_cmd = [
                py,
                str(stage_scripts["C2"]),
                "--pair-dir",
                str(pair_asp_dir),
                "--rpc-root",
                str(results_rpc_root),
                "--img-id",
                img1,
                "--img-id",
                img2,
                "--order",
                str(args.rpc_refinement_order),
                "--max-gcp",
                str(args.rpc_refinement_max_gcp),
            ]
            if args.rpc_refinement_dem2gcp_file:
                c2_cmd.extend(
                    [
                        "--dem2gcp-file",
                        str(Path(args.rpc_refinement_dem2gcp_file).resolve()),
                    ]
                )
            run_cmd(c2_cmd)
            stage_times.append((f"Stage C2 - Pair {pair_name}", time.perf_counter() - t3))

        section(f"Stage B2/C1/C2 - Process Pairs ({len(pairs)})")
        for p in pairs:
            img1 = p["img1"]
            img2 = p["img2"]
            pair_name = f"{img1}_{img2}"
            pair_asp_dir = results_asp_root / pair_name
            pair_rpc_dir = results_rpc_root / pair_name

            if args.skip_process:
                warn(f"Skipping Stage B2 for {pair_name} (--skip-process). Reusing existing refined cameras.")
                stage_times.append((f"Stage B2 - Pair {pair_name} [SKIPPED]", 0.0))
            else:
                section(f"Stage B2 - Pair {pair_name}")
                t1 = time.perf_counter()
                b2_mode = args.mode if args.mode in {"mosaic", "tile"} else "mosaic"
                b2_cmd = [
                    py, str(stage_scripts["B2"]),
                    "--mode", b2_mode,
                    "--skip-preprocess",
                    "--stage-scope", "processing_only",
                    "--img1", img1,
                    "--img2", img2,
                    "--aux-root", str(aux_root),
                    "--mosaics-dir", str(Path(args.mosaics_dir).resolve()),
                    "--pair-config", str(pair_config),
                    "--source-dem", str(source_dem),
                    "--pairs-dem-root", str(Path(args.pairs_dem_root).resolve()),
                    "--results-asp-root", str(results_asp_root),
                    "--results-rpc-root", str(results_rpc_root),
                    "--sample-tsai", str(Path(args.sample_tsai).resolve()),
                    "--map-tr", str(args.map_tr),
                    "--resume" if args.resume else "--no-resume",
                    "--strong-pass2-intrinsics",
                ]
                if b2_mode == "tile":
                    b2_cmd.extend([
                        "--mosaic-tiles-dir", str(Path(args.mosaic_tiles_dir).resolve()),
                        "--tile-width", str(args.tile_width),
                        "--tile-overlap-pct", str(args.tile_overlap_pct),
                    ])
                b2_cmd += (["--camera-weight", str(args.camera_weight)] if args.camera_weight is not None else [])
                b2_cmd += (["--pass2-intrinsics-to-float", args.pass2_intrinsics_to_float] if args.pass2_intrinsics_to_float else [])
                b2_cmd += (["--processing-srs", str(args.processing_srs)] if args.processing_srs else [])
                b2_cmd += (["--use-gcp"] if args._use_gcp else [])
                b2_cmd += (["--gcp-dir", str(gcp_dir)] if args.gcp_dir or args._use_gcp else [])
                b2_cmd += (["--use-dem2gcp"] if args.use_dem2gcp else [])
                b2_cmd += (["--dem2gcp-max-gcp", str(args.dem2gcp_max_gcp)] if args.dem2gcp_max_gcp != 20000 else [])
                b2_cmd += (["--dem2gcp-gcp-sigma", str(args.dem2gcp_gcp_sigma)] if args.dem2gcp_gcp_sigma != 1.0 else [])
                b2_cmd += (["--dem2gcp-max-disp", str(args.dem2gcp_max_disp)] if args.dem2gcp_max_disp > 0 else [])
                b2_cmd += (["--dem2gcp-dem-tr", str(args.dem2gcp_dem_tr)] if args.dem2gcp_dem_tr else [])
                b2_cmd += (["--dem2gcp-num-matches", str(args.dem2gcp_num_matches)] if args.dem2gcp_num_matches != 100000 else [])
                b2_cmd += (["--skip-pass2"] if args.skip_pass2 else [])
                b2_cmd += (["--post-translate"] if args.post_translate else [])
                b2_cmd += (["--testing"] if args.testing else [])
                b2_cmd += (["--run-label", args.run_label] if args.run_label else [])
                b2_cmd += (["--dry-run"] if args.dry_run else [])
                run_cmd(b2_cmd)
                stage_times.append((f"Stage B2 - Pair {pair_name}", time.perf_counter() - t1))

            if args.mode == "tile":
                ok(f"Tile mode: C1 handled inside B2 for {pair_name}. Skipping separate C1.")
                stage_times.append((f"Stage C1 - Pair {pair_name} [handled by B2 tile mode]", 0.0))
                if args.skip_postprocess:
                    ok(f"Skipping Stage C2 for {pair_name} (--skip-postprocess).")
                    stage_times.append((f"Stage C2 - Pair {pair_name} [SKIPPED]", 0.0))
                else:
                    _run_c2_rpc_refinement(img1, img2, pair_name, pair_asp_dir)
                if args.cleanup_policy != "none" and not args.dry_run:
                    rm_b, rm_n = _cleanup_pair_safe(pair_asp_dir, pair_rpc_dir)
                    ok(
                        f"Safe pair cleanup {pair_name}: removed {rm_n} item(s), "
                        f"freed {_format_gb(rm_b)}."
                    )
                continue

            if args.skip_postprocess:
                ok(f"Skipping Stage C1 for {pair_name} (--skip-postprocess).")
                stage_times.append((f"Stage C1 - Pair {pair_name} [SKIPPED]", 0.0))
                ok(f"Skipping Stage C2 for {pair_name} (--skip-postprocess).")
                stage_times.append((f"Stage C2 - Pair {pair_name} [SKIPPED]", 0.0))
                if args.cleanup_policy != "none" and not args.dry_run:
                    rm_b, rm_n = _cleanup_pair_safe(pair_asp_dir, pair_rpc_dir)
                    ok(
                        f"Safe pair cleanup {pair_name}: removed {rm_n} item(s), "
                        f"freed {_format_gb(rm_b)}."
                    )
                continue

            # Guard: full-mosaic RPC is not possible without AOI or tiling
            if args.aoi_path is None and args.tile is None:
                err(
                    "AOI not given. Generating NITF with RPC for the whole KH9 mosaic extent "
                    "is not possible. Please provide --aoi-path to subset the mosaic, "
                    "or --tile / --tile N to tile the mosaic."
                )
                return 1

            section(f"Stage C1 - Pair {pair_name} RPC/NITF")
            t2 = time.perf_counter()
            c1_cmd = [
                py, str(stage_scripts["C1"]),
                "--mode", "mosaic",
                "--skip-preprocess",
                "--stage-scope", "postprocessing_only",
                "--img1", img1,
                "--img2", img2,
                "--aux-root", str(aux_root),
                "--mosaics-dir", str(Path(args.mosaics_dir).resolve()),
                "--pair-config", str(pair_config),
                "--source-dem", str(source_dem),
                "--pairs-dem-root", str(Path(args.pairs_dem_root).resolve()),
                "--results-asp-root", str(results_asp_root),
                "--results-rpc-root", str(results_rpc_root),
                "--sample-tsai", str(Path(args.sample_tsai).resolve()),
                "--map-tr", str(args.map_tr),
                "--resume" if args.resume else "--no-resume",
                "--gdalinfo-bin", args.gdalinfo_bin,
                "--gdaltransform-bin", args.gdaltransform_bin,
                "--gdal-translate-bin", args.gdal_translate_bin,
            ]
            if args.cam2rpc_bin:
                c1_cmd.extend(["--cam2rpc-bin", args.cam2rpc_bin])
            if args.tile is not None:
                if args.tile == "auto":
                    c1_cmd.extend(["--tile", "auto"])
                else:
                    c1_cmd.extend(["--tile", str(args.tile)])
            if args.aoi_path:
                c1_cmd.extend(
                    [
                        "--aoi-path",
                        str(Path(args.aoi_path).resolve()),
                        "--aoi-buffer-m",
                        str(args.aoi_buffer_m),
                        "--aoi-max-tiles",
                        str(args.aoi_max_tiles),
                        "--aoi-coverage-threshold",
                        str(args.aoi_coverage_threshold),
                        "--aoi-overlap-m",
                        str(args.aoi_overlap_m),
                    ]
                )
                if args.aoi_layer:
                    c1_cmd.extend(["--aoi-layer", args.aoi_layer])
            c1_cmd.append("--tile-F-cam" if args.tile_F_cam else "--no-tile-F-cam")
            c1_cmd.append("--tile-A-cam" if args.tile_A_cam else "--no-tile-A-cam")
            if args.final_nitf_root:
                c1_cmd.extend(["--final-nitf-root", str(Path(args.final_nitf_root).resolve())])
            if args.testing:
                c1_cmd.append("--testing")
            if args.run_label:
                c1_cmd.extend(["--run-label", args.run_label])
            if args.dry_run:
                c1_cmd.append("--dry-run")

            run_cmd(c1_cmd)
            stage_times.append((f"Stage C1 - Pair {pair_name}", time.perf_counter() - t2))
            _run_c2_rpc_refinement(img1, img2, pair_name, pair_asp_dir)
            if args.cleanup_policy != "none" and not args.dry_run:
                rm_b, rm_n = _cleanup_pair_safe(pair_asp_dir, pair_rpc_dir)
                ok(
                    f"Safe pair cleanup {pair_name}: removed {rm_n} item(s), "
                    f"freed {_format_gb(rm_b)}."
                )

        section("Pipeline Complete")
        ok(f"Processed pairs: {len(pairs)}")

    except subprocess.CalledProcessError as exc:
        err(f"Command failed with exit code {exc.returncode}: {' '.join(exc.cmd)}")
        return 1
    except Exception as exc:
        err(str(exc))
        return 1
    finally:
        section("Stage Timing Summary")
        for idx, (name, secs) in enumerate(stage_times, start=1):
            ok(f"{idx:02d}. {name}: {fmt_duration(secs)} ({secs:.3f}s)")
        total = time.perf_counter() - run_start
        ok(f"Total pipeline runtime: {fmt_duration(total)} ({total:.3f}s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
