#!/usr/bin/env python3
"""
Stage D1 — Automated Planimetric Accuracy Validation

Compares a produced orthoimage (e.g. NITF/RPC-based ortho, mapprojected raster)
against a ground-truth basemap using grid-based phase cross-correlation.

Strategy:
  1. Reproject/resample both rasters to a common CRS + resolution (basemap native).
  2. Divide the overlap region into tiles (e.g. 512×512 px).
  3. For each tile, compute normalised phase cross-correlation to get sub-pixel
     (dx, dy) displacement between the two images.
  4. Filter outliers (correlation peak below threshold, displacement > physical limit).
  5. Compute statistics: RMSE_x, RMSE_y, RMSE_total, CE90, mean shift vector.
  6. Produce outputs:
       - Markdown accuracy report
       - Displacement vector CSV (per-tile)
       - Spatial error heatmap (GeoTIFF)

Dependencies: numpy, scipy, GDAL (osgeo).  No OpenCV required.

Usage:
  python stage_d1_ortho_validation.py \
      --ortho path/to/ortho.tif \
      --basemap path/to/basemap.tif \
      --out-dir path/to/validation_output \
      [--tile-size 512] [--min-correlation 0.3] [--max-shift-m 200]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_ASP_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_ASP"
DEFAULT_BASEMAPS_DIR = REPO_ROOT / "data" / "Basemaps"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_kh_derivatives" / "results_ortho_validation"


# ---------------------------------------------------------------------------
# Logging helpers (project standard)
# ---------------------------------------------------------------------------

CLR_RESET = "\033[0m"
CLR_BLUE = "\033[1;34m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _section(title: str) -> None:
    bar = "=" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}{title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")


def _step(msg: str) -> None:
    print(f"{CLR_BLUE}[{_ts()}] STEP{CLR_RESET} {msg}")


def _ok(msg: str) -> None:
    print(f"{CLR_GREEN}[{_ts()}] OK  {msg}{CLR_RESET}")


def _warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{_ts()}] WARN {msg}{CLR_RESET}")


def _err(msg: str) -> None:
    print(f"{CLR_RED}[{_ts()}] ERROR {msg}{CLR_RESET}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _split_pair_name(pair_name: str) -> Tuple[str, str]:
    pair = pair_name.strip()
    if not pair or "_" not in pair:
        raise RuntimeError(f"Invalid pair name: {pair_name}")
    img1, img2 = pair.split("_", 1)
    if not img1 or not img2:
        raise RuntimeError(f"Invalid pair name: {pair_name}")
    return img1, img2


def _extract_orbit(img_id: str) -> Optional[Tuple[str, str]]:
    import re

    m = re.match(r"^(.*?)([FA]\d{3})$", img_id)
    if not m:
        return None
    return m.group(1), m.group(2)


def _find_pair_basemap_candidates(basemaps_dir: Path, img1: str, img2: str) -> List[Path]:
    if not basemaps_dir.is_dir():
        return []
    exts = {".tif", ".tiff", ".jp2", ".ecw", ".vrt"}
    rasters = [p for p in basemaps_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]

    o1 = _extract_orbit(img1)
    o2 = _extract_orbit(img2)
    tokens: List[str] = [img1.lower(), img2.lower()]
    if o1 and o2 and o1[0] == o2[0]:
        common = o1[0].lower()
        tokens.extend(
            [
                f"pair_{common}_{o1[1]}_{o2[1]}".lower(),
                f"pair_{common}_{o2[1]}_{o1[1]}".lower(),
            ]
        )

    matches = [p for p in rasters if any(tok in p.name.lower() for tok in tokens)]

    def _rank(path: Path) -> Tuple[int, str]:
        suf = path.suffix.lower()
        if suf == ".ecw":
            pr = 0
        elif suf in {".tif", ".tiff"}:
            pr = 1
        elif suf == ".jp2":
            pr = 2
        elif suf == ".vrt":
            pr = 3
        else:
            pr = 4
        return (pr, str(path).lower())

    return sorted(matches, key=_rank)


def resolve_inputs(
    ortho_arg: Optional[str],
    basemap_arg: Optional[str],
    out_dir_arg: Optional[str],
    pair_arg: Optional[str],
    image_id_arg: Optional[str],
    results_asp_root: Path,
    basemaps_dir: Path,
    out_root: Path,
) -> Tuple[Path, Path, Path]:
    if ortho_arg and basemap_arg:
        ortho_path = Path(ortho_arg).resolve()
        basemap_path = Path(basemap_arg).resolve()
        out_dir = Path(out_dir_arg).resolve() if out_dir_arg else out_root / "manual"
        return ortho_path, basemap_path, out_dir

    if not pair_arg:
        raise RuntimeError(
            "Provide either (--ortho and --basemap) or --pair for auto resolution."
        )

    img1, img2 = _split_pair_name(pair_arg)
    image_id = (image_id_arg or img1).strip()
    if image_id not in {img1, img2}:
        raise RuntimeError(
            f"--image-id {image_id} is not in pair {pair_arg}. Expected one of: {img1}, {img2}"
        )

    pair_dir = results_asp_root / pair_arg
    if not pair_dir.is_dir():
        raise RuntimeError(f"Pair directory not found: {pair_dir}")

    ortho_path = pair_dir / "val3" / f"{image_id}.map_pass3.tif"
    if not ortho_path.is_file():
        raise RuntimeError(f"Pass3 ortho not found for {image_id}: {ortho_path}")

    if basemap_arg:
        basemap_path = Path(basemap_arg).resolve()
    else:
        cands = _find_pair_basemap_candidates(basemaps_dir, img1, img2)
        if cands:
            basemap_path = cands[0].resolve()
        else:
            fallback = basemaps_dir / ".gcp_picker_cache" / "local_basemap.vrt"
            if fallback.is_file():
                basemap_path = fallback.resolve()
            else:
                raise RuntimeError(
                    f"No pair basemap found in {basemaps_dir}. "
                    "Please place a 10m resolution basemap there."
                )

    out_dir = (
        Path(out_dir_arg).resolve()
        if out_dir_arg
        else (out_root / pair_arg / image_id / "pass3_validation")
    )
    return ortho_path, basemap_path, out_dir


def _format_duration(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{seconds:.1f}s"


@dataclass
class RasterInfo:
    path: Path
    width: int
    height: int
    gt: Tuple[float, float, float, float, float, float]
    srs_wkt: str
    pixel_size_x: float
    pixel_size_y: float
    n_bands: int
    dtype: int
    nodata: Optional[float]


def _set_traditional_axis(srs: Optional[osr.SpatialReference]) -> None:
    if srs is None:
        return
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass


def srs_from_wkt(wkt: str, source_name: str) -> osr.SpatialReference:
    if not wkt or not wkt.strip():
        raise RuntimeError(f"{source_name} has no CRS defined.")
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    _set_traditional_axis(srs)
    return srs


def read_raster_info(path: Path) -> RasterInfo:
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    gt = ds.GetGeoTransform()
    srs_wkt = ds.GetProjection()
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    info = RasterInfo(
        path=path,
        width=ds.RasterXSize,
        height=ds.RasterYSize,
        gt=gt,
        srs_wkt=srs_wkt,
        pixel_size_x=abs(gt[1]),
        pixel_size_y=abs(gt[5]),
        n_bands=ds.RasterCount,
        dtype=band.DataType,
        nodata=nodata,
    )
    ds = None
    return info


def _raster_polygon(info: RasterInfo) -> ogr.Geometry:
    def p(col: float, row: float) -> Tuple[float, float]:
        x = info.gt[0] + col * info.gt[1] + row * info.gt[2]
        y = info.gt[3] + col * info.gt[4] + row * info.gt[5]
        return x, y

    p00 = p(0.0, 0.0)
    p10 = p(float(info.width), 0.0)
    p11 = p(float(info.width), float(info.height))
    p01 = p(0.0, float(info.height))
    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint(p00[0], p00[1])
    ring.AddPoint(p10[0], p10[1])
    ring.AddPoint(p11[0], p11[1])
    ring.AddPoint(p01[0], p01[1])
    ring.AddPoint(p00[0], p00[1])
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    if not poly.IsValid():
        poly = poly.Buffer(0)
    return poly


def compute_overlap_extent_in_target(
    info_a: RasterInfo,
    srs_a: osr.SpatialReference,
    info_b: RasterInfo,
    srs_b: osr.SpatialReference,
    target_srs: osr.SpatialReference,
) -> Optional[Tuple[float, float, float, float]]:
    pa = _raster_polygon(info_a)
    pb = _raster_polygon(info_b)

    cta = osr.CoordinateTransformation(srs_a, target_srs)
    ctb = osr.CoordinateTransformation(srs_b, target_srs)
    pa.Transform(cta)
    pb.Transform(ctb)

    inter = pa.Intersection(pb)
    if inter is None or inter.IsEmpty():
        return None
    if not inter.IsValid():
        inter = inter.Buffer(0)
    if inter is None or inter.IsEmpty():
        return None
    xmin, xmax, ymin, ymax = inter.GetEnvelope()
    if xmin >= xmax or ymin >= ymax:
        return None
    return (float(xmin), float(ymin), float(xmax), float(ymax))


def compute_overlap_extent(
    info_a: RasterInfo, info_b: RasterInfo
) -> Optional[Tuple[float, float, float, float]]:
    """Return (xmin, ymin, xmax, ymax) of the geographic overlap, or None."""
    def extent(info: RasterInfo) -> Tuple[float, float, float, float]:
        x0 = info.gt[0]
        y0 = info.gt[3]
        x1 = x0 + info.width * info.gt[1] + info.height * info.gt[2]
        y1 = y0 + info.width * info.gt[4] + info.height * info.gt[5]
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    ea = extent(info_a)
    eb = extent(info_b)
    xmin = max(ea[0], eb[0])
    ymin = max(ea[1], eb[1])
    xmax = min(ea[2], eb[2])
    ymax = min(ea[3], eb[3])
    if xmin >= xmax or ymin >= ymax:
        return None
    return (xmin, ymin, xmax, ymax)


def reproject_to_common(
    src_path: Path,
    dst_path: Path,
    target_srs_wkt: str,
    extent: Tuple[float, float, float, float],
    pixel_size: float,
    *,
    resample: str = "bilinear",
    as_single_band: bool = True,
) -> Path:
    """Warp src_path to dst_path matching target CRS, extent and pixel size.

    If as_single_band and source is multi-band, average to single band (luminance).
    """
    _step(f"Reprojecting {src_path.name} -> {dst_path.name} (res={pixel_size})")
    xmin, ymin, xmax, ymax = extent

    warp_opts = gdal.WarpOptions(
        format="GTiff",
        outputBounds=(xmin, ymin, xmax, ymax),
        xRes=pixel_size,
        yRes=pixel_size,
        dstSRS=target_srs_wkt,
        resampleAlg=resample,
        creationOptions=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
    )
    ds = gdal.Warp(str(dst_path), str(src_path), options=warp_opts)
    if ds is None:
        raise RuntimeError(f"gdal.Warp failed for {src_path}")

    # If multi-band, convert to single-band luminance (0.299R + 0.587G + 0.114B)
    if as_single_band and ds.RasterCount >= 3:
        _step(f"Converting {dst_path.name} to single-band luminance")
        w, h = ds.RasterXSize, ds.RasterYSize
        r = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        g = ds.GetRasterBand(2).ReadAsArray().astype(np.float32)
        b = ds.GetRasterBand(3).ReadAsArray().astype(np.float32)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        ds = None

        drv = gdal.GetDriverByName("GTiff")
        gt = read_raster_info(dst_path).gt
        srs = target_srs_wkt
        lum_path = dst_path.with_name(dst_path.stem + "_lum.tif")
        out_ds = drv.Create(str(lum_path), w, h, 1, gdal.GDT_Float32,
                            ["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"])
        out_ds.SetGeoTransform(gt)
        out_ds.SetProjection(srs)
        out_ds.GetRasterBand(1).WriteArray(lum)
        out_ds.GetRasterBand(1).SetNoDataValue(0.0)
        out_ds.FlushCache()
        out_ds = None
        return lum_path
    ds = None
    return dst_path


def read_band_as_float(path: Path, band: int = 1) -> Tuple[np.ndarray, RasterInfo]:
    """Read a single band as float32 array."""
    info = read_raster_info(path)
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    arr = ds.GetRasterBand(band).ReadAsArray().astype(np.float32)
    ds = None
    return arr, info


# ---------------------------------------------------------------------------
# Phase cross-correlation (numpy/scipy only)
# ---------------------------------------------------------------------------

def phase_cross_correlation(
    ref_tile: np.ndarray,
    tgt_tile: np.ndarray,
    upsample_factor: int = 10,
) -> Tuple[float, float, float]:
    """Compute sub-pixel (dy, dx) shift and normalised peak correlation.

    Uses the frequency-domain approach:
        Cross-power spectrum = FFT(ref) * conj(FFT(tgt)) / |...|
        Peak of inverse FFT gives integer shift; upsampled refinement for sub-pixel.

    Returns (dy, dx, peak_correlation) where dy is row-shift, dx is col-shift.
    The shift means: tgt is displaced by (dy, dx) relative to ref.
    """
    from numpy.fft import fft2, ifft2, fftshift

    # Normalise tiles to zero-mean, unit-variance
    ref = ref_tile - np.mean(ref_tile)
    tgt = tgt_tile - np.mean(tgt_tile)
    ref_std = np.std(ref)
    tgt_std = np.std(tgt)
    if ref_std < 1e-6 or tgt_std < 1e-6:
        return 0.0, 0.0, 0.0
    ref = ref / ref_std
    tgt = tgt / tgt_std

    shape = ref.shape
    f_ref = fft2(ref)
    f_tgt = fft2(tgt)

    # Cross-power spectrum
    cross = f_ref * np.conj(f_tgt)
    eps = np.finfo(np.float32).eps
    cross /= np.abs(cross) + eps

    # Inverse FFT → correlation surface
    corr = np.real(ifft2(cross))
    corr = fftshift(corr)

    # Integer peak
    peak_idx = np.unravel_index(np.argmax(corr), corr.shape)
    peak_val = corr[peak_idx]
    cy, cx = shape[0] // 2, shape[1] // 2
    dy_int = peak_idx[0] - cy
    dx_int = peak_idx[1] - cx

    # Sub-pixel refinement via parabolic interpolation around peak
    dy_sub, dx_sub = 0.0, 0.0
    py, px = peak_idx

    if 1 <= py < shape[0] - 1:
        vm1 = corr[py - 1, px]
        v0 = corr[py, px]
        vp1 = corr[py + 1, px]
        denom = 2.0 * (2.0 * v0 - vm1 - vp1)
        if abs(denom) > 1e-12:
            dy_sub = (vm1 - vp1) / denom

    if 1 <= px < shape[1] - 1:
        vm1 = corr[py, px - 1]
        v0 = corr[py, px]
        vp1 = corr[py, px + 1]
        denom = 2.0 * (2.0 * v0 - vm1 - vp1)
        if abs(denom) > 1e-12:
            dx_sub = (vm1 - vp1) / denom

    dy = float(dy_int) + dy_sub
    dx = float(dx_int) + dx_sub

    return dy, dx, float(peak_val)


# ---------------------------------------------------------------------------
# Grid-based displacement measurement
# ---------------------------------------------------------------------------

@dataclass
class TileResult:
    """Displacement measurement for a single tile."""
    tile_idx: int
    col_off: int
    row_off: int
    tile_w: int
    tile_h: int
    center_x: float    # map coordinate (CRS units)
    center_y: float    # map coordinate (CRS units)
    dx_px: float       # column shift in pixels
    dy_px: float       # row shift in pixels
    dx_m: float        # easting shift in CRS units (metres)
    dy_m: float        # northing shift in CRS units (metres)
    shift_m: float     # total displacement magnitude
    correlation: float  # normalised peak correlation [0–1]
    valid: bool


def measure_grid_displacements(
    ref_arr: np.ndarray,
    tgt_arr: np.ndarray,
    gt: Tuple[float, float, float, float, float, float],
    tile_size: int,
    min_correlation: float,
    max_shift_px: float,
    nodata_fraction_limit: float = 0.25,
) -> List[TileResult]:
    """Measure displacement on a regular grid of tiles.

    Args:
        ref_arr: reference (basemap) as 2D float32
        tgt_arr: target (ortho) as 2D float32, same shape as ref_arr
        gt: geotransform of both arrays (identical)
        tile_size: tile side length in pixels
        min_correlation: minimum peak correlation to accept
        max_shift_px: maximum displacement in pixels to accept
        nodata_fraction_limit: skip tile if >this fraction is zero/nodata

    Returns list of TileResult.
    """
    h, w = ref_arr.shape
    px_x = abs(gt[1])
    px_y = abs(gt[5])
    results: List[TileResult] = []
    idx = 0

    ny = h // tile_size
    nx = w // tile_size

    _ok(f"Grid: {nx}x{ny} tiles of {tile_size}x{tile_size} px "
        f"(pixel size: {px_x:.4f} x {px_y:.4f} CRS units)")

    for iy in range(ny):
        for ix in range(nx):
            r0 = iy * tile_size
            c0 = ix * tile_size
            ref_tile = ref_arr[r0:r0 + tile_size, c0:c0 + tile_size]
            tgt_tile = tgt_arr[r0:r0 + tile_size, c0:c0 + tile_size]

            # Skip tiles with too much nodata (zeros)
            ref_valid_frac = np.count_nonzero(ref_tile) / ref_tile.size
            tgt_valid_frac = np.count_nonzero(tgt_tile) / tgt_tile.size
            if ref_valid_frac < (1.0 - nodata_fraction_limit) or \
               tgt_valid_frac < (1.0 - nodata_fraction_limit):
                results.append(TileResult(
                    tile_idx=idx, col_off=c0, row_off=r0,
                    tile_w=tile_size, tile_h=tile_size,
                    center_x=gt[0] + (c0 + tile_size / 2) * gt[1],
                    center_y=gt[3] + (r0 + tile_size / 2) * gt[5],
                    dx_px=0, dy_px=0, dx_m=0, dy_m=0, shift_m=0,
                    correlation=0.0, valid=False,
                ))
                idx += 1
                continue

            dy_px, dx_px, corr = phase_cross_correlation(ref_tile, tgt_tile)

            shift_px = math.hypot(dx_px, dy_px)
            valid = corr >= min_correlation and shift_px <= max_shift_px

            center_x = gt[0] + (c0 + tile_size / 2) * gt[1]
            center_y = gt[3] + (r0 + tile_size / 2) * gt[5]
            dx_m = dx_px * px_x
            dy_m = dy_px * px_y
            shift_m = math.hypot(dx_m, dy_m)

            results.append(TileResult(
                tile_idx=idx, col_off=c0, row_off=r0,
                tile_w=tile_size, tile_h=tile_size,
                center_x=center_x, center_y=center_y,
                dx_px=dx_px, dy_px=dy_px,
                dx_m=dx_m, dy_m=dy_m,
                shift_m=shift_m,
                correlation=corr,
                valid=valid,
            ))
            idx += 1

    return results


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@dataclass
class AccuracyStats:
    n_tiles_total: int
    n_tiles_valid: int
    n_tiles_rejected: int
    mean_dx_m: float
    mean_dy_m: float
    std_dx_m: float
    std_dy_m: float
    rmse_x_m: float
    rmse_y_m: float
    rmse_total_m: float
    ce90_m: float
    ce95_m: float
    max_shift_m: float
    median_shift_m: float
    mean_correlation: float


def compute_accuracy_stats(results: List[TileResult]) -> AccuracyStats:
    valid = [r for r in results if r.valid]
    n_total = len(results)
    n_valid = len(valid)
    n_rejected = n_total - n_valid

    if n_valid == 0:
        return AccuracyStats(
            n_tiles_total=n_total, n_tiles_valid=0, n_tiles_rejected=n_rejected,
            mean_dx_m=0, mean_dy_m=0, std_dx_m=0, std_dy_m=0,
            rmse_x_m=0, rmse_y_m=0, rmse_total_m=0,
            ce90_m=0, ce95_m=0, max_shift_m=0, median_shift_m=0,
            mean_correlation=0,
        )

    dx = np.array([r.dx_m for r in valid])
    dy = np.array([r.dy_m for r in valid])
    shifts = np.array([r.shift_m for r in valid])
    corrs = np.array([r.correlation for r in valid])

    rmse_x = float(np.sqrt(np.mean(dx ** 2)))
    rmse_y = float(np.sqrt(np.mean(dy ** 2)))
    rmse_total = float(np.sqrt(np.mean(dx ** 2 + dy ** 2)))

    # CE90 / CE95: circular error at 90th / 95th percentile
    ce90 = float(np.percentile(shifts, 90))
    ce95 = float(np.percentile(shifts, 95))

    return AccuracyStats(
        n_tiles_total=n_total,
        n_tiles_valid=n_valid,
        n_tiles_rejected=n_rejected,
        mean_dx_m=float(np.mean(dx)),
        mean_dy_m=float(np.mean(dy)),
        std_dx_m=float(np.std(dx)),
        std_dy_m=float(np.std(dy)),
        rmse_x_m=rmse_x,
        rmse_y_m=rmse_y,
        rmse_total_m=rmse_total,
        ce90_m=ce90,
        ce95_m=ce95,
        max_shift_m=float(np.max(shifts)),
        median_shift_m=float(np.median(shifts)),
        mean_correlation=float(np.mean(corrs)),
    )


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_displacement_csv(results: List[TileResult], out_path: Path) -> None:
    fieldnames = [
        "tile_idx", "col_off", "row_off", "center_x", "center_y",
        "dx_px", "dy_px", "dx_m", "dy_m", "shift_m",
        "correlation", "valid",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "tile_idx": r.tile_idx,
                "col_off": r.col_off,
                "row_off": r.row_off,
                "center_x": f"{r.center_x:.4f}",
                "center_y": f"{r.center_y:.4f}",
                "dx_px": f"{r.dx_px:.3f}",
                "dy_px": f"{r.dy_px:.3f}",
                "dx_m": f"{r.dx_m:.3f}",
                "dy_m": f"{r.dy_m:.3f}",
                "shift_m": f"{r.shift_m:.3f}",
                "correlation": f"{r.correlation:.4f}",
                "valid": r.valid,
            })
    _ok(f"Displacement CSV: {out_path.name} ({len(results)} tiles)")


def write_error_heatmap_geotiff(
    results: List[TileResult],
    gt: Tuple[float, float, float, float, float, float],
    srs_wkt: str,
    tile_size: int,
    array_shape: Tuple[int, int],
    out_path: Path,
) -> None:
    """Write a GeoTIFF where each tile cell contains the shift magnitude (metres)."""
    h, w = array_shape
    ny = h // tile_size
    nx = w // tile_size

    heatmap = np.full((ny, nx), np.nan, dtype=np.float32)
    for r in results:
        iy = r.row_off // tile_size
        ix = r.col_off // tile_size
        if 0 <= iy < ny and 0 <= ix < nx:
            heatmap[iy, ix] = r.shift_m if r.valid else np.nan

    # Geotransform for the coarser grid
    tile_gt = (
        gt[0],
        gt[1] * tile_size,
        gt[2] * tile_size,
        gt[3],
        gt[4] * tile_size,
        gt[5] * tile_size,
    )

    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(out_path), nx, ny, 1, gdal.GDT_Float32,
                    ["COMPRESS=LZW", "TILED=YES"])
    ds.SetGeoTransform(tile_gt)
    ds.SetProjection(srs_wkt)
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(-9999.0)
    heatmap_out = np.where(np.isnan(heatmap), -9999.0, heatmap)
    band.WriteArray(heatmap_out)
    band.SetDescription("planimetric_shift_m")
    ds.FlushCache()
    ds = None
    _ok(f"Error heatmap GeoTIFF: {out_path.name} ({nx}x{ny} cells)")


def write_displacement_vector_shapefile(
    results: List[TileResult],
    srs_wkt: str,
    out_path: Path,
) -> None:
    """Write a point shapefile with displacement vectors as attributes."""
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if out_path.exists():
        drv.DeleteDataSource(str(out_path))
    ds = drv.CreateDataSource(str(out_path))
    srs = osr.SpatialReference()
    srs.ImportFromWkt(srs_wkt)
    layer = ds.CreateLayer("displacements", srs, ogr.wkbPoint)

    layer.CreateField(ogr.FieldDefn("tile_idx", ogr.OFTInteger))
    for fname in ["dx_m", "dy_m", "shift_m", "corr"]:
        fld = ogr.FieldDefn(fname, ogr.OFTReal)
        fld.SetWidth(12)
        fld.SetPrecision(3)
        layer.CreateField(fld)
    fld_valid = ogr.FieldDefn("valid", ogr.OFTInteger)
    layer.CreateField(fld_valid)

    for r in results:
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField("tile_idx", int(r.tile_idx))
        feat.SetField("dx_m", float(r.dx_m))
        feat.SetField("dy_m", float(r.dy_m))
        feat.SetField("shift_m", float(r.shift_m))
        feat.SetField("corr", float(r.correlation))
        feat.SetField("valid", 1 if r.valid else 0)
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint(r.center_x, r.center_y)
        feat.SetGeometry(pt)
        layer.CreateFeature(feat)
        feat = None

    ds = None
    _ok(f"Displacement shapefile: {out_path.name} ({len(results)} points)")


def write_markdown_report(
    stats: AccuracyStats,
    ortho_path: Path,
    basemap_path: Path,
    pixel_size: float,
    tile_size: int,
    out_path: Path,
) -> None:
    lines = [
        f"# Ortho Planimetric Accuracy Report",
        f"",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Inputs",
        f"",
        f"| Parameter | Value |",
        f"|-----------|-------|",
        f"| Orthoimage | `{ortho_path.name}` |",
        f"| Basemap (ground truth) | `{basemap_path.name}` |",
        f"| Comparison pixel size | {pixel_size:.4f} m |",
        f"| Tile size | {tile_size} px ({tile_size * pixel_size:.1f} m) |",
        f"",
        f"## Summary Statistics",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Tiles measured | {stats.n_tiles_valid} / {stats.n_tiles_total} |",
        f"| Tiles rejected | {stats.n_tiles_rejected} |",
        f"| Mean correlation | {stats.mean_correlation:.4f} |",
        f"",
        f"## Planimetric Accuracy",
        f"",
        f"| Metric | X (Easting) | Y (Northing) | Total |",
        f"|--------|-------------|--------------|-------|",
        f"| Mean shift (m) | {stats.mean_dx_m:.3f} | {stats.mean_dy_m:.3f} | — |",
        f"| Std dev (m) | {stats.std_dx_m:.3f} | {stats.std_dy_m:.3f} | — |",
        f"| **RMSE (m)** | **{stats.rmse_x_m:.3f}** | **{stats.rmse_y_m:.3f}** | **{stats.rmse_total_m:.3f}** |",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| **CE90** (m) | **{stats.ce90_m:.3f}** |",
        f"| **CE95** (m) | **{stats.ce95_m:.3f}** |",
        f"| Median shift (m) | {stats.median_shift_m:.3f} |",
        f"| Max shift (m) | {stats.max_shift_m:.3f} |",
        f"",
        f"## Interpretation",
        f"",
        f"- **RMSE**: Root Mean Square Error of planimetric displacement.",
        f"- **CE90/CE95**: Circular Error at 90th/95th percentile — "
        f"90%/95% of measured points fall within this radius of the true position.",
        f"- **Mean shift**: Systematic bias vector. Non-zero values indicate "
        f"a consistent translation that could be corrected by a simple shift.",
        f"",
    ]

    if stats.n_tiles_valid == 0:
        lines.extend([
            f"**WARNING**: No valid tiles were measured. Possible causes:",
            f"- No spatial overlap between ortho and basemap",
            f"- All tiles below correlation threshold",
            f"- Radiometric mismatch too severe",
        ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    _ok(f"Markdown report: {out_path.name}")


# ---------------------------------------------------------------------------
# Main validation pipeline
# ---------------------------------------------------------------------------

def run_validation(
    ortho_path: Path,
    basemap_path: Path,
    out_dir: Path,
    tile_size: int = 512,
    target_pixel_size: Optional[float] = None,
    target_epsg: Optional[int] = None,
    min_correlation: float = 0.3,
    max_shift_m: float = 200.0,
    dry_run: bool = False,
) -> Optional[AccuracyStats]:
    """Run the full validation pipeline.

    Args:
        ortho_path: path to the orthoimage to validate
        basemap_path: path to the ground-truth basemap (RGB, ~0.5m)
        out_dir: output directory for reports and artifacts
        tile_size: correlation tile size in pixels (default 512)
        target_pixel_size: comparison resolution in CRS units; if None,
                           uses the coarser of the two inputs
        target_epsg: optional EPSG code for metric comparison CRS override
        min_correlation: minimum correlation peak to accept a tile
        max_shift_m: maximum displacement in metres to accept a tile
        dry_run: if True, only log what would happen

    Returns AccuracyStats or None if dry_run.
    """
    _section("Stage D1 - Ortho Planimetric Validation")

    ensure_dir(out_dir)
    tmp_dir = out_dir / "tmp"
    ensure_dir(tmp_dir)

    # --- Read input metadata ---
    _step("Reading input raster metadata")
    ortho_info = read_raster_info(ortho_path)
    basemap_info = read_raster_info(basemap_path)

    _ok(f"Ortho:   {ortho_info.width}x{ortho_info.height} px, "
        f"pixel={ortho_info.pixel_size_x:.4f}x{ortho_info.pixel_size_y:.4f}, "
        f"bands={ortho_info.n_bands}")
    _ok(f"Basemap: {basemap_info.width}x{basemap_info.height} px, "
        f"pixel={basemap_info.pixel_size_x:.4f}x{basemap_info.pixel_size_y:.4f}, "
        f"bands={basemap_info.n_bands}")

    # --- Determine comparison CRS and resolution ---
    ortho_srs = srs_from_wkt(ortho_info.srs_wkt, "Ortho")
    basemap_srs = srs_from_wkt(basemap_info.srs_wkt, "Basemap")

    target_srs: osr.SpatialReference
    if target_epsg is not None:
        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(int(target_epsg))
        _set_traditional_axis(target_srs)
    elif basemap_srs.IsProjected():
        target_srs = basemap_srs.Clone()
    elif ortho_srs.IsProjected():
        target_srs = ortho_srs.Clone()
    else:
        raise RuntimeError(
            "Both ortho and basemap are in geographic CRS. "
            "Please pass --target-epsg with a projected CRS."
        )
    _set_traditional_axis(target_srs)
    target_srs_wkt = target_srs.ExportToWkt()
    srs_name = target_srs.GetAttrValue("PROJCS") or target_srs.GetAttrValue("GEOGCS") or "unknown"
    if not target_srs.IsProjected():
        raise RuntimeError(
            f"Target CRS is not projected ({srs_name}). "
            "Please pass a projected --target-epsg for metric validation."
        )

    if target_pixel_size is None:
        if ortho_srs.IsProjected() and bool(ortho_srs.IsSame(target_srs)):
            target_pixel_size = max(ortho_info.pixel_size_x, ortho_info.pixel_size_y)
        elif basemap_srs.IsProjected() and bool(basemap_srs.IsSame(target_srs)):
            target_pixel_size = max(basemap_info.pixel_size_x, basemap_info.pixel_size_y)
        else:
            target_pixel_size = max(ortho_info.pixel_size_x, ortho_info.pixel_size_y)
    if target_pixel_size <= 0:
        raise RuntimeError(f"Invalid target pixel size: {target_pixel_size}")

    _ok(f"Target CRS: {srs_name}")
    _ok(f"Comparison pixel size: {target_pixel_size:.4f} m")
    _ok(f"Tile size: {tile_size} px = {tile_size * target_pixel_size:.1f} m on ground")

    # --- Compute overlap ---
    _step("Computing overlap extent")
    overlap_extent = compute_overlap_extent_in_target(
        ortho_info,
        ortho_srs,
        basemap_info,
        basemap_srs,
        target_srs,
    )
    if overlap_extent is None:
        raise RuntimeError("No overlap between ortho and basemap in target CRS.")
    xmin, ymin, xmax, ymax = overlap_extent
    _ok(
        f"Overlap extent: xmin={xmin:.2f} ymin={ymin:.2f} "
        f"xmax={xmax:.2f} ymax={ymax:.2f}"
    )

    max_shift_px = max_shift_m / target_pixel_size
    _ok(f"Max shift filter: {max_shift_m:.1f} m = {max_shift_px:.1f} px")

    if dry_run:
        _ok("Dry run — skipping actual processing.")
        return None

    # --- Reproject both to common grid ---
    _step("Reprojecting ortho to target CRS/overlap extent")
    ortho_repr = reproject_to_common(
        ortho_path,
        tmp_dir / "ortho_repr.tif",
        target_srs_wkt,
        overlap_extent,
        target_pixel_size,
        as_single_band=True,
    )

    _step("Reprojecting basemap to target CRS/overlap extent")
    basemap_repr = reproject_to_common(
        basemap_path,
        tmp_dir / "basemap_repr.tif",
        target_srs_wkt,
        overlap_extent,
        target_pixel_size,
        as_single_band=True,
    )

    # --- Read aligned arrays ---
    _step("Reading aligned arrays")
    ortho_arr, ortho_repr_info = read_band_as_float(ortho_repr)
    basemap_arr, basemap_repr_info = read_band_as_float(basemap_repr)

    # Ensure same shape (should be from same warp extent, but verify)
    min_h = min(ortho_arr.shape[0], basemap_arr.shape[0])
    min_w = min(ortho_arr.shape[1], basemap_arr.shape[1])
    ortho_arr = ortho_arr[:min_h, :min_w]
    basemap_arr = basemap_arr[:min_h, :min_w]
    _ok(f"Aligned arrays: {min_w}x{min_h} px")

    # --- Mask: only measure where BOTH have data ---
    ortho_has_data = ortho_arr != 0
    basemap_has_data = basemap_arr != 0
    both_valid = ortho_has_data & basemap_has_data
    overlap_frac = np.count_nonzero(both_valid) / both_valid.size
    _ok(f"Overlap coverage: {overlap_frac * 100:.1f}%")

    if overlap_frac < 0.01:
        _warn("Less than 1% overlap — accuracy results will be unreliable.")

    # --- Grid correlation ---
    _section("Grid-Based Phase Cross-Correlation")
    results = measure_grid_displacements(
        ref_arr=basemap_arr,
        tgt_arr=ortho_arr,
        gt=ortho_repr_info.gt,
        tile_size=tile_size,
        min_correlation=min_correlation,
        max_shift_px=max_shift_px,
    )

    valid_count = sum(1 for r in results if r.valid)
    _ok(f"Measured: {valid_count} valid / {len(results)} total tiles")

    # --- Compute statistics ---
    _section("Accuracy Statistics")
    stats = compute_accuracy_stats(results)

    _ok(f"RMSE_x:  {stats.rmse_x_m:.3f} m")
    _ok(f"RMSE_y:  {stats.rmse_y_m:.3f} m")
    _ok(f"RMSE:    {stats.rmse_total_m:.3f} m")
    _ok(f"CE90:    {stats.ce90_m:.3f} m")
    _ok(f"CE95:    {stats.ce95_m:.3f} m")
    _ok(f"Mean shift: dx={stats.mean_dx_m:.3f} m, dy={stats.mean_dy_m:.3f} m")
    _ok(f"Median shift: {stats.median_shift_m:.3f} m")
    _ok(f"Max shift: {stats.max_shift_m:.3f} m")
    _ok(f"Mean correlation: {stats.mean_correlation:.4f}")

    # --- Write outputs ---
    _section("Writing Outputs")

    write_displacement_csv(results, out_dir / "displacement_vectors.csv")

    write_error_heatmap_geotiff(
        results,
        gt=ortho_repr_info.gt,
        srs_wkt=target_srs_wkt,
        tile_size=tile_size,
        array_shape=(min_h, min_w),
        out_path=out_dir / "error_heatmap.tif",
    )

    write_displacement_vector_shapefile(
        results,
        srs_wkt=target_srs_wkt,
        out_path=out_dir / "displacement_vectors.shp",
    )

    write_markdown_report(
        stats,
        ortho_path=ortho_path,
        basemap_path=basemap_path,
        pixel_size=target_pixel_size,
        tile_size=tile_size,
        out_path=out_dir / "accuracy_report.md",
    )

    # --- Cleanup temp ---
    _step("Cleaning up temp files")
    for f in tmp_dir.glob("*"):
        try:
            f.unlink()
        except OSError:
            pass
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    _section("Stage D1 Complete")
    _ok(f"Done. Validated tiles={stats.n_tiles_valid} "
        f"Rejected={stats.n_tiles_rejected} "
        f"RMSE={stats.rmse_total_m:.3f}m CE90={stats.ce90_m:.3f}m")

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage D1: Automated planimetric accuracy validation of orthoimagery.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Examples:
              # Validate a NITF ortho tile against a national ortho basemap
              python stage_d1_ortho_validation.py \\
                  --ortho results_NITF-RPC/pair_X/mosaic/img_rpc00b.ntf \\
                  --basemap data/basemaps/national_ortho_05m.tif \\
                  --out-dir results_kh_derivatives/validation/pair_X

              # Custom tile size and thresholds
              python stage_d1_ortho_validation.py \\
                  --ortho ortho.tif --basemap basemap.tif \\
                  --out-dir val_out --tile-size 256 --min-correlation 0.4

              # Pair auto mode (uses val3 pass3 ortho + pair basemap from data/Basemaps)
              python stage_d1_ortho_validation.py \\
                  --pair D3C1213-200366F027_D3C1213-200366A028 \\
                  --image-id D3C1213-200366F027
        """),
    )

    ap.add_argument(
        "--ortho", required=False,
        help="Path to the orthoimage to validate (GeoTIFF, NITF, etc.)",
    )
    ap.add_argument(
        "--basemap", required=False,
        help="Path to the ground-truth basemap raster (e.g. national ortho at 0.5m RGB).",
    )
    ap.add_argument(
        "--out-dir", required=False,
        help="Output directory for validation report and artifacts.",
    )
    ap.add_argument(
        "--pair",
        required=False,
        help="Pair name for auto input resolution (e.g. D3C...F027_D3C...A028).",
    )
    ap.add_argument(
        "--image-id",
        required=False,
        help="In --pair mode, image id to validate (default: pair img1).",
    )
    ap.add_argument(
        "--results-asp-root",
        default=str(DEFAULT_RESULTS_ASP_ROOT),
        help="ASP pair results root for --pair mode.",
    )
    ap.add_argument(
        "--basemaps-dir",
        default=str(DEFAULT_BASEMAPS_DIR),
        help="Basemap directory for --pair mode (default: data/Basemaps).",
    )
    ap.add_argument(
        "--out-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Default output root when --out-dir is not passed.",
    )

    ap.add_argument(
        "--tile-size", type=int, default=512,
        help="Correlation tile size in pixels (default: 512).",
    )
    ap.add_argument(
        "--pixel-size", type=float, default=None,
        help="Comparison resolution in CRS units (metres). "
             "Default: coarser of the two inputs.",
    )
    ap.add_argument(
        "--target-epsg", type=int, default=None,
        help="Optional projected EPSG code for comparison CRS (recommended when basemap is geographic).",
    )
    ap.add_argument(
        "--min-correlation", type=float, default=0.3,
        help="Minimum normalised correlation peak to accept a tile (default: 0.3).",
    )
    ap.add_argument(
        "--max-shift-m", type=float, default=200.0,
        help="Maximum displacement in metres to accept (default: 200).",
    )

    ap.add_argument("--dry-run", action="store_true", help="Log plan without processing.")

    args = ap.parse_args(argv)
    if bool(args.ortho) != bool(args.basemap):
        ap.error("Provide both --ortho and --basemap together, or neither (use --pair mode).")
    if not args.ortho and not args.pair:
        ap.error("Provide either --ortho/--basemap or --pair.")
    return args


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)

    results_asp_root = Path(args.results_asp_root).resolve()
    basemaps_dir = Path(args.basemaps_dir).resolve()
    out_root = Path(args.out_root).resolve()

    try:
        ortho_path, basemap_path, out_dir = resolve_inputs(
            ortho_arg=args.ortho,
            basemap_arg=args.basemap,
            out_dir_arg=args.out_dir,
            pair_arg=args.pair,
            image_id_arg=args.image_id,
            results_asp_root=results_asp_root,
            basemaps_dir=basemaps_dir,
            out_root=out_root,
        )
    except Exception as exc:
        _err(str(exc))
        return 1

    _section("Stage D1 - Resolved Inputs")
    if args.pair:
        _ok(f"Pair mode: {args.pair}")
    _ok(f"Ortho: {ortho_path}")
    _ok(f"Basemap: {basemap_path}")
    _ok(f"Output dir: {out_dir}")
    _ok(f"Basemaps dir: {basemaps_dir}")

    if not ortho_path.is_file():
        _err(f"Ortho not found: {ortho_path}")
        return 1
    if not basemap_path.is_file():
        _err(f"Basemap not found: {basemap_path}")
        return 1

    t0 = time.perf_counter()
    try:
        stats = run_validation(
            ortho_path=ortho_path,
            basemap_path=basemap_path,
            out_dir=out_dir,
            tile_size=args.tile_size,
            target_pixel_size=args.pixel_size,
            target_epsg=args.target_epsg,
            min_correlation=args.min_correlation,
            max_shift_m=args.max_shift_m,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        _err(f"Validation failed: {exc}")
        import traceback
        traceback.print_exc()
        return 1

    elapsed = time.perf_counter() - t0
    _ok(f"Total runtime: {_format_duration(elapsed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
