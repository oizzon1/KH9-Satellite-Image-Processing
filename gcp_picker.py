#!/usr/bin/env python3
"""
Standalone KH-9 pair GCP picker.

Layout:
  - Left/top:  image 1 (pixel space)
  - Left/bot:  image 2 (pixel space)
  - Right:     reference raster (pixel space, georeferenced)

Workflow per point id:
  1) Click on image 1 panel.
  2) Click on image 2 panel.
  3) Click on reference panel.

The reference click is transformed to WGS84 lon/lat. Height is sampled from DEM
and converted to ellipsoidal using geoid undulation:

    h_ellipsoid = H_msl + N

Two CSV files are written (same point ids):
  data/aux_files/GCPs/<IMG1_ID>.csv
  data/aux_files/GCPs/<IMG2_ID>.csv

Each CSV row schema:
  id,lon,lat,h,col,row
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from osgeo import gdal, osr

plt = None  # Imported at runtime in main()
MplButton = None  # Imported at runtime in main()
try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # type: ignore


DEFAULT_GEOID = Path("/home/developer/StereoPipeline-3.6.0/share/geoids/egm96-5.jp2")
DEFAULT_OUT_DIR = Path("data/aux_files/GCPs")
DEFAULT_ESRI_WMTS = "https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/WMTS/1.0.0/WMTSCapabilities.xml"
# Legacy local basemap dir removed — ESRI WorldImagery is now the default.
# Keep the constant for backward compatibility with any CLI invocation using --basemaps-dir.
DEFAULT_BASEMAPS_DIR = Path("data/Basemaps")
DEFAULT_DEM_GEOID_BIN = Path("/home/developer/StereoPipeline-3.6.0/bin/dem_geoid")
DEFAULT_GEOID_PRECOMP_MAX_SIDE = 2500
AUTO_RESULTS_ASP = Path("results_kh_derivatives/results_ASP")
AUTO_MOSAICS_DIR = Path("data/images/mosaics")
AUTO_DEM_DIR = Path("data/dem")
AUTO_PAIR_CONFIG = Path("data/aux_files/pair_config.yaml")


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
        return False
    term = os.environ.get("TERM", "")
    return term.lower() != "dumb"


_USE_COLOR = _supports_color()
_RST = "\033[0m" if _USE_COLOR else ""
_BOLD = "\033[1m" if _USE_COLOR else ""
_RED = "\033[31m" if _USE_COLOR else ""
_GREEN = "\033[32m" if _USE_COLOR else ""
_YELLOW = "\033[33m" if _USE_COLOR else ""
_BLUE = "\033[34m" if _USE_COLOR else ""
_MAGENTA = "\033[35m" if _USE_COLOR else ""
_CYAN = "\033[36m" if _USE_COLOR else ""


def _paint(text: str, color: str, bold: bool = False) -> str:
    if not _USE_COLOR:
        return text
    return f"{_BOLD if bold else ''}{color}{text}{_RST}"


def _header(title: str, color: Optional[str] = None) -> None:
    bar = "=" * len(title)
    c = _BLUE if color is None else color
    print(_paint(f"\n{bar}\n{title}\n{bar}", c, bold=True), flush=True)


def _log_info(msg: str) -> None:
    print(f"{_paint('[INFO]', _BLUE, bold=True)} {msg}", flush=True)


def _log_ok(msg: str) -> None:
    print(f"{_paint('[OK]', _GREEN, bold=True)} {msg}", flush=True)


def _log_warn(msg: str) -> None:
    print(f"{_paint('[WARN]', _YELLOW, bold=True)} {msg}", flush=True)


def _log_error(msg: str) -> None:
    print(f"{_paint('[ERROR]', _RED, bold=True)} {msg}", flush=True)


@dataclass
class PairCandidate:
    name: str
    img1: str
    img2: str
    img1_sub16: Path
    img2_sub16: Path
    pair_dir: Optional[Path] = None
    ref_raster: Optional[Path] = None


def _axis_traditional(srs: osr.SpatialReference) -> osr.SpatialReference:
    s = srs.Clone()
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return s


def _inv_gt(gt: Tuple[float, float, float, float, float, float]) -> Tuple[float, float, float, float, float, float]:
    inv = gdal.InvGeoTransform(gt)
    if inv is None:
        raise RuntimeError("Failed to invert geotransform.")
    # Some GDAL builds return (success, gt) and others return gt directly.
    if isinstance(inv, tuple) and len(inv) == 2 and isinstance(inv[0], (bool, int)):
        ok, out = inv
        if not ok:
            raise RuntimeError("Failed to invert geotransform.")
        return tuple(out)  # type: ignore[arg-type]
    return tuple(inv)  # type: ignore[arg-type]


def _pixel_to_world(gt: Tuple[float, float, float, float, float, float], col: float, row: float) -> Tuple[float, float]:
    x = gt[0] + col * gt[1] + row * gt[2]
    y = gt[3] + col * gt[4] + row * gt[5]
    return x, y


def _world_to_pixel(inv_gt: Tuple[float, float, float, float, float, float], x: float, y: float) -> Tuple[float, float]:
    col = inv_gt[0] + inv_gt[1] * x + inv_gt[2] * y
    row = inv_gt[3] + inv_gt[4] * x + inv_gt[5] * y
    return col, row


def _raster_bounds(gt: Tuple[float, float, float, float, float, float], width: int, height: int) -> Tuple[float, float, float, float]:
    pts = [
        _pixel_to_world(gt, 0.0, 0.0),
        _pixel_to_world(gt, float(width), 0.0),
        _pixel_to_world(gt, float(width), float(height)),
        _pixel_to_world(gt, 0.0, float(height)),
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _ct(src: osr.SpatialReference, dst: osr.SpatialReference) -> osr.CoordinateTransformation:
    return osr.CoordinateTransformation(_axis_traditional(src), _axis_traditional(dst))


def _tx(ct_obj: osr.CoordinateTransformation, x: float, y: float) -> Tuple[float, float]:
    out = ct_obj.TransformPoint(x, y)
    return float(out[0]), float(out[1])


def _pct_stretch(arr: np.ndarray, nodata: Optional[float], pmin: float, pmax: float) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    mask = np.isfinite(a)
    if nodata is not None:
        mask &= (a != float(nodata))
    if not np.any(mask):
        return np.zeros_like(a, dtype=np.float32)
    lo, hi = np.percentile(a[mask], [pmin, pmax])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    out = (a - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~mask] = 0.0
    return out


def _valid_mask(arr: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    m = np.isfinite(arr)
    if nodata is not None:
        m &= (arr != float(nodata))
    return m


def _target_valid_alpha(target: "RasterView", out_w: int, out_h: int) -> np.ndarray:
    try:
        b = target.ds.GetRasterBand(1)
        a = b.ReadAsArray(0, 0, target.width, target.height, int(out_w), int(out_h))
        if a is None:
            return np.ones((int(out_h), int(out_w)), dtype=np.float32)
        m = _valid_mask(a, b.GetNoDataValue())
        return m.astype(np.float32)
    except Exception:
        return np.ones((int(out_h), int(out_w)), dtype=np.float32)


@dataclass
class RasterView:
    path: Path
    ds: gdal.Dataset
    width: int
    height: int
    gt: Optional[Tuple[float, float, float, float, float, float]]
    inv_gt: Optional[Tuple[float, float, float, float, float, float]]
    srs: Optional[osr.SpatialReference]
    display: np.ndarray
    display_alpha: Optional[np.ndarray]
    nodata: Optional[float]


def guess_fullres_from_sub16_path(path: Path) -> Optional[Path]:
    """Best-effort map from *_sub16 raster path to full-resolution raster path."""
    name = path.name
    cands: List[Path] = []
    if "_mosaic_sub16.tif" in name:
        cands.append(path.with_name(name.replace("_mosaic_sub16.tif", "_mosaic.tif")))
    if name.endswith("_sub16.tif"):
        cands.append(path.with_name(name.replace("_sub16.tif", ".tif")))
    stem = path.stem
    if "_sub16" in stem:
        cands.append(path.with_name(stem.replace("_sub16", "", 1) + path.suffix))
    for c in cands:
        if c.is_file():
            return c
    return None


def ensure_sub4_from_sub16(sub16_path: Path) -> Path:
    """Build or reuse *_mosaic_sub4.tif from full mosaic for better GCP targeting."""
    name = sub16_path.name
    if "_mosaic_sub16.tif" not in name:
        return sub16_path
    sub4_path = sub16_path.with_name(name.replace("_mosaic_sub16.tif", "_mosaic_sub4.tif"))
    if sub4_path.is_file():
        return sub4_path
    full_path = guess_fullres_from_sub16_path(sub16_path)
    if full_path is None or not full_path.is_file():
        return sub16_path
    ds = gdal.Open(str(full_path), gdal.GA_ReadOnly)
    if ds is None:
        return sub16_path
    fw, fh = int(ds.RasterXSize), int(ds.RasterYSize)
    out_w = max(1, fw // 4)
    out_h = max(1, fh // 4)
    _log_info(f"Building sub4 mosaic for targeting: {sub4_path.name} ({out_w}x{out_h})")
    try:
        gdal.Translate(
            str(sub4_path),
            ds,
            width=out_w,
            height=out_h,
            resampleAlg="bilinear",
            creationOptions=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
        )
    except Exception as exc:
        _log_warn(f"Failed to build sub4 mosaic ({exc}); using sub16 instead.")
        return sub16_path
    if sub4_path.is_file():
        _log_ok(f"Sub4 mosaic ready: {sub4_path.name}")
        return sub4_path
    return sub16_path


def open_raster_for_view(path: Path, max_display_px: int = 2200, pmin: float = 2.0, pmax: float = 98.0) -> RasterView:
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    w, h = int(ds.RasterXSize), int(ds.RasterYSize)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid raster size for {path}: {w}x{h}")

    # max_display_px <= 0 means: load/render at native raster resolution.
    if int(max_display_px) <= 0:
        bw, bh = w, h
    else:
        scale = min(1.0, float(max_display_px) / float(max(w, h)))
        bw = max(1, int(round(w * scale)))
        bh = max(1, int(round(h * scale)))

    band_count = int(ds.RasterCount)
    nodata: Optional[float] = None
    if band_count >= 1:
        nodata = ds.GetRasterBand(1).GetNoDataValue()

    if band_count >= 3:
        chans: List[np.ndarray] = []
        valid = np.zeros((bh, bw), dtype=bool)
        for i in [1, 2, 3]:
            b = ds.GetRasterBand(i)
            a = b.ReadAsArray(0, 0, w, h, bw, bh)
            valid |= _valid_mask(a, b.GetNoDataValue())
            chans.append(_pct_stretch(a, b.GetNoDataValue(), pmin, pmax))
        disp = np.dstack(chans)
        disp_alpha = valid.astype(np.float32)
    else:
        b = ds.GetRasterBand(1)
        a = b.ReadAsArray(0, 0, w, h, bw, bh)
        disp = _pct_stretch(a, b.GetNoDataValue(), pmin, pmax)
        disp_alpha = _valid_mask(a, b.GetNoDataValue()).astype(np.float32)

    gt_raw = ds.GetGeoTransform(can_return_null=True)
    gt = tuple(gt_raw) if gt_raw is not None else None
    inv = _inv_gt(gt) if gt is not None else None

    proj = ds.GetProjectionRef() or ""
    srs: Optional[osr.SpatialReference] = None
    if proj.strip():
        s = osr.SpatialReference()
        s.ImportFromWkt(proj)
        srs = s

    return RasterView(
        path=path,
        ds=ds,
        width=w,
        height=h,
        gt=gt,
        inv_gt=inv,
        srs=srs,
        display=disp,
        display_alpha=disp_alpha,
        nodata=nodata,
    )


def sample_raster_nearest(ds: gdal.Dataset, gt: Tuple[float, float, float, float, float, float], inv_gt: Tuple[float, float, float, float, float, float], x: float, y: float) -> Optional[float]:
    col, row = _world_to_pixel(inv_gt, x, y)
    ci, ri = int(round(col)), int(round(row))
    if ci < 0 or ri < 0 or ci >= ds.RasterXSize or ri >= ds.RasterYSize:
        return None
    b = ds.GetRasterBand(1)
    arr = b.ReadAsArray(ci, ri, 1, 1)
    if arr is None:
        return None
    v = float(arr[0, 0])  # raw stored value
    nd = b.GetNoDataValue()
    if nd is not None and math.isfinite(nd) and v == float(nd):
        return None
    if not math.isfinite(v):
        return None
    # Respect optional GDAL per-band scale/offset (not applied automatically by ReadAsArray).
    sc = b.GetScale()
    off = b.GetOffset()
    if sc is not None and math.isfinite(float(sc)):
        v *= float(sc)
    if off is not None and math.isfinite(float(off)):
        v += float(off)
    return v


def _find_local_basemap_rasters(basemaps_dir: Path) -> List[Path]:
    if not basemaps_dir.is_dir():
        return []
    cache_dir = (basemaps_dir / ".gcp_picker_cache").resolve()
    exts = {".ecw", ".tif", ".tiff", ".geotiff", ".jp2", ".img", ".vrt"}
    candidates: List[Path] = []
    for p in basemaps_dir.rglob("*"):
        if not p.is_file():
            continue
        try:
            if cache_dir in p.resolve().parents:
                continue
        except Exception:
            pass
        if p.suffix.lower() not in exts:
            continue
        # Verify GDAL can open it as raster.
        try:
            ds = gdal.Open(str(p), gdal.GA_ReadOnly)
        except Exception:
            ds = None
        if ds is None:
            continue
        if int(ds.RasterXSize) <= 0 or int(ds.RasterYSize) <= 0:
            continue
        candidates.append(p)
    # Prefer ECW first, then the rest.
    candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".ecw" else 1, str(p).lower()))
    return candidates


def _ensure_overviews(path: Path, levels: List[int]) -> None:
    ovr = path.with_suffix(path.suffix + ".ovr")
    if ovr.exists():
        return
    ds = None
    try:
        ds = gdal.Open(str(path), gdal.GA_Update)
        if ds is None:
            ds = gdal.Open(str(path), gdal.GA_ReadOnly)
        if ds is None:
            return
        ds.BuildOverviews("AVERAGE", levels)
    except Exception:
        return
    finally:
        ds = None


def _prepare_local_basemap_vrt(
    basemaps_dir: Path,
    rasters: Optional[List[Path]] = None,
    cache_key: str = "all",
) -> Optional[Path]:
    rasters = list(rasters) if rasters is not None else _find_local_basemap_rasters(basemaps_dir)
    if not rasters:
        return None
    # Build pyramids on source rasters when possible for faster interactive warps.
    for rp in rasters:
        _ensure_overviews(rp, [2, 4, 8, 16, 32, 64])
    cache_dir = basemaps_dir / ".gcp_picker_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", cache_key).strip("_") or "all"
    vrt_path = cache_dir / f"local_basemap_{key}.vrt"
    src_list = [str(p) for p in rasters]
    try:
        gdal.BuildVRT(str(vrt_path), src_list)
    except Exception:
        return None
    if not vrt_path.is_file():
        return None
    _ensure_overviews(vrt_path, [2, 4, 8, 16, 32, 64])
    return vrt_path


def fetch_local_basemap_for_raster(target: RasterView, basemap_vrt: Path, out_w: int, out_h: int) -> Optional[np.ndarray]:
    if target.gt is None or target.srs is None:
        return None
    if out_w <= 0 or out_h <= 0:
        return None
    try:
        src = gdal.Open(str(basemap_vrt), gdal.GA_ReadOnly)
    except Exception:
        src = None
    if src is None:
        return None

    minx, miny, maxx, maxy = _raster_bounds(target.gt, target.width, target.height)
    try:
        dst = gdal.Warp(
            "",
            src,
            format="MEM",
            dstSRS=target.srs.ExportToWkt(),
            outputBounds=(minx, miny, maxx, maxy),
            width=int(out_w),
            height=int(out_h),
            resampleAlg="bilinear",
            dstAlpha=True,
            multithread=False,
        )
    except Exception:
        return None
    if dst is None:
        return None

    target_alpha = _target_valid_alpha(target, out_w, out_h)
    bands = int(dst.RasterCount)
    if bands >= 4:
        arr = []
        for i in [1, 2, 3]:
            b = dst.GetRasterBand(i)
            a = b.ReadAsArray()
            if a is None:
                return None
            arr.append(_pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0))
        alpha_band = dst.GetRasterBand(4)
        alpha = alpha_band.ReadAsArray()
        if alpha is None:
            return np.dstack(arr)
        alpha = alpha.astype(np.float32, copy=False)
        if float(np.nanmax(alpha)) > 1.0:
            alpha /= 255.0
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha *= target_alpha
        return np.dstack(arr + [alpha])
    if bands >= 3:
        arr = []
        valid = None
        for i in [1, 2, 3]:
            b = dst.GetRasterBand(i)
            a = b.ReadAsArray()
            if a is None:
                return None
            m = _valid_mask(a, b.GetNoDataValue())
            valid = m if valid is None else (valid | m)
            arr.append(_pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0))
        alpha = valid.astype(np.float32) if valid is not None else np.ones_like(arr[0], dtype=np.float32)
        alpha *= target_alpha
        return np.dstack(arr + [alpha])
    if bands >= 1:
        b = dst.GetRasterBand(1)
        a = b.ReadAsArray()
        if a is None:
            return None
        g = _pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0)
        alpha = _valid_mask(a, b.GetNoDataValue()).astype(np.float32)
        alpha *= target_alpha
        return np.dstack([g, g, g, alpha])
    return None


def _open_wmts_source(service_url: str) -> Optional[gdal.Dataset]:
    url = service_url.strip()
    if not url:
        return None

    # Try common WMTS open patterns in descending preference.
    # ArcGIS WMTS usually exposes a World_Imagery layer with default028mm matrix set.
    attempts: List[Tuple[str, Optional[List[str]]]] = [
        ("openex", ["LAYER=World_Imagery", "TILEMATRIXSET=default028mm", "STYLE=default"]),
        ("openex", None),
        ("open", None),
    ]

    for mode, oo in attempts:
        try:
            if mode == "openex":
                ds = gdal.OpenEx(
                    url,
                    gdal.OF_RASTER,
                    allowed_drivers=["WMTS"],
                    open_options=oo,
                )
            else:
                ds = gdal.Open(f"WMTS:{url}", gdal.GA_ReadOnly)
        except Exception:
            ds = None
        if ds is None:
            continue

        # If WMTS root returns only subdatasets, pick a World_Imagery subdataset.
        if int(ds.RasterCount) == 0:
            md = ds.GetMetadata("SUBDATASETS") or {}
            names = [v for k, v in md.items() if k.endswith("_NAME")]
            if names:
                picked = None
                for n in names:
                    if "world_imagery" in n.lower():
                        picked = n
                        break
                if picked is None:
                    picked = names[0]
                try:
                    sub = gdal.Open(picked, gdal.GA_ReadOnly)
                except Exception:
                    sub = None
                if sub is not None and int(sub.RasterCount) >= 1:
                    return sub
            continue

        return ds

    return None


def fetch_esri_basemap_for_raster(
    target: RasterView,
    out_w: int,
    out_h: int,
    service_url: str = DEFAULT_ESRI_WMTS,
) -> Optional[np.ndarray]:
    if target.gt is None or target.srs is None:
        return None
    if out_w <= 0 or out_h <= 0:
        return None

    minx, miny, maxx, maxy = _raster_bounds(target.gt, target.width, target.height)
    try:
        src = _open_wmts_source(service_url)
    except Exception:
        src = None
    if src is None:
        return None

    try:
        dst = gdal.Warp(
            "",
            src,
            format="MEM",
            dstSRS=target.srs.ExportToWkt(),
            outputBounds=(minx, miny, maxx, maxy),
            width=int(out_w),
            height=int(out_h),
            resampleAlg="bilinear",
            dstAlpha=True,
            multithread=False,
        )
    except Exception:
        return None
    if dst is None:
        return None

    target_alpha = _target_valid_alpha(target, out_w, out_h)
    bands = int(dst.RasterCount)
    if bands >= 4:
        arr = []
        for i in [1, 2, 3]:
            b = dst.GetRasterBand(i)
            a = b.ReadAsArray()
            if a is None:
                return None
            arr.append(_pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0))
        alpha_band = dst.GetRasterBand(4)
        alpha = alpha_band.ReadAsArray()
        if alpha is None:
            return np.dstack(arr)
        alpha = alpha.astype(np.float32, copy=False)
        if float(np.nanmax(alpha)) > 1.0:
            alpha /= 255.0
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha *= target_alpha
        return np.dstack(arr + [alpha])

    if bands >= 3:
        arr = []
        valid = None
        for i in [1, 2, 3]:
            b = dst.GetRasterBand(i)
            a = b.ReadAsArray()
            if a is None:
                return None
            m = _valid_mask(a, b.GetNoDataValue())
            valid = m if valid is None else (valid | m)
            arr.append(_pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0))
        alpha = valid.astype(np.float32) if valid is not None else np.ones_like(arr[0], dtype=np.float32)
        alpha *= target_alpha
        return np.dstack(arr + [alpha])

    if bands >= 1:
        b = dst.GetRasterBand(1)
        a = b.ReadAsArray()
        if a is None:
            return None
        g = _pct_stretch(a, b.GetNoDataValue(), 2.0, 98.0)
        alpha = _valid_mask(a, b.GetNoDataValue()).astype(np.float32)
        alpha *= target_alpha
        return np.dstack([g, g, g, alpha])
    return None


@dataclass
class GCPPair:
    pid: int
    lon: float
    lat: float
    h: float
    col1: float
    row1: float
    col2: float
    row2: float


def _load_csv(path: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row:
                continue
            try:
                pid = int(str(row.get("id", "")).strip())
                out[pid] = {
                    "lon": float(row["lon"]),
                    "lat": float(row["lat"]),
                    "h": float(row["h"]),
                    "col": float(row["col"]),
                    "row": float(row["row"]),
                }
            except Exception:
                continue
    return out


def load_pair_points(csv1: Path, csv2: Path) -> List[GCPPair]:
    d1 = _load_csv(csv1)
    d2 = _load_csv(csv2)
    ids = sorted(set(d1.keys()) & set(d2.keys()))
    points: List[GCPPair] = []
    for pid in ids:
        a = d1[pid]
        b = d2[pid]
        points.append(
            GCPPair(
                pid=pid,
                lon=float(a["lon"]),
                lat=float(a["lat"]),
                h=float(a["h"]),
                col1=float(a["col"]),
                row1=float(a["row"]),
                col2=float(b["col"]),
                row2=float(b["row"]),
            )
        )
    return points


def save_pair_points(csv1: Path, csv2: Path, points: List[GCPPair]) -> None:
    csv1.parent.mkdir(parents=True, exist_ok=True)
    header = ["id", "lon", "lat", "h", "col", "row"]
    pts = sorted(points, key=lambda p: p.pid)

    with csv1.open("w", encoding="utf-8", newline="") as f1:
        w1 = csv.DictWriter(f1, fieldnames=header)
        w1.writeheader()
        for p in pts:
            w1.writerow(
                {
                    "id": p.pid,
                    "lon": f"{p.lon:.12f}",
                    "lat": f"{p.lat:.12f}",
                    "h": f"{p.h:.6f}",
                    "col": f"{p.col1:.6f}",
                    "row": f"{p.row1:.6f}",
                }
            )

    with csv2.open("w", encoding="utf-8", newline="") as f2:
        w2 = csv.DictWriter(f2, fieldnames=header)
        w2.writeheader()
        for p in pts:
            w2.writerow(
                {
                    "id": p.pid,
                    "lon": f"{p.lon:.12f}",
                    "lat": f"{p.lat:.12f}",
                    "h": f"{p.h:.6f}",
                    "col": f"{p.col2:.6f}",
                    "row": f"{p.row2:.6f}",
                }
            )


def _csv_has_data_rows(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            # Header
            next(reader, None)
            for row in reader:
                if not row:
                    continue
                if any(str(v).strip() != "" for v in row):
                    return True
    except Exception:
        return False
    return False


def cleanup_empty_pair_csvs(csv1: Path, csv2: Path) -> int:
    removed = 0
    for p in (csv1, csv2):
        if _csv_has_data_rows(p):
            continue
        try:
            if p.exists():
                p.unlink()
                removed += 1
        except Exception:
            continue
    return removed


class PairPicker:
    def __init__(
        self,
        img1: RasterView,
        img2: RasterView,
        ref: RasterView,
        map_view: RasterView,
        dem: RasterView,
        geoid: Optional[RasterView],
        img1_id: str,
        img2_id: str,
        csv1: Path,
        csv2: Path,
        points: List[GCPPair],
        start_id: Optional[int],
        fig_width: float,
        fig_height: float,
        window_width_px: int,
        window_height_px: int,
        dem_geoid_bin: Path,
        ref_display_override: Optional[np.ndarray],
        img1_to_sub16_scale: Tuple[float, float] = (1.0, 1.0),
        img2_to_sub16_scale: Tuple[float, float] = (1.0, 1.0),
    ) -> None:
        self.img1 = img1
        self.img2 = img2
        self.ref = ref
        self.map_view = map_view
        self.dem = dem
        self.geoid = geoid
        self.img1_id = img1_id
        self.img2_id = img2_id
        self.csv1 = csv1
        self.csv2 = csv2
        self.points = sorted(points, key=lambda p: p.pid)
        self.next_id = start_id if start_id is not None else (max((p.pid for p in self.points), default=0) + 1)
        self.ref_display_override = ref_display_override
        self.window_width_px = int(window_width_px)
        self.window_height_px = int(window_height_px)
        self.dem_geoid_bin = Path(dem_geoid_bin)
        self.img1_to_sub16_scale = img1_to_sub16_scale
        self.img2_to_sub16_scale = img2_to_sub16_scale
        self._geoid_tmp_counter = 0
        self._geoid_cache: Dict[Tuple[float, float], float] = {}
        self.geoid_use_dem_geoid = False
        self.precomputed_geoid_ds: Optional[gdal.Dataset] = None
        self.precomputed_geoid_gt: Optional[Tuple[float, float, float, float, float, float]] = None
        self.precomputed_geoid_inv_gt: Optional[Tuple[float, float, float, float, float, float]] = None
        self.precomputed_geoid_ready: bool = False
        self.precomputed_geoid_in_wgs84: bool = False

        if self.map_view.gt is None or self.map_view.inv_gt is None or self.map_view.srs is None:
            raise RuntimeError(f"Map raster must be georeferenced: {self.map_view.path}")
        if self.dem.gt is None or self.dem.inv_gt is None or self.dem.srs is None:
            raise RuntimeError(f"DEM must be georeferenced: {self.dem.path}")
        if self.geoid is not None and (self.geoid.gt is None or self.geoid.inv_gt is None or self.geoid.srs is None):
            raise RuntimeError(f"Geoid raster must be georeferenced: {self.geoid.path}")

        wgs84 = osr.SpatialReference()
        wgs84.ImportFromEPSG(4326)
        self.wgs84 = _axis_traditional(wgs84)
        self.ct_map_to_wgs = _ct(self.map_view.srs, self.wgs84)
        self.ct_wgs_to_map = _ct(self.wgs84, self.map_view.srs)
        self.ct_map_to_dem = _ct(self.map_view.srs, self.dem.srs)
        self.ct_wgs_to_geoid = _ct(self.wgs84, self.geoid.srs) if self.geoid is not None else None
        if self.geoid is not None:
            self.geoid_use_dem_geoid = self._should_use_dem_geoid_for_geoid()
        if self.geoid_use_dem_geoid:
            self.precomputed_geoid_ready = self._prepare_precomputed_geoid_undulation()

        self.step = "img1"  # img1 -> img2 -> map
        self.pending_col1: Optional[float] = None
        self.pending_row1: Optional[float] = None
        self.pending_col2: Optional[float] = None
        self.pending_row2: Optional[float] = None
        self.marker_artists: List[object] = []
        self.pending_marker_artists: List[object] = []
        self.list_artists: List[object] = []
        self.list_hitboxes_img1: List[Tuple[int, float, float]] = []
        self.list_hitboxes_img2: List[Tuple[int, float, float]] = []
        self.list_hitboxes_ref: List[Tuple[int, float, float]] = []
        self.selected_pid: Optional[int] = None
        self.pan_state: Optional[Tuple[object, float, float]] = None
        self.pick_button: int = 3  # right-click for point measurements
        self.measure_enabled: bool = False
        self.linked_views: bool = False
        self._syncing_views: bool = False
        self.last_refresh_t: float = 0.0
        self._refresh_timer = None
        self._refresh_delay_ms = 120
        self.img1_full_ds: Optional[gdal.Dataset] = None
        self.img2_full_ds: Optional[gdal.Dataset] = None
        self.img1_full_scale: Tuple[float, float] = (1.0, 1.0)
        self.img2_full_scale: Tuple[float, float] = (1.0, 1.0)

        # Start with a manageable canvas close to the target window size.
        self.fig = plt.figure(figsize=(max(8.0, self.window_width_px / 100.0), max(5.0, self.window_height_px / 100.0)), facecolor="#005F6B")
        gs = self.fig.add_gridspec(
            2,
            6,
            width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            height_ratios=[1.0, 1.0],
            wspace=0.08,
            hspace=0.22,
        )
        # Top row: Img1 + Reference (same size, side by side).
        self.ax1 = self.fig.add_subplot(gs[0, 0:3])
        self.axr = self.fig.add_subplot(gs[0, 3:6])
        # Bottom row: Img2 left, point lists side-by-side under reference.
        self.ax2 = self.fig.add_subplot(gs[1, 0:3])
        self.ax_list1 = self.fig.add_subplot(gs[1, 3])
        self.ax_list2 = self.fig.add_subplot(gs[1, 4])
        self.ax_listr = self.fig.add_subplot(gs[1, 5])
        # Place measurement toggle next to the reference window.
        pos_r = self.axr.get_position()
        btn_w = max(0.05, pos_r.width * 0.10)
        btn_h = 0.025
        btn_x = min(0.99 - btn_w, pos_r.x1 + 0.005)
        btn_y = max(0.01, pos_r.y1 - btn_h)
        self.ax_measure_btn = self.fig.add_axes([btn_x, btn_y, btn_w, btn_h])
        # Reset views button below measurement toggle.
        rst_h = 0.022
        rst_y = max(0.01, btn_y - rst_h - 0.006)
        self.ax_reset_btn = self.fig.add_axes([btn_x, rst_y, btn_w, rst_h])
        self.status = self.fig.text(0.01, 0.01, "", fontsize=10, family="monospace")
        self.axis_bounds = {
            self.ax1: (self.img1.width, self.img1.height),
            self.ax2: (self.img2.width, self.img2.height),
            self.axr: (self.map_view.width, self.map_view.height),
        }

        self._draw_base()
        self._update_status_now("Ready.")
        if MplButton is None:
            raise RuntimeError("matplotlib Button widget is unavailable.")
        self.measure_button = MplButton(self.ax_measure_btn, "M OFF")
        self.measure_button.color = "#ff5a5a"
        self.measure_button.hovercolor = "#ff3333"
        self.measure_button.label.set_color("black")
        self.measure_button.label.set_fontsize(8)
        self.measure_button.label.set_fontweight("bold")
        self.measure_button.on_clicked(self._on_measure_button_clicked)
        self.reset_button = MplButton(self.ax_reset_btn, "Reset Views")
        self.reset_button.color = "#cfd8dc"
        self.reset_button.hovercolor = "#eceff1"
        self.reset_button.label.set_color("black")
        self.reset_button.label.set_fontsize(7)
        self.reset_button.on_clicked(self._on_reset_views_clicked)
        self._refresh_measure_button()
        self._update_status("Ready.")
        self._redraw_points()

        # Keep image/reference views linked for any limit change (wheel, pan,
        # toolbar zoom box, list navigation, etc.).
        self.cid_xlim1 = self.ax1.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.cid_ylim1 = self.ax1.callbacks.connect("ylim_changed", self._on_limits_changed)
        self.cid_xlim2 = self.ax2.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.cid_ylim2 = self.ax2.callbacks.connect("ylim_changed", self._on_limits_changed)
        self.cid_xlimr = self.axr.callbacks.connect("xlim_changed", self._on_limits_changed)
        self.cid_ylimr = self.axr.callbacks.connect("ylim_changed", self._on_limits_changed)

        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self._on_button_press)
        self.cid_release = self.fig.canvas.mpl_connect("button_release_event", self._on_button_release)
        self.cid_motion = self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.cid_scroll = self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.cid_key = self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _draw_base(self) -> None:
        self.ax1.set_facecolor("black")
        self.ax2.set_facecolor("black")
        self.axr.set_facecolor("black")
        self.im1_artist = self.ax1.imshow(
            self.img1.display,
            cmap="gray",
            extent=[0, self.img1.width, self.img1.height, 0],
            interpolation="nearest",
            aspect="equal",
        )
        self.ax1.set_adjustable("box")
        self.im2_artist = self.ax2.imshow(
            self.img2.display,
            cmap="gray",
            extent=[0, self.img2.width, self.img2.height, 0],
            interpolation="nearest",
            aspect="equal",
        )
        self.ax2.set_adjustable("box")
        ref_disp = self.ref_display_override if self.ref_display_override is not None else self.map_view.display
        ref_alpha = None if self.ref_display_override is not None else self.map_view.display_alpha
        if ref_disp.ndim == 4:
            self.imr_artist = self.axr.imshow(
                ref_disp,
                extent=[0, self.map_view.width, self.map_view.height, 0],
                interpolation="nearest",
                aspect="equal",
            )
        elif ref_disp.ndim == 3:
            self.imr_artist = self.axr.imshow(
                ref_disp,
                extent=[0, self.map_view.width, self.map_view.height, 0],
                interpolation="nearest",
                aspect="equal",
                alpha=ref_alpha,
            )
        else:
            self.imr_artist = self.axr.imshow(
                ref_disp,
                cmap="gray",
                extent=[0, self.map_view.width, self.map_view.height, 0],
                interpolation="nearest",
                aspect="equal",
                alpha=ref_alpha,
            )
        self.axr.set_adjustable("box")

        self.ax1.set_title(
            f"Image 1: {self.img1_id}",
            loc="left",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
        self.ax2.set_title(
            f"Image 2: {self.img2_id}",
            loc="left",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
        self.axr.set_title(
            f"Reference Basemap and DEM [{self._map_crs_label()}]",
            loc="left",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
        self.ax_list1.set_title(
            "Targeted points - Img1",
            loc="left",
            fontsize=9,
            fontweight="bold",
            pad=8,
            color="white",
        )
        self.ax_list2.set_title(
            "Targeted points - Img2",
            loc="left",
            fontsize=9,
            fontweight="bold",
            pad=8,
            color="white",
        )
        self.ax_listr.set_title(
            "Control Points - Ref. Img & DEM",
            loc="left",
            fontsize=9,
            fontweight="bold",
            pad=8,
            color="white",
        )

        for ax, rv in [(self.ax1, self.img1), (self.ax2, self.img2), (self.axr, self.map_view)]:
            # Keep panel boxes fixed while zoom/pan changes only the viewed content.
            # This also preserves geometry (no stretch) by keeping equal pixel axes.
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlim(0, rv.width)
            ax.set_ylim(rv.height, 0)
            ax.set_autoscale_on(False)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(2.0)
                spine.set_color("black")

        for ax in [self.ax_list1, self.ax_list2, self.ax_listr]:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor("#f2f2f2")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.5)
                spine.set_color("black")

        self.fig.suptitle("GCP Picker-v1.0", fontsize=12, fontweight="bold", y=0.995, color="white")
        directives = (
            r"$\bf{Workflow:}$ right-click Img1 -> right-click Img2 -> right-click Reference"
            "\n"
            r"$\bf{Navigation:}$ wheel=zoom | middle-drag=pan | list left-click=navigate | list right-click=delete"
            "\n"
            r"$\bf{Controls:}$ M button or key 'm' toggles measurement | Reset Views resets zoom/pan | "
            "keys: s=save, u=undo, d/delete=remove selected, r=reset, q=save+quit"
        )
        self.fig.text(
            0.02,
            0.967,
            directives,
            ha="left",
            va="top",
            fontsize=8,
            color="black",
            bbox=dict(facecolor="#e6e6e6", edgecolor="black", boxstyle="round,pad=0.25", linewidth=0.8),
        )
        self.fig.text(
            0.99,
            0.012,
            "Panagiotis Fragkos, PhDc\nNTUA/SRSE-GE/Photogrammetry Lab,  2026",
            ha="right",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="white",
        )

    def _update_status(self, msg: str) -> None:
        self.status.set_text(
            f"step={self.step} next_id={self.next_id} "
            f"selected={self.selected_pid if self.selected_pid is not None else '-'} "
            f"pending1={self._fmt_xy(self.pending_col1, self.pending_row1)} "
            f"pending2={self._fmt_xy(self.pending_col2, self.pending_row2)} | {msg}"
        )
        self.fig.canvas.draw_idle()

    def _update_status_now(self, msg: str) -> None:
        self._update_status(msg)
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        except Exception:
            pass

    @staticmethod
    def _fmt_xy(col: Optional[float], row: Optional[float]) -> str:
        if col is None or row is None:
            return "None"
        return f"({col:.1f},{row:.1f})"

    def _clear_markers(self) -> None:
        for a in self.marker_artists:
            try:
                a.remove()
            except Exception:
                pass
        self.marker_artists = []
        self._clear_pending_markers()

    def _clear_pending_markers(self) -> None:
        for a in self.pending_marker_artists:
            try:
                a.remove()
            except Exception:
                pass
        self.pending_marker_artists = []

    def _clear_list_artists(self) -> None:
        for a in self.list_artists:
            try:
                a.remove()
            except Exception:
                pass
        self.list_artists = []
        self.list_hitboxes_img1 = []
        self.list_hitboxes_img2 = []
        self.list_hitboxes_ref = []

    def _map_crs_label(self) -> str:
        srs = self.map_view.srs
        if srs is None:
            return "CRS: unknown"
        s = srs.Clone()
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        try:
            s.AutoIdentifyEPSG()
        except Exception:
            pass
        auth = (
            s.GetAuthorityName(None)
            or s.GetAuthorityName("PROJCS")
            or s.GetAuthorityName("GEOGCS")
            or "EPSG"
        )
        code = (
            s.GetAuthorityCode(None)
            or s.GetAuthorityCode("PROJCS")
            or s.GetAuthorityCode("GEOGCS")
        )
        name = s.GetAttrValue("PROJCS") or s.GetAttrValue("GEOGCS") or "Unknown CRS"
        if code:
            return f"CRS: {auth}:{code} | {name}"
        return f"CRS: {name}"

    def _should_use_dem_geoid_for_geoid(self) -> bool:
        if self.geoid is None:
            return False
        b = self.geoid.ds.GetRasterBand(1)
        dt = gdal.GetDataTypeName(b.DataType).lower()
        sc = b.GetScale()
        off = b.GetOffset()
        if ("int" not in dt) or (sc is not None) or (off is not None):
            return False
        # ASP-shipped EGM96/EGM2008 JP2 grids are packed integer rasters
        # without scale/offset metadata, and need dem_geoid-based decoding.
        try:
            ci = max(0, min(self.geoid.width - 1, self.geoid.width // 2))
            ri = max(0, min(self.geoid.height - 1, self.geoid.height // 2))
            raw = float(b.ReadAsArray(ci, ri, 1, 1)[0, 0])
        except Exception:
            return False
        return abs(raw) > 1000.0

    def _prepare_precomputed_geoid_undulation(self) -> bool:
        if not self.dem_geoid_bin.is_file():
            return False
        try:
            assert self.map_view.gt is not None
            # Build a compact WGS84 grid over the current map extent and run dem_geoid once.
            minx, miny, maxx, maxy = _raster_bounds(self.map_view.gt, self.map_view.width, self.map_view.height)
            corners_map = [
                (minx, miny),
                (minx, maxy),
                (maxx, miny),
                (maxx, maxy),
            ]
            lons: List[float] = []
            lats: List[float] = []
            for x, y in corners_map:
                lon, lat = _tx(self.ct_map_to_wgs, x, y)
                lons.append(float(lon))
                lats.append(float(lat))
            lon_min = min(lons)
            lon_max = max(lons)
            lat_min = min(lats)
            lat_max = max(lats)
            if not (math.isfinite(lon_min) and math.isfinite(lon_max) and math.isfinite(lat_min) and math.isfinite(lat_max)):
                return False
            if (lon_max - lon_min) <= 0.0 or (lat_max - lat_min) <= 0.0:
                return False

            max_side = int(DEFAULT_GEOID_PRECOMP_MAX_SIDE)
            span_lon = lon_max - lon_min
            span_lat = lat_max - lat_min
            if span_lon >= span_lat:
                w = max_side
                h = max(512, int(round(max_side * span_lat / span_lon)))
            else:
                h = max_side
                w = max(512, int(round(max_side * span_lon / span_lat)))
            px_lon = span_lon / float(w)
            px_lat = span_lat / float(h)

            geoid_st = self.geoid.path.stat() if self.geoid is not None else None
            key_src = (
                f"{self.geoid.path if self.geoid is not None else 'none'}:"
                f"{geoid_st.st_size if geoid_st is not None else 0}:"
                f"{geoid_st.st_mtime_ns if geoid_st is not None else 0}:"
                f"{lon_min:.8f}:{lon_max:.8f}:{lat_min:.8f}:{lat_max:.8f}:{w}:{h}"
            ).encode("utf-8")
            key = hashlib.sha1(key_src).hexdigest()[:16]
            cache_dir = Path(tempfile.gettempdir()) / "gcp_picker_geoid_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            und_path = cache_dir / f"geoid_undulation_{key}.tif"
            if not und_path.is_file():
                msl_zero = cache_dir / f"geoid_zero_{key}.tif"
                drv = gdal.GetDriverByName("GTiff")
                in_ds = drv.Create(str(msl_zero), int(w), int(h), 1, gdal.GDT_Float32)
                if in_ds is None:
                    return False
                gt = (float(lon_min), float(px_lon), 0.0, float(lat_max), 0.0, -float(px_lat))
                in_ds.SetGeoTransform(gt)
                s = osr.SpatialReference()
                s.ImportFromEPSG(4326)
                in_ds.SetProjection(s.ExportToWkt())
                b_in = in_ds.GetRasterBand(1)
                b_in.WriteArray(np.zeros((h, w), dtype=np.float32))
                b_in.SetNoDataValue(-9999.0)
                in_ds = None

                ell_base = cache_dir / f"geoid_ellipsoid_{key}.tif"
                subprocess.run(
                    [str(self.dem_geoid_bin), "--reverse-adjustment", str(msl_zero), "-o", str(ell_base)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                ell_adj = Path(str(ell_base) + "-adj.tif")
                if not ell_adj.is_file():
                    return False
                ell_ds = gdal.Open(str(ell_adj), gdal.GA_ReadOnly)
                if ell_ds is None:
                    return False
                if (int(ell_ds.RasterXSize) != int(w)) or (int(ell_ds.RasterYSize) != int(h)):
                    return False
                out_ds = drv.Create(str(und_path), int(w), int(h), 1, gdal.GDT_Float32)
                if out_ds is None:
                    return False
                out_ds.SetGeoTransform(gt)
                out_ds.SetProjection(s.ExportToWkt())
                b_ell = ell_ds.GetRasterBand(1)
                b_out = out_ds.GetRasterBand(1)
                nodata_ell = b_ell.GetNoDataValue()
                nodata_out = -9999.0
                b_out.SetNoDataValue(nodata_out)
                a_ell = b_ell.ReadAsArray().astype(np.float32)
                out = np.full((h, w), nodata_out, dtype=np.float32)
                valid = np.isfinite(a_ell)
                if nodata_ell is not None:
                    valid &= (a_ell != float(nodata_ell))
                # Input was H_msl = 0, so output ellipsoid grid equals geoid undulation N.
                out[valid] = a_ell[valid]
                b_out.WriteArray(out)
                b_out.FlushCache()
                out_ds = None
                ell_ds = None
            ds = gdal.Open(str(und_path), gdal.GA_ReadOnly)
            if ds is None:
                return False
            gt_raw = ds.GetGeoTransform(can_return_null=True)
            if gt_raw is None:
                return False
            self.precomputed_geoid_ds = ds
            self.precomputed_geoid_gt = tuple(gt_raw)
            self.precomputed_geoid_inv_gt = _inv_gt(self.precomputed_geoid_gt)
            self.precomputed_geoid_in_wgs84 = True
            return True
        except Exception:
            return False

    def _geoid_undulation_via_dem_geoid(self, lon: float, lat: float) -> Optional[float]:
        key = (round(lon, 7), round(lat, 7))
        if key in self._geoid_cache:
            return self._geoid_cache[key]
        if not self.dem_geoid_bin.is_file():
            return None

        self._geoid_tmp_counter += 1
        base = Path(tempfile.gettempdir()) / f"gcp_geoid_{os.getpid()}_{self._geoid_tmp_counter}"
        inp = base.with_suffix(".tif")
        out = base.with_name(base.name + "_ell.tif")

        drv = gdal.GetDriverByName("GTiff")
        ds = drv.Create(str(inp), 2, 2, 1, gdal.GDT_Float32)
        if ds is None:
            return None
        # Tiny WGS84 patch around click point; input 0 m orthometric -> output = geoid undulation.
        gt = (lon - 0.0001, 0.0001, 0.0, lat + 0.0001, 0.0, -0.0001)
        ds.SetGeoTransform(gt)
        s = osr.SpatialReference()
        s.ImportFromEPSG(4326)
        ds.SetProjection(s.ExportToWkt())
        b = ds.GetRasterBand(1)
        b.WriteArray(np.zeros((2, 2), dtype=np.float32))
        ds = None

        try:
            subprocess.run(
                [str(self.dem_geoid_bin), "--reverse-adjustment", str(inp), "-o", str(out)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            adj = gdal.Open(str(out) + "-adj.tif", gdal.GA_ReadOnly)
            if adj is None:
                return None
            ab = adj.GetRasterBand(1)
            arr = ab.ReadAsArray().astype(np.float64)
            vals = arr[np.isfinite(arr)]
            if vals.size == 0:
                return None
            n = float(vals.mean())
            self._geoid_cache[key] = n
            return n
        except Exception:
            return None
        finally:
            # Best-effort cleanup.
            for p in [inp, out.with_name(out.name + "-adj.tif"), out.with_name(out.name + "-adj.tif.aux.xml")]:
                try:
                    if p.exists():
                        p.unlink()
                except Exception:
                    pass
            try:
                for p in Path(tempfile.gettempdir()).glob(f"{out.name}-log-dem_geoid-*.txt"):
                    p.unlink(missing_ok=True)
            except Exception:
                pass

    def _reset_all_views(self) -> None:
        self.ax1.set_xlim(0, self.img1.width)
        self.ax1.set_ylim(self.img1.height, 0)
        self.ax2.set_xlim(0, self.img2.width)
        self.ax2.set_ylim(self.img2.height, 0)
        self.axr.set_xlim(0, self.map_view.width)
        self.axr.set_ylim(self.map_view.height, 0)
        self.fig.canvas.draw_idle()

    def _on_reset_views_clicked(self, _event) -> None:
        self._reset_all_views()
        self._schedule_refresh_images(delay_ms=40)
        self._update_status("Views reset to full extent.")

    def _refresh_measure_button(self) -> None:
        if getattr(self, "measure_button", None) is None:
            return
        if self.measure_enabled:
            self.measure_button.label.set_text("M ON")
            self.measure_button.color = "#00ff55"
            self.measure_button.hovercolor = "#00dd44"
            self.ax_measure_btn.set_facecolor("#00ff55")
        else:
            self.measure_button.label.set_text("M OFF")
            self.measure_button.color = "#ff5a5a"
            self.measure_button.hovercolor = "#ff3333"
            self.ax_measure_btn.set_facecolor("#ff5a5a")
        self.fig.canvas.draw_idle()

    def _set_measure_enabled(self, enabled: bool, *, reset_pending: bool = False) -> None:
        self.measure_enabled = bool(enabled)
        if reset_pending:
            self.pending_col1 = None
            self.pending_row1 = None
            self.pending_col2 = None
            self.pending_row2 = None
            self.step = "img1"
            self._redraw_points()
        self._refresh_measure_button()

    def _on_measure_button_clicked(self, _event) -> None:
        self._set_measure_enabled(not self.measure_enabled, reset_pending=not self.measure_enabled)
        state = "ON" if self.measure_enabled else "OFF"
        self._update_status(f"Measurement mode {state}.")

    def _get_point_by_pid(self, pid: int) -> Optional[GCPPair]:
        for p in self.points:
            if p.pid == pid:
                return p
        return None

    def _center_axis_on(self, ax, x: float, y: float) -> None:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        span_x = abs(x1 - x0)
        span_y = abs(y1 - y0)
        nx0 = x - 0.5 * span_x
        nx1 = x + 0.5 * span_x
        ny0 = y - 0.5 * span_y
        ny1 = y + 0.5 * span_y
        (nx0, nx1), (ny0, ny1) = self._clamp_view(ax, (nx0, nx1), (ny0, ny1))
        ax.set_xlim(nx0, nx1)
        ax.set_ylim(ny0, ny1)

    def _sub16_to_display_img1(self, col: float, row: float) -> Tuple[float, float]:
        sx, sy = self.img1_to_sub16_scale
        sx = sx if sx > 0 else 1.0
        sy = sy if sy > 0 else 1.0
        return float(col) / sx, float(row) / sy

    def _sub16_to_display_img2(self, col: float, row: float) -> Tuple[float, float]:
        sx, sy = self.img2_to_sub16_scale
        sx = sx if sx > 0 else 1.0
        sy = sy if sy > 0 else 1.0
        return float(col) / sx, float(row) / sy

    def _display_to_sub16_img1(self, col: float, row: float) -> Tuple[float, float]:
        sx, sy = self.img1_to_sub16_scale
        sx = sx if sx > 0 else 1.0
        sy = sy if sy > 0 else 1.0
        return float(col) * sx, float(row) * sy

    def _display_to_sub16_img2(self, col: float, row: float) -> Tuple[float, float]:
        sx, sy = self.img2_to_sub16_scale
        sx = sx if sx > 0 else 1.0
        sy = sy if sy > 0 else 1.0
        return float(col) * sx, float(row) * sy

    def _navigate_to_point(self, pid: int, from_img: str) -> None:
        p = self._get_point_by_pid(pid)
        if p is None:
            return
        c1, r1 = self._sub16_to_display_img1(p.col1, p.row1)
        c2, r2 = self._sub16_to_display_img2(p.col2, p.row2)
        self._center_axis_on(self.ax1, c1, r1)
        self._center_axis_on(self.ax2, c2, r2)
        rx, ry = self._ref_pixel_from_lonlat(p.lon, p.lat)
        self._center_axis_on(self.axr, rx, ry)
        self._schedule_refresh_images(delay_ms=40)
        self.fig.canvas.draw_idle()
        self._update_status(f"Navigated to point {from_img}.{pid}")

    def _redraw_point_lists(self) -> None:
        self._clear_list_artists()

        def draw_list(ax, which: str) -> None:
            if which == "im1":
                hitboxes = self.list_hitboxes_img1
            elif which == "im2":
                hitboxes = self.list_hitboxes_img2
            else:
                hitboxes = self.list_hitboxes_ref
            y = 0.96
            dy = 0.055
            hdr = ax.text(
                0.03,
                y,
                "Left Click: select/navigate\nRight Click: delete",
                color="#333333",
                fontsize=8,
                va="top",
                ha="left",
                transform=ax.transAxes,
            )
            self.list_artists.append(hdr)
            y -= 0.11
            if not self.points:
                t = ax.text(0.03, y, "(no points)", color="#666666", fontsize=9, va="top", ha="left", transform=ax.transAxes)
                self.list_artists.append(t)
                return
            for p in self.points:
                if y < 0.03:
                    t = ax.text(0.03, y, "...", color="#666666", fontsize=9, va="top", ha="left", transform=ax.transAxes)
                    self.list_artists.append(t)
                    break
                if which == "im1":
                    label = f"im1.{p.pid} ({p.col1:.1f}, {p.row1:.1f})"
                elif which == "im2":
                    label = f"im2.{p.pid} ({p.col2:.1f}, {p.row2:.1f})"
                else:
                    x_ref, y_ref = _tx(self.ct_wgs_to_map, p.lon, p.lat)
                    label = f"ref.{p.pid} (X={x_ref:.1f}, Y={y_ref:.1f}, h={p.h:.2f})"
                is_sel = self.selected_pid == p.pid
                txt = ax.text(
                    0.03,
                    y,
                    label,
                    color="red",
                    fontsize=9,
                    va="top",
                    ha="left",
                    transform=ax.transAxes,
                    bbox=dict(facecolor="#ffe6e6", edgecolor="red", boxstyle="round,pad=0.15", alpha=0.7) if is_sel else None,
                )
                self.list_artists.append(txt)
                y_top = y
                y_bottom = y - dy
                hitboxes.append((p.pid, y_top, y_bottom))
                y -= dy

        draw_list(self.ax_list1, "im1")
        draw_list(self.ax_list2, "im2")
        draw_list(self.ax_listr, "ref")

    def _redraw_points(self) -> None:
        self._clear_markers()
        for p in self.points:
            c1, r1 = self._sub16_to_display_img1(p.col1, p.row1)
            c2, r2 = self._sub16_to_display_img2(p.col2, p.row2)
            m1, = self.ax1.plot(c1, r1, "rx", ms=8, mew=1.8)
            t1 = self.ax1.text(c1 + 14, r1 + 14, f"im1.{p.pid}", color="red", fontsize=8)
            m2, = self.ax2.plot(c2, r2, "rx", ms=8, mew=1.8)
            t2 = self.ax2.text(c2 + 14, r2 + 14, f"im2.{p.pid}", color="red", fontsize=8)
            rx, ry = self._ref_pixel_from_lonlat(p.lon, p.lat)
            mr, = self.axr.plot(rx, ry, "rx", ms=8, mew=1.8)
            tr = self.axr.text(rx + 14, ry + 14, str(p.pid), color="red", fontsize=8, clip_on=True)
            tr.set_clip_path(self.axr.patch)
            self.marker_artists.extend([m1, t1, m2, t2, mr, tr])

        self._draw_pending_markers(redraw=False)
        self._redraw_point_lists()
        self.fig.canvas.draw_idle()

    def _draw_pending_markers(self, redraw: bool = True) -> None:
        self._clear_pending_markers()
        if self.pending_col1 is not None and self.pending_row1 is not None:
            p1, = self.ax1.plot(self.pending_col1, self.pending_row1, "bx", ms=9, mew=2)
            self.pending_marker_artists.append(p1)
        if self.pending_col2 is not None and self.pending_row2 is not None:
            p2, = self.ax2.plot(self.pending_col2, self.pending_row2, "bx", ms=9, mew=2)
            self.pending_marker_artists.append(p2)
        if redraw:
            self.fig.canvas.draw_idle()

    def _ref_pixel_from_lonlat(self, lon: float, lat: float) -> Tuple[float, float]:
        assert self.map_view.gt is not None
        assert self.map_view.inv_gt is not None
        x_ref, y_ref = _tx(self.ct_wgs_to_map, lon, lat)
        return _world_to_pixel(self.map_view.inv_gt, x_ref, y_ref)

    def _clamp_view(
        self,
        ax,
        xlim: Tuple[float, float],
        ylim: Tuple[float, float],
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        w, h = self.axis_bounds[ax]

        # Keep x increasing to the right.
        x0, x1 = sorted((float(xlim[0]), float(xlim[1])))
        span_x = x1 - x0
        if span_x > w:
            x0, x1 = 0.0, float(w)
        else:
            if x0 < 0:
                x0, x1 = 0.0, span_x
            if x1 > w:
                x1, x0 = float(w), float(w) - span_x

        # Always keep north-up display convention for these image windows:
        # y decreases upward in screen space, so axis limits are (high, low).
        y0, y1 = float(ylim[0]), float(ylim[1])
        low, high = sorted((y0, y1))
        span_y = high - low
        if span_y > h:
            low, high = 0.0, float(h)
        else:
            if low < 0:
                low, high = 0.0, span_y
            if high > h:
                high, low = float(h), float(h) - span_y
        y_out = (high, low)
        return (x0, x1), y_out

    def _viewport_norm(self, ax) -> Tuple[float, float, float, float]:
        """Viewport as normalized [0,1] box in image coordinates (x0,x1,y0,y1)."""
        w, h = self.axis_bounds[ax]
        x0, x1 = sorted((float(ax.get_xlim()[0]), float(ax.get_xlim()[1])))
        y0, y1 = float(ax.get_ylim()[0]), float(ax.get_ylim()[1])
        y_low, y_high = sorted((y0, y1))
        return (
            max(0.0, min(1.0, x0 / float(w))),
            max(0.0, min(1.0, x1 / float(w))),
            max(0.0, min(1.0, y_low / float(h))),
            max(0.0, min(1.0, y_high / float(h))),
        )

    def _axis_window_and_outsize(self, ax, rv: RasterView) -> Tuple[int, int, int, int, int, int]:
        x0, x1 = sorted((float(ax.get_xlim()[0]), float(ax.get_xlim()[1])))
        y0, y1 = float(ax.get_ylim()[0]), float(ax.get_ylim()[1])
        y_low, y_high = sorted((y0, y1))

        c0 = max(0, min(rv.width - 1, int(math.floor(x0))))
        c1 = max(c0 + 1, min(rv.width, int(math.ceil(x1))))
        r0 = max(0, min(rv.height - 1, int(math.floor(y_low))))
        r1 = max(r0 + 1, min(rv.height, int(math.ceil(y_high))))
        win_w = max(1, c1 - c0)
        win_h = max(1, r1 - r0)

        bbox = ax.get_window_extent()
        panel_w = max(256, int(round(float(bbox.width))))
        panel_h = max(256, int(round(float(bbox.height))))
        out_w = min(max(384, int(panel_w * 1.3)), 1600, win_w)
        out_h = min(max(384, int(panel_h * 1.3)), 1600, win_h)
        return c0, r0, win_w, win_h, out_w, out_h

    def _open_fullres_for_sub16(self, rv: RasterView) -> Tuple[Optional[gdal.Dataset], Tuple[float, float]]:
        full_path = guess_fullres_from_sub16_path(rv.path)
        if full_path is None:
            return None, (1.0, 1.0)
        ds = gdal.Open(str(full_path), gdal.GA_ReadOnly)
        if ds is None:
            return None, (1.0, 1.0)
        fw, fh = int(ds.RasterXSize), int(ds.RasterYSize)
        if fw <= rv.width or fh <= rv.height:
            return None, (1.0, 1.0)
        sx = float(fw) / float(rv.width)
        sy = float(fh) / float(rv.height)
        # Require meaningful upsampling.
        if sx < 1.2 or sy < 1.2:
            return None, (1.0, 1.0)
        self._ensure_overviews(full_path)
        # Reopen after overview build to ensure fresh handles.
        ds = gdal.Open(str(full_path), gdal.GA_ReadOnly)
        if ds is None:
            return None, (1.0, 1.0)
        return ds, (sx, sy)

    def _ensure_overviews(self, raster_path: Path) -> None:
        try:
            ds = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
            if ds is None:
                return
            b = ds.GetRasterBand(1)
            if b is None:
                return
            if int(b.GetOverviewCount()) > 0:
                return
            ds = None
            _log_info(f"Building external .ovr pyramids for {raster_path.name} (first run only)...")
            cmd = [
                "gdaladdo",
                "-ro",  # force external overview file (.ovr)
                "-r",
                "average",
                "--config",
                "COMPRESS_OVERVIEW",
                "DEFLATE",
                "--config",
                "BIGTIFF_OVERVIEW",
                "IF_SAFER",
                "--config",
                "GDAL_NUM_THREADS",
                "ALL_CPUS",
                str(raster_path),
                "2",
                "4",
                "8",
                "16",
                "32",
                "64",
                "128",
            ]
            cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if cp.returncode != 0:
                _log_warn(f"gdaladdo failed for {raster_path.name}: {cp.stderr.strip() or cp.stdout.strip()}")
                return
            ovr = Path(str(raster_path) + ".ovr")
            if ovr.is_file():
                _log_ok(f"External overview build complete: {ovr.name}")
            else:
                _log_warn(f"Overview command finished but .ovr not found for {raster_path.name}.")
        except Exception as exc:
            _log_warn(f"Overview build failed for {raster_path.name}: {exc}")

    def _read_window_display_from_ds(
        self,
        ds: gdal.Dataset,
        c0: int,
        r0: int,
        win_w: int,
        win_h: int,
        out_w: int,
        out_h: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        band_count = int(ds.RasterCount)
        if band_count >= 3:
            chans: List[np.ndarray] = []
            valid = np.zeros((out_h, out_w), dtype=bool)
            for i in [1, 2, 3]:
                b = ds.GetRasterBand(i)
                a = b.ReadAsArray(c0, r0, win_w, win_h, out_w, out_h)
                if a is None:
                    raise RuntimeError("Failed reading raster window.")
                nod = b.GetNoDataValue()
                valid |= _valid_mask(a, nod)
                chans.append(_pct_stretch(a, nod, 2.0, 98.0))
            return np.dstack(chans), valid.astype(np.float32)
        b = ds.GetRasterBand(1)
        a = b.ReadAsArray(c0, r0, win_w, win_h, out_w, out_h)
        if a is None:
            raise RuntimeError("Failed reading raster window.")
        nod = b.GetNoDataValue()
        return _pct_stretch(a, nod, 2.0, 98.0), _valid_mask(a, nod).astype(np.float32)

    def _refresh_axis_image(self, ax, rv: RasterView, artist, *, force: bool = False) -> None:
        # Keep a static image surface for stable wheel zoom/pan behavior.
        return

    def _refresh_visible_images(self, *, force: bool = False) -> None:
        return

    def _schedule_refresh_images(self, *, delay_ms: Optional[int] = None) -> None:
        return

    def _apply_viewport_norm(self, ax, vp: Tuple[float, float, float, float]) -> None:
        w, h = self.axis_bounds[ax]
        nx0, nx1, ny0, ny1 = vp
        tx0, tx1 = nx0 * float(w), nx1 * float(w)
        ty_low, ty_high = ny0 * float(h), ny1 * float(h)
        (tx0, tx1), (ty0, ty1) = self._clamp_view(ax, (tx0, tx1), (ty_high, ty_low))
        ax.set_xlim(tx0, tx1)
        ax.set_ylim(ty0, ty1)

    def _sync_linked_views(self, src_ax) -> None:
        if not self.linked_views:
            return
        if src_ax not in self.axis_bounds:
            return
        vp = self._viewport_norm(src_ax)
        for ax in (self.ax1, self.ax2, self.axr):
            if ax is src_ax:
                continue
            self._apply_viewport_norm(ax, vp)

    def _on_limits_changed(self, changed_ax) -> None:
        if not self.linked_views:
            return
        if changed_ax not in self.axis_bounds:
            return
        if self._syncing_views:
            return
        self._syncing_views = True
        try:
            self._sync_linked_views(changed_ax)
        finally:
            self._syncing_views = False
        # Do not refresh imagery here; this callback can fire many times per action.
        # Refresh explicitly on wheel zoom and pan end.

    def _on_scroll(self, event) -> None:
        if event.inaxes not in self.axis_bounds:
            return
        if event.xdata is None or event.ydata is None:
            return
        ax = event.inaxes
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()

        # Robust zoom direction handling across backends/devices.
        # Prefer numeric step when available; ignore horizontal/unknown scroll events.
        step = getattr(event, "step", None)
        direction: Optional[int] = None
        try:
            if step is not None:
                s = float(step)
                if s > 0:
                    direction = +1
                elif s < 0:
                    direction = -1
        except Exception:
            direction = None

        if direction is None:
            b = str(getattr(event, "button", "")).lower()
            if b in ("up", "4"):
                direction = +1
            elif b in ("down", "5"):
                direction = -1
            else:
                # Ignore horizontal or unsupported wheel events (often 'left'/'right').
                return

        scale = (1.0 / 1.2) if direction > 0 else 1.2
        nx0 = event.xdata + (x0 - event.xdata) * scale
        nx1 = event.xdata + (x1 - event.xdata) * scale
        ny0 = event.ydata + (y0 - event.ydata) * scale
        ny1 = event.ydata + (y1 - event.ydata) * scale
        (nx0, nx1), (ny0, ny1) = self._clamp_view(ax, (nx0, nx1), (ny0, ny1))
        self._syncing_views = True
        try:
            ax.set_xlim(nx0, nx1)
            ax.set_ylim(ny0, ny1)
            if self.linked_views:
                self._sync_linked_views(ax)
        finally:
            self._syncing_views = False
        self._schedule_refresh_images(delay_ms=80)
        self.fig.canvas.draw_idle()

    @staticmethod
    def _is_right_button(btn) -> bool:
        if btn == 3:
            return True
        s = str(btn).upper()
        return ("RIGHT" in s) or s.endswith(".3")

    @staticmethod
    def _is_middle_button(btn) -> bool:
        if btn == 2:
            return True
        s = str(btn).upper()
        return ("MIDDLE" in s) or ("WHEEL" in s) or s.endswith(".2")

    @staticmethod
    def _is_left_button(btn) -> bool:
        if btn == 1:
            return True
        s = str(btn).upper()
        return ("LEFT" in s) or s.endswith(".1")

    def _on_button_press(self, event) -> None:
        if event.inaxes is None:
            return
        if event.inaxes in (self.ax_list1, self.ax_list2, self.ax_listr):
            self._handle_list_click(event)
            return
        if event.inaxes not in self.axis_bounds:
            return
        # Middle button drag pan
        if self._is_middle_button(event.button) and event.xdata is not None and event.ydata is not None:
            self.pan_state = (event.inaxes, float(event.xdata), float(event.ydata))
            return
        # Accept right-click (preferred) and left-click (fallback for backend/button mapping issues).
        if not (self._is_right_button(event.button) or self._is_left_button(event.button)):
            return
        if not self.measure_enabled:
            self._update_status("Measurement mode is OFF. Click M button to enable.")
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        col = float(event.xdata)
        row = float(event.ydata)

        if self.step == "img1":
            if event.inaxes != self.ax1:
                self._update_status("Click on Image 1 panel.")
                return
            self.pending_col1, self.pending_row1 = col, row
            self.step = "img2"
            self._draw_pending_markers()
            self._update_status("Image 1 point captured. Click corresponding point on Image 2.")
            return

        if self.step == "img2":
            if event.inaxes != self.ax2:
                self._update_status("Click on Image 2 panel.")
                return
            self.pending_col2, self.pending_row2 = col, row
            self.step = "map"
            self._draw_pending_markers()
            self._update_status("Image 2 point captured. Click corresponding point on Reference panel.")
            return

        if self.step == "map":
            if event.inaxes != self.axr:
                self._update_status("Click on Reference panel.")
                return
            self._finalize_point(col, row)
            return

    def _toolbar_mode_active(self) -> bool:
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is None:
            try:
                mgr = plt.get_current_fig_manager()
                tb = getattr(mgr, "toolbar", None)
            except Exception:
                tb = None
        mode = getattr(tb, "mode", "") if tb is not None else ""
        m = str(mode).strip().lower()
        # Block picks only when interactive nav tools are explicitly active.
        return ("zoom" in m) or ("pan" in m)

    def _handle_list_click(self, event) -> None:
        if event.inaxes not in (self.ax_list1, self.ax_list2, self.ax_listr):
            return
        if event.inaxes == self.ax_list1:
            entries = self.list_hitboxes_img1
            source = "im1"
        elif event.inaxes == self.ax_list2:
            entries = self.list_hitboxes_img2
            source = "im2"
        else:
            entries = self.list_hitboxes_ref
            source = "ref"
        if event.ydata is None:
            return
        yv = float(event.ydata)
        picked_pid: Optional[int] = None
        for pid, y_top, y_bottom in entries:
            if y_bottom <= yv <= y_top:
                picked_pid = pid
                break
        if picked_pid is None:
            return
        self.selected_pid = picked_pid
        self._redraw_points()
        if self._is_right_button(event.button):
            self.points = [p for p in self.points if p.pid != picked_pid]
            self.selected_pid = None
            self._redraw_points()
            self._update_status(f"Deleted point {source}.{picked_pid}")
            return
        # Left click selects and navigates; double-click also works.
        if self._is_left_button(event.button):
            self._navigate_to_point(picked_pid, source)
            return
        self._update_status(f"Selected point {source}.{picked_pid}")

    def _on_button_release(self, event) -> None:
        if self._is_middle_button(event.button):
            self.pan_state = None
            self._schedule_refresh_images(delay_ms=40)

    def _on_motion(self, event) -> None:
        if self.pan_state is None:
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        ax0, last_x, last_y = self.pan_state
        if event.inaxes != ax0:
            return
        dx = float(event.xdata) - last_x
        dy = float(event.ydata) - last_y
        x0, x1 = ax0.get_xlim()
        y0, y1 = ax0.get_ylim()
        nx0, nx1 = x0 - dx, x1 - dx
        ny0, ny1 = y0 - dy, y1 - dy
        (nx0, nx1), (ny0, ny1) = self._clamp_view(ax0, (nx0, nx1), (ny0, ny1))
        self._syncing_views = True
        try:
            ax0.set_xlim(nx0, nx1)
            ax0.set_ylim(ny0, ny1)
            if self.linked_views:
                self._sync_linked_views(ax0)
        finally:
            self._syncing_views = False
        self.pan_state = (ax0, float(event.xdata), float(event.ydata))
        self.fig.canvas.draw_idle()

    def _finalize_point(self, ref_col: float, ref_row: float) -> None:
        assert self.pending_col1 is not None and self.pending_row1 is not None
        assert self.pending_col2 is not None and self.pending_row2 is not None
        assert self.map_view.gt is not None and self.map_view.inv_gt is not None
        assert self.dem.gt is not None and self.dem.inv_gt is not None

        # Map pixel -> map world -> WGS84 lon/lat
        x_ref, y_ref = _pixel_to_world(self.map_view.gt, ref_col, ref_row)
        lon, lat = _tx(self.ct_map_to_wgs, x_ref, y_ref)

        # DEM sample in DEM CRS
        x_dem, y_dem = _tx(self.ct_map_to_dem, x_ref, y_ref)
        h_msl = sample_raster_nearest(self.dem.ds, self.dem.gt, self.dem.inv_gt, x_dem, y_dem)
        if h_msl is None:
            self._update_status("DEM sample failed at selected map point; pick another map point.")
            return

        n_geoid = 0.0
        if self.geoid is not None:
            if self.geoid_use_dem_geoid:
                if (
                    self.precomputed_geoid_ds is not None
                    and self.precomputed_geoid_gt is not None
                    and self.precomputed_geoid_inv_gt is not None
                ):
                    sx = float(lon) if self.precomputed_geoid_in_wgs84 else float(x_dem)
                    sy = float(lat) if self.precomputed_geoid_in_wgs84 else float(y_dem)
                    v = sample_raster_nearest(
                        self.precomputed_geoid_ds,
                        self.precomputed_geoid_gt,
                        self.precomputed_geoid_inv_gt,
                        sx,
                        sy,
                    )
                    if v is None:
                        # Edge/no-data fallback: query local undulation directly via dem_geoid.
                        v = self._geoid_undulation_via_dem_geoid(lon, lat)
                else:
                    v = self._geoid_undulation_via_dem_geoid(lon, lat)
            else:
                assert self.geoid.gt is not None and self.geoid.inv_gt is not None and self.ct_wgs_to_geoid is not None
                x_g, y_g = _tx(self.ct_wgs_to_geoid, lon, lat)
                v = sample_raster_nearest(self.geoid.ds, self.geoid.gt, self.geoid.inv_gt, x_g, y_g)
            if v is None:
                self._update_status(
                    "Geoid sample failed at selected map point. Check geoid/dem_geoid paths or click a different map point."
                )
                return
            n_geoid = float(v)

        h_ell = float(h_msl + n_geoid)
        col1_sub16, row1_sub16 = self._display_to_sub16_img1(self.pending_col1, self.pending_row1)
        col2_sub16, row2_sub16 = self._display_to_sub16_img2(self.pending_col2, self.pending_row2)
        p = GCPPair(
            pid=int(self.next_id),
            lon=float(lon),
            lat=float(lat),
            h=float(h_ell),
            col1=float(col1_sub16),
            row1=float(row1_sub16),
            col2=float(col2_sub16),
            row2=float(row2_sub16),
        )
        self.points.append(p)
        self.points.sort(key=lambda q: q.pid)
        self.selected_pid = p.pid
        self.next_id += 1

        self.pending_col1 = None
        self.pending_row1 = None
        self.pending_col2 = None
        self.pending_row2 = None
        self.step = "img1"
        self._set_measure_enabled(False, reset_pending=False)
        self._redraw_points()
        self._update_status(
            f"Saved ID {p.pid}: lon={p.lon:.6f}, lat={p.lat:.6f}, H_msl={h_msl:.3f}, N={n_geoid:.3f}, h_ell={p.h:.3f} | Measurement OFF"
        )

    def _on_key(self, event) -> None:
        if event.key is None:
            return
        key = str(event.key).lower()
        if key == "m":
            self._set_measure_enabled(not self.measure_enabled, reset_pending=not self.measure_enabled)
            state = "ON" if self.measure_enabled else "OFF"
            self._update_status(f"Measurement mode {state}.")
            return
        if key == "s":
            save_pair_points(self.csv1, self.csv2, self.points)
            self._update_status(f"Saved {len(self.points)} points to {self.csv1.name} and {self.csv2.name}.")
            return
        if key == "u":
            if self.points:
                removed = self.points.pop()
                self.next_id = min(self.next_id, removed.pid)
                if self.selected_pid == removed.pid:
                    self.selected_pid = None
                self._redraw_points()
                self._update_status(f"Removed last point ID {removed.pid}.")
            else:
                self._update_status("No points to undo.")
            return
        if key in ("d", "delete", "backspace"):
            if self.selected_pid is None:
                self._update_status("No selected point to delete. Select from list first.")
                return
            pid = self.selected_pid
            self.points = [p for p in self.points if p.pid != pid]
            self.selected_pid = None
            self._redraw_points()
            self._update_status(f"Deleted selected point {pid}.")
            return
        if key == "r":
            self.pending_col1 = None
            self.pending_row1 = None
            self.pending_col2 = None
            self.pending_row2 = None
            self.step = "img1"
            self._draw_pending_markers()
            self._update_status("Reset current in-progress point.")
            return
        if key == "q":
            save_pair_points(self.csv1, self.csv2, self.points)
            self._update_status("Saved and closing.")
            plt.close(self.fig)
            return

    def run(self) -> None:
        try:
            mgr = plt.get_current_fig_manager()
            win = getattr(mgr, "window", None)
            w = max(640, int(self.window_width_px))
            h = max(360, int(self.window_height_px))

            # Clamp to screen bounds (handles DPI/scale and prevents oversized windows).
            def clamp_to_screen(sw: int, sh: int) -> Tuple[int, int]:
                cw = max(640, min(w, int(sw * 0.90)))
                ch = max(360, min(h, int(sh * 0.90)))
                return cw, ch

            if win is not None:
                if hasattr(win, "setFixedSize"):
                    try:
                        scr = win.screen()
                        if scr is not None and hasattr(scr, "availableGeometry"):
                            ag = scr.availableGeometry()
                            w, h = clamp_to_screen(int(ag.width()), int(ag.height()))
                    except Exception:
                        pass
                    # Keep figure canvas in sync with final window size.
                    dpi = float(self.fig.get_dpi() or 100.0)
                    self.fig.set_size_inches(float(w) / dpi, float(h) / dpi, forward=True)
                    win.setFixedSize(w, h)
                    # Center on screen (Qt backends).
                    if hasattr(win, "frameGeometry") and hasattr(win, "screen"):
                        try:
                            fg = win.frameGeometry()
                            scr = win.screen()
                            if scr is not None and hasattr(scr, "availableGeometry"):
                                fg.moveCenter(scr.availableGeometry().center())
                                win.move(fg.topLeft())
                        except Exception:
                            pass
                elif hasattr(win, "resize"):
                    if hasattr(win, "winfo_screenwidth") and hasattr(win, "winfo_screenheight"):
                        try:
                            sw = int(win.winfo_screenwidth())
                            sh = int(win.winfo_screenheight())
                            w, h = clamp_to_screen(sw, sh)
                        except Exception:
                            pass
                    dpi = float(self.fig.get_dpi() or 100.0)
                    self.fig.set_size_inches(float(w) / dpi, float(h) / dpi, forward=True)
                    win.resize(w, h)
                    if hasattr(win, "setMinimumSize"):
                        win.setMinimumSize(w, h)
                    if hasattr(win, "setMaximumSize"):
                        win.setMaximumSize(w, h)
                    # Center on screen (Tk-like backends).
                    if hasattr(win, "winfo_screenwidth") and hasattr(win, "winfo_screenheight") and hasattr(win, "geometry"):
                        try:
                            sw = int(win.winfo_screenwidth())
                            sh = int(win.winfo_screenheight())
                            x = max(0, (sw - w) // 2)
                            y = max(0, (sh - h) // 2)
                            win.geometry(f"{w}x{h}+{x}+{y}")
                        except Exception:
                            pass
            elif hasattr(mgr, "resize"):
                dpi = float(self.fig.get_dpi() or 100.0)
                self.fig.set_size_inches(float(w) / dpi, float(h) / dpi, forward=True)
                mgr.resize(w, h)
        except Exception:
            pass
        plt.show()


def infer_image_id(path: Path) -> str:
    stem = path.stem
    for suf in ["_mosaic_sub16", "_mosaic_sub8", "_mosaic", "_sub16", "_tile"]:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return stem


def _split_pair_name(name: str) -> Optional[tuple[str, str]]:
    parts = name.split("_")
    if len(parts) != 2:
        return None
    a, b = parts[0].strip(), parts[1].strip()
    if not a or not b:
        return None
    return a, b


def _parse_image_key(image_id: str) -> Optional[Tuple[str, str, int]]:
    m = re.match(r"^(.*?)([FA])(\d{3})$", image_id.strip())
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def _canonical_pair(img1: str, img2: str) -> Optional[Tuple[str, str]]:
    p1 = _parse_image_key(img1)
    p2 = _parse_image_key(img2)
    if p1 is None or p2 is None:
        return None
    pre1, cam1, _ = p1
    pre2, cam2, _ = p2
    if pre1 != pre2:
        return None
    if cam1 == cam2:
        return None
    if cam1 == "F" and cam2 == "A":
        return img1, img2
    if cam1 == "A" and cam2 == "F":
        return img2, img1
    return None


def _make_pair_candidate(
    *,
    img1: str,
    img2: str,
    mosaics_root: Path,
    results_asp_root: Path,
) -> Optional[PairCandidate]:
    canon = _canonical_pair(img1, img2)
    if canon is None:
        return None
    fwd, aft = canon
    img1_sub16 = mosaics_root / fwd / f"{fwd}_mosaic_sub16.tif"
    img2_sub16 = mosaics_root / aft / f"{aft}_mosaic_sub16.tif"
    if not img1_sub16.is_file() or not img2_sub16.is_file():
        return None
    pair_name = f"{fwd}_{aft}"
    pair_dir = results_asp_root / pair_name
    ref_raster = pair_dir / "dem" / "ref_utm.tif"
    return PairCandidate(
        name=pair_name,
        img1=fwd,
        img2=aft,
        pair_dir=pair_dir,
        ref_raster=ref_raster if ref_raster.is_file() else None,
        img1_sub16=img1_sub16,
        img2_sub16=img2_sub16,
    )


def _discover_pairs_from_results(results_asp_root: Path, mosaics_root: Path) -> List[PairCandidate]:
    out: List[PairCandidate] = []
    if not results_asp_root.is_dir():
        return out

    for d in sorted(results_asp_root.iterdir()):
        if not d.is_dir():
            continue
        split = _split_pair_name(d.name)
        if split is None:
            continue
        img1, img2 = split
        cand = _make_pair_candidate(
            img1=img1,
            img2=img2,
            mosaics_root=mosaics_root,
            results_asp_root=results_asp_root,
        )
        if cand is None:
            continue
        out.append(cand)
    return out


def _discover_pairs_from_config(pair_cfg_path: Path, mosaics_root: Path, results_asp_root: Path) -> List[PairCandidate]:
    out: List[PairCandidate] = []
    if not pair_cfg_path.is_file():
        return out
    if yaml is None:
        _log_warn("PyYAML not available; cannot read pair_config.yaml.")
        return out
    try:
        data = yaml.safe_load(pair_cfg_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        _log_warn(f"Could not parse {pair_cfg_path.name}: {exc}")
        return out
    rows = data.get("pairs", [])
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not bool(row.get("enabled", True)):
            continue
        img1 = str(row.get("img1", "")).strip()
        img2 = str(row.get("img2", "")).strip()
        if not img1 or not img2:
            continue
        cand = _make_pair_candidate(
            img1=img1,
            img2=img2,
            mosaics_root=mosaics_root,
            results_asp_root=results_asp_root,
        )
        if cand is not None:
            out.append(cand)
    # Deduplicate while preserving order
    uniq: List[PairCandidate] = []
    seen = set()
    for p in out:
        if p.name in seen:
            continue
        seen.add(p.name)
        uniq.append(p)
    return uniq


def _discover_pairs_from_mosaics(mosaics_root: Path, results_asp_root: Path) -> List[PairCandidate]:
    out: List[PairCandidate] = []
    if not mosaics_root.is_dir():
        return out
    ids: List[str] = []
    for d in sorted(mosaics_root.iterdir()):
        if not d.is_dir():
            continue
        image_id = d.name
        sub16 = d / f"{image_id}_mosaic_sub16.tif"
        if sub16.is_file():
            ids.append(image_id)
    parsed: List[Tuple[str, str, int, str]] = []
    for image_id in ids:
        k = _parse_image_key(image_id)
        if k is None:
            continue
        parsed.append((k[0], k[1], k[2], image_id))
    by_key: Dict[Tuple[str, str, int], str] = {}
    for prefix, cam, frame, image_id in parsed:
        by_key[(prefix, cam, frame)] = image_id
    for prefix, cam, frame, image_id in sorted(parsed, key=lambda x: (x[0], x[2], x[1])):
        if cam != "F":
            continue
        a_key = (prefix, "A", frame + 1)
        a_id = by_key.get(a_key)
        if not a_id:
            continue
        cand = _make_pair_candidate(
            img1=image_id,
            img2=a_id,
            mosaics_root=mosaics_root,
            results_asp_root=results_asp_root,
        )
        if cand is not None:
            out.append(cand)
    # Deduplicate while preserving order
    uniq: List[PairCandidate] = []
    seen = set()
    for p in out:
        if p.name in seen:
            continue
        seen.add(p.name)
        uniq.append(p)
    return uniq


def _discover_pairs(
    results_asp_root: Path,
    mosaics_root: Path,
    pair_cfg_path: Path,
) -> Tuple[List[PairCandidate], str]:
    def _sort_pairs(pairs: List[PairCandidate]) -> List[PairCandidate]:
        def _key(p: PairCandidate):
            k = _parse_image_key(p.img1)
            if k is None:
                return ("", 10**9, p.img1, p.img2)
            prefix, _cam, frame = k
            return (prefix, frame, p.img1, p.img2)
        return sorted(pairs, key=_key)

    pairs_cfg = _discover_pairs_from_config(pair_cfg_path, mosaics_root, results_asp_root)
    if pairs_cfg:
        _log_ok(f"Using calculated pairs from {pair_cfg_path}")
        return _sort_pairs(pairs_cfg), "config"
    pairs_img = _discover_pairs_from_mosaics(mosaics_root, results_asp_root)
    if pairs_img:
        return _sort_pairs(pairs_img), "mosaics"
    pairs_res = _discover_pairs_from_results(results_asp_root, mosaics_root)
    if pairs_res:
        return _sort_pairs(pairs_res), "results"
    return [], "none"


def _pick_source_dem(dem_root: Path) -> Optional[Path]:
    preferred = [
        dem_root / "Copernicus_DSM_GR_WGS84_32bitFLOAT.tif",
        dem_root / "KH_Test_WGS84_4326_HC_with CopSea_10m.tif",
        dem_root / "GR_EUDEM_WGS84.tif",
    ]
    for p in preferred:
        if p.is_file():
            return p

    cands = sorted([p for p in dem_root.glob("*.tif") if p.is_file()])
    if cands:
        return cands[0]
    return None


def _extract_orbit(img_id: str) -> Optional[tuple[str, str]]:
    m = re.match(r"^(.*?)([FA]\d{3})$", img_id)
    if not m:
        return None
    return m.group(1), m.group(2)


def _pair_dem_name_from_images(img1: str, img2: str) -> Optional[str]:
    o1 = _extract_orbit(img1)
    o2 = _extract_orbit(img2)
    if not o1 or not o2:
        return None
    if o1[0] != o2[0]:
        return None
    return f"pair_{o1[0]}_{o1[1]}_{o2[1]}"


def _pick_pair_dem(dem_root: Path, img1: str, img2: str) -> Optional[Path]:
    dem_name = _pair_dem_name_from_images(img1, img2)
    if not dem_name:
        return None
    cand = dem_root / "pairs_dem" / dem_name / f"{dem_name}_dem.tif"
    return cand if cand.is_file() else None


def _find_pair_basemap_rasters(basemaps_dir: Path, img1: str, img2: str) -> List[Path]:
    if not basemaps_dir.is_dir():
        return []
    rasters = _find_local_basemap_rasters(basemaps_dir)
    if not rasters:
        return []

    o1 = _extract_orbit(img1)
    o2 = _extract_orbit(img2)
    pair_tokens: List[str] = [img1.lower(), img2.lower(), f"{img1}_{img2}".lower(), f"{img2}_{img1}".lower()]
    if o1 and o2 and o1[0] == o2[0]:
        common = o1[0].lower()
        pair_tokens.extend(
            [
                f"pair_{common}_{o1[1]}_{o2[1]}".lower(),
                f"pair_{common}_{o2[1]}_{o1[1]}".lower(),
                f"{o1[1]}_{o2[1]}".lower(),
                f"{o2[1]}_{o1[1]}".lower(),
            ]
        )

    scored: List[Tuple[int, Path]] = []
    for p in rasters:
        name = p.name.lower()
        stem = p.stem.lower()
        score = 0
        if img1.lower() in name and img2.lower() in name:
            score += 100
        if any(tok in name for tok in pair_tokens):
            score += 40
        if o1 and o2 and o1[1].lower() in stem and o2[1].lower() in stem:
            score += 30
        if o1 and o2 and o1[0].lower() in stem:
            score += 10
        if score > 0:
            # Prefer ECW when tied, then shorter names.
            ext_bonus = 5 if p.suffix.lower() == ".ecw" else 0
            scored.append((score + ext_bonus, p))

    scored.sort(key=lambda x: (-x[0], len(x[1].name), str(x[1]).lower()))
    if not scored:
        return []

    top_score = scored[0][0]
    selected = [p for s, p in scored if s >= max(1, top_score - 10)]
    return selected


def _pair_basemap_exists(basemaps_dir: Path, img1: str, img2: str) -> bool:
    return len(_find_pair_basemap_rasters(basemaps_dir, img1, img2)) > 0


def _choose_pair(
    pairs: List[PairCandidate],
    pre_message: Optional[str] = None,
    gcp_dir: Optional[Path] = None,
) -> PairCandidate:
    def _gcp_points_for_pair(pair: PairCandidate) -> int:
        if gcp_dir is None:
            return 0
        csv1 = gcp_dir / f"{pair.img1}.csv"
        csv2 = gcp_dir / f"{pair.img2}.csv"
        if not csv1.is_file() or not csv2.is_file():
            return 0
        try:
            return len(load_pair_points(csv1, csv2))
        except Exception:
            return 0

    _header("Available Pairs")
    if pre_message:
        print(_paint(pre_message, _YELLOW, bold=True))
    _log_info(f"Detected {len(pairs)} candidate pair(s).")
    for i, p in enumerate(pairs, start=1):
        gcp_n = _gcp_points_for_pair(p)
        if gcp_n > 0:
            extra = _paint(f"  [GCP file found with {gcp_n} points]", _GREEN, bold=True)
        else:
            extra = ""
        print(f"  {_paint(str(i) + '.', _MAGENTA, bold=True)} {p.name}{extra}")

    while True:
        raw = input(_paint("\nSelect pair number: ", _CYAN, bold=True)).strip()
        try:
            idx = int(raw)
        except Exception:
            _log_warn("Invalid input. Enter a number.")
            continue
        if idx < 1 or idx > len(pairs):
            _log_warn(f"Out of range. Choose 1..{len(pairs)}")
            continue
        _log_ok(f"Selected pair: {pairs[idx - 1].name}")
        return pairs[idx - 1]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone 3-panel pair GCP picker for KH imagery.")
    ap.add_argument("--img1", default=None, help="Image 1 raster path (raw image for pixel picks).")
    ap.add_argument("--img2", default=None, help="Image 2 raster path (raw image for pixel picks).")
    ap.add_argument("--ref-raster", default=None, help="Reference georeferenced raster for map clicks.")
    ap.add_argument("--dem-raster", default=None, help="DEM raster with MSL heights for elevation sampling.")
    ap.add_argument("--pair", default=None, help="Optional pair dir name under results ASP for auto mode (e.g. IMG1_IMG2).")
    ap.add_argument("--pair-config", default=str(AUTO_PAIR_CONFIG), help="Pair config YAML path for auto mode.")
    ap.add_argument("--dry-run", action="store_true", help="Resolve inputs and print them without opening GUI.")
    ap.add_argument("--basemaps-dir", default=str(DEFAULT_BASEMAPS_DIR), help="Directory to auto-search for local basemaps (ECW prioritized).")
    ap.add_argument("--geoid-raster", default=str(DEFAULT_GEOID), help="Geoid undulation raster for MSL->ellipsoid conversion.")
    ap.add_argument("--dem-geoid-bin", default=str(DEFAULT_DEM_GEOID_BIN), help="Path to ASP dem_geoid binary (used for packed ASP geoid JP2 decoding).")
    ap.add_argument("--dem-is-ellipsoid", action="store_true", help="Skip geoid addition if DEM heights are already ellipsoidal.")
    ap.add_argument("--esri-basemap", action="store_true", default=True, help="Use ESRI World Imagery basemap (default: True). Overridden by --ref-raster.")
    ap.add_argument("--esri-url", default=DEFAULT_ESRI_WMTS, help="WMTS capabilities URL for ESRI World Imagery.")
    ap.add_argument("--esri-wms-url", default=None, help=argparse.SUPPRESS)  # Backward-compatible alias.
    ap.add_argument("--img1-id", default=None, help="Image 1 ID for output CSV naming.")
    ap.add_argument("--img2-id", default=None, help="Image 2 ID for output CSV naming.")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for per-image CSV GCP files.")
    ap.add_argument(
        "--max-display-px",
        type=int,
        default=12000,
        help="Max initial display size for longest image side (img1/img2). Use 0 for native resolution.",
    )
    ap.add_argument("--ref-max-display-px", type=int, default=4200, help="Max display size for reference/DEM rasters.")
    ap.add_argument("--esri-max-fetch-px", type=int, default=20000, help="Cap on local/ESRI basemap fetch longest side in pixels (default: 20000).")
    ap.add_argument("--start-id", type=int, default=None, help="Manual starting GCP id (default: continue from existing).")
    ap.add_argument("--fig-width", type=float, default=16.0, help="Figure width in inches (legacy fallback, default: 16).")
    ap.add_argument("--fig-height", type=float, default=8.0, help="Figure height in inches (legacy fallback, default: 8).")
    ap.add_argument("--window-width-px", type=int, default=1800, help="Fixed window width in pixels (default: 1800).")
    ap.add_argument("--window-height-px", type=int, default=1000, help="Fixed window height in pixels (default: 1000).")
    return ap.parse_args()


def main() -> int:
    global plt, MplButton
    try:
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.widgets import Button as _Button  # type: ignore
        MplButton = _Button
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for gcp_pair_picker.py. "
            "Use a Python with matplotlib+GDAL (for example /usr/bin/python3), "
            "or install matplotlib in your current environment."
        ) from exc

    warnings.filterwarnings(
        "ignore",
        message=r"Ignoring fixed .* to fulfill fixed data aspect with adjustable data limits\.",
        category=UserWarning,
    )

    gdal.UseExceptions()
    args = parse_args()
    _header("GCP Picker-v1.0", color=_GREEN)
    print(_paint("Panagiotis Fragkos, PhDc\nNTUA/SRSE-GE/Photogrammetry Lab,  2026", _GREEN, bold=True))

    explicit_vals = [args.img1, args.img2, args.ref_raster, args.dem_raster]
    explicit_count = sum(v is not None for v in explicit_vals)
    if explicit_count not in (0, 4):
        raise RuntimeError(
            "Provide either all of --img1 --img2 --ref-raster --dem-raster, or none of them for interactive auto mode."
        )

    repo_root = Path(__file__).resolve().parent
    if explicit_count == 0:
        results_asp_root = (repo_root / AUTO_RESULTS_ASP).resolve()
        mosaics_root = (repo_root / AUTO_MOSAICS_DIR).resolve()
        dem_root = (repo_root / AUTO_DEM_DIR).resolve()
        pair_cfg_path = Path(args.pair_config).resolve()

        pairs, pair_source = _discover_pairs(results_asp_root, mosaics_root, pair_cfg_path)
        if not pairs:
            raise RuntimeError(
                "No valid pairs found from pair_config or available mosaics. "
                f"Checked: {pair_cfg_path} and {mosaics_root}"
            )

        selected: Optional[PairCandidate] = None
        if args.pair:
            _log_info(f"Manual pair requested: {args.pair}")
            for p in pairs:
                if p.name == args.pair:
                    selected = p
                    break
            if selected is None:
                raise RuntimeError(f"Pair not found or incomplete: {args.pair}")
            _log_ok(f"Using pair: {selected.name}")
        else:
            pre_message = None
            if pair_source == "mosaics":
                pre_message = (
                    "[WARN] No calculated pairs (data/aux_files/pair_config.yaml) found. "
                    "Detecting candidate pairs from available  images."
                )
            selected = _choose_pair(
                pairs,
                pre_message=pre_message,
                gcp_dir=Path(args.out_dir).resolve(),
            )

        pair_dem = _pick_pair_dem(dem_root, selected.img1, selected.img2)
        if pair_dem is not None:
            dem_src = pair_dem
            _log_ok(f"Using pair DEM: {dem_src.name}")
        else:
            dem_src = _pick_source_dem(dem_root)
            if dem_src is None:
                raise RuntimeError(f"No source DEM .tif found in {dem_root}")
            _log_warn(f"Pair DEM not found. Using source DEM: {dem_src.name}")

        # ESRI WorldImagery is the default basemap — no local search needed.

        args.img1 = str(selected.img1_sub16)
        args.img2 = str(selected.img2_sub16)
        selected_ref = selected.ref_raster if (selected.ref_raster is not None and selected.ref_raster.is_file()) else None
        if selected_ref is None:
            _log_warn("Pair DEM reference not found in ASP outputs. Using pair/source DEM as reference raster.")
            selected_ref = dem_src
        args.ref_raster = str(selected_ref)
        args.dem_raster = str(dem_src)

        _header("Resolved Inputs")
        print(f"{_paint('Pair', _CYAN, bold=True)}: {selected.name}")
        print(f"{_paint('Image 1', _CYAN, bold=True)}: {args.img1}")
        print(f"{_paint('Image 2', _CYAN, bold=True)}: {args.img2}")
        print(f"{_paint('Reference raster', _CYAN, bold=True)}: {args.ref_raster}")
        print(f"{_paint('DEM raster', _CYAN, bold=True)}: {args.dem_raster}")
        print(f"{_paint('Basemap', _CYAN, bold=True)}: {_paint('ESRI WorldImagery', _GREEN, bold=True)}")

        if args.dry_run:
            _header("Dry Run")
            script_name = Path(__file__).name
            cmd = (
                f"python {script_name} --img1 \"{args.img1}\" --img2 \"{args.img2}\" "
                f"--ref-raster \"{args.ref_raster}\" --dem-raster \"{args.dem_raster}\" "
                f"--out-dir \"{args.out_dir}\" --esri-basemap"
            )
            print(cmd)
            return 0

    img1_input_path = Path(args.img1).resolve()
    img2_input_path = Path(args.img2).resolve()
    img1_path = ensure_sub4_from_sub16(img1_input_path)
    img2_path = ensure_sub4_from_sub16(img2_input_path)
    ref_path = Path(args.ref_raster).resolve()
    dem_path = Path(args.dem_raster).resolve()
    geoid_path = Path(args.geoid_raster).resolve()
    dem_geoid_bin = Path(args.dem_geoid_bin).resolve()
    out_dir = Path(args.out_dir).resolve()

    for p in [img1_path, img2_path, ref_path, dem_path]:
        if not p.is_file():
            raise RuntimeError(f"Missing required file: {p}")
    if (not args.dem_is_ellipsoid) and (not geoid_path.is_file()):
        raise RuntimeError(f"Geoid raster not found: {geoid_path}")

    if args.dry_run:
        _header("Dry Run")
        print(f"{_paint('Image 1', _CYAN, bold=True)}: {img1_path}")
        print(f"{_paint('Image 2', _CYAN, bold=True)}: {img2_path}")
        print(f"{_paint('Reference raster', _CYAN, bold=True)}: {ref_path}")
        print(f"{_paint('DEM raster', _CYAN, bold=True)}: {dem_path}")
        print(f"{_paint('Geoid raster', _CYAN, bold=True)}: {geoid_path}")
        print(f"{_paint('Output dir', _CYAN, bold=True)}: {out_dir}")
        return 0

    if img1_path != img1_input_path:
        _log_info(f"Image 1 targeting raster: {img1_path.name} (derived from {img1_input_path.name})")
    if img2_path != img2_input_path:
        _log_info(f"Image 2 targeting raster: {img2_path.name} (derived from {img2_input_path.name})")

    img1_id = (args.img1_id or "").strip() or infer_image_id(img1_input_path)
    img2_id = (args.img2_id or "").strip() or infer_image_id(img2_input_path)
    csv1 = out_dir / f"{img1_id}.csv"
    csv2 = out_dir / f"{img2_id}.csv"

    if explicit_count == 4:
        _log_info(f"image1: {img1_path}")
        _log_info(f"image2: {img2_path}")
        _log_info(f"reference: {ref_path}")
        _log_info(f"DEM (MSL): {dem_path}")
        _log_info(f"basemap: ESRI WorldImagery (default)")
        if args.dem_is_ellipsoid:
            _log_info("DEM already ellipsoidal: geoid correction disabled")
        else:
            _log_info(f"geoid: {geoid_path}")
            _log_info(f"dem_geoid bin: {dem_geoid_bin}")
        _log_info(f"output csv1: {csv1}")
        _log_info(f"output csv2: {csv2}")
    else:
        if args.dem_is_ellipsoid:
            _log_info("DEM already ellipsoidal: geoid correction disabled")
        else:
            _log_info(f"geoid: {geoid_path}")
            _log_info(f"dem_geoid bin: {dem_geoid_bin}")

    prep_total = 8
    prep_step = 0

    def prep(msg: str) -> None:
        nonlocal prep_step
        prep_step += 1
        _log_info(f"[prep {prep_step}/{prep_total}] {msg}")

    image_display_px = int(args.max_display_px)
    if image_display_px > 0:
        image_display_px = max(image_display_px, 8000)
    prep("Loading Image 1 raster...")
    img1 = open_raster_for_view(img1_path, max_display_px=image_display_px)
    prep("Loading Image 2 raster...")
    img2 = open_raster_for_view(img2_path, max_display_px=image_display_px)
    img1_to_sub16_scale = (1.0, 1.0)
    img2_to_sub16_scale = (1.0, 1.0)
    if img1_path != img1_input_path:
        try:
            ds_i1 = gdal.Open(str(img1_input_path), gdal.GA_ReadOnly)
            if ds_i1 is not None and img1.width > 0 and img1.height > 0:
                img1_to_sub16_scale = (
                    float(ds_i1.RasterXSize) / float(img1.width),
                    float(ds_i1.RasterYSize) / float(img1.height),
                )
        except Exception:
            img1_to_sub16_scale = (1.0, 1.0)
    if img2_path != img2_input_path:
        try:
            ds_i2 = gdal.Open(str(img2_input_path), gdal.GA_ReadOnly)
            if ds_i2 is not None and img2.width > 0 and img2.height > 0:
                img2_to_sub16_scale = (
                    float(ds_i2.RasterXSize) / float(img2.width),
                    float(ds_i2.RasterYSize) / float(img2.height),
                )
        except Exception:
            img2_to_sub16_scale = (1.0, 1.0)
    _log_info(
        "Display->sub16 coordinate scale "
        f"(img1={img1_to_sub16_scale[0]:.6f},{img1_to_sub16_scale[1]:.6f} "
        f"img2={img2_to_sub16_scale[0]:.6f},{img2_to_sub16_scale[1]:.6f})"
    )
    prep("Loading reference raster...")
    ref = open_raster_for_view(ref_path, max_display_px=args.ref_max_display_px)
    prep("Loading DEM raster...")
    dem = open_raster_for_view(dem_path, max_display_px=min(args.ref_max_display_px, 8000))
    if args.dem_is_ellipsoid:
        prep("DEM already ellipsoidal: skipping geoid raster load.")
        geoid = None
    else:
        prep("Loading geoid raster...")
        geoid = open_raster_for_view(geoid_path, max_display_px=1500)
    map_view = ref
    ref_display_override: Optional[np.ndarray] = None
    # Basemap rendering should follow reference/DEM extent resolution, not strip image height.
    fetch_w = int(dem.width)
    fetch_h = int(dem.height)
    cap = int(args.esri_max_fetch_px)
    if cap > 0 and max(fetch_w, fetch_h) > cap:
        s = float(cap) / float(max(fetch_w, fetch_h))
        fetch_w = max(1, int(round(fetch_w * s)))
        fetch_h = max(1, int(round(fetch_h * s)))
    _log_info(f"reference render target: {fetch_w}x{fetch_h}")

    prep("Preparing reference basemap layer...")

    if ref_display_override is None:
        esri_url = (args.esri_wms_url or args.esri_url or "").strip()
        # Normalize pasted URLs that may include whitespace/newlines.
        esri_url = "".join(esri_url.split())
        # Common typo guard.
        if "MapSever" in esri_url:
            fixed = esri_url.replace("MapSever", "MapServer")
            _log_warn("corrected ESRI URL typo: MapSever -> MapServer")
            esri_url = fixed
        _log_info(f"fetching ESRI World Imagery basemap for DEM extent ({fetch_w}x{fetch_h})...")
        ref_display_override = fetch_esri_basemap_for_raster(dem, out_w=fetch_w, out_h=fetch_h, service_url=esri_url)
        if ref_display_override is None:
            _log_warn("failed to load ESRI basemap; falling back to reference raster display")
            map_view = ref
        else:
            map_view = dem
            _log_info("ESRI basemap loaded")

    prep("Loading existing GCP CSV points (if any)...")
    points = load_pair_points(csv1, csv2)
    if points:
        _log_info(f"loaded existing paired points: {len(points)}")
    else:
        _log_info("no existing paired points found, starting fresh")

    prep("Initializing interactive picker and precomputations...")
    picker = PairPicker(
        img1=img1,
        img2=img2,
        ref=ref,
        map_view=map_view,
        dem=dem,
        geoid=geoid,
        img1_id=img1_id,
        img2_id=img2_id,
        csv1=csv1,
        csv2=csv2,
        points=points,
        start_id=args.start_id,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        window_width_px=args.window_width_px,
        window_height_px=args.window_height_px,
        dem_geoid_bin=dem_geoid_bin,
        ref_display_override=ref_display_override,
        img1_to_sub16_scale=img1_to_sub16_scale,
        img2_to_sub16_scale=img2_to_sub16_scale,
    )
    if picker.geoid is not None and picker.geoid_use_dem_geoid:
        if picker.precomputed_geoid_ready:
            _log_info("geoid uses packed ASP JP2 encoding; precomputed undulation cache is ready (fast click sampling)")
        else:
            _log_warn("geoid uses packed ASP JP2 encoding; precompute unavailable, using slower per-click dem_geoid fallback")
    prep("Opening GUI...")
    picker.run()

    # Final save on normal close, too.
    save_pair_points(csv1, csv2, picker.points)
    if picker.points:
        _log_info(f"saved {len(picker.points)} points")
    else:
        removed = cleanup_empty_pair_csvs(csv1, csv2)
        if removed > 0:
            _log_warn("no points saved; removed empty output CSV files")
        else:
            _log_warn("no points saved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
