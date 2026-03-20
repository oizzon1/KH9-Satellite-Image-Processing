#!/usr/bin/env python3
"""
rpc_mosaic_tiler.py  –  Self-contained RPC-guided AOI tiling for KH-9 mosaics

Standalone tool that takes a sub16 refined camera (from BA) and produces
AOI-driven NITF tiles with embedded RPC00B.

Pipeline:
  1) Infer full-resolution mosaic camera from sub16 refined camera
  2) Compute full-mosaic RPC (cam2rpc on entire mosaic → XML)
  3) Project AOI polygon to pixel space via inverse RPC
  4) Split AOI pixel region into column tiles ≤ max_tile_km wide
  5) Per tile: chip mosaic, infer tile camera, cam2rpc, build NITF RPC00B
  6) Write per-tile footprint shapefiles (EPSG:4326)

Advantages over C1's scan-direction tiling:
  - No val2 approximation — pixel bounds are exact (within ~20 px)
  - Scan-direction tiling is implicit: pixel bounding box of the AOI
    naturally follows the swath tilt
  - Corner coverage is guaranteed because the AOI polygon (not its
    easting bbox) drives the pixel bounds

Usage:
  python rpc_mosaic_tiler.py \\
    --img-id D3C1213-200366F025 \\
    --mosaic data/images/mosaics/D3C1213-200366F025/D3C1213-200366F025_mosaic.tif \\
    --sub16-mosaic data/images/mosaics/D3C1213-200366F025/D3C1213-200366F025_mosaic_sub16.tif \\
    --sub16-camera results_kh_derivatives/results_ASP/<pair>/cameras/<img>_sub16_refined.tsai \\
    --dem results_kh_derivatives/results_ASP/<pair>/dem/ref_utm.tif \\
    --aoi data/aoi/Pella_Pieria_Imathia.shp \\
    --out-dir /tmp/test_rpc_tiler \\
    [--buffer-m 3000] [--max-tile-km 55] [--resume] [--dry-run]

  Or with an already-existing full-res camera (skips inference):
    --camera /path/to/fullres_refined.tsai
"""

# ────────────────────────────────────────────────────────────────────
# Author Signature
# ────────────────────────────────────────────────────────────────────
# Panagiotis Fragkos, PhDc
# NTUA/SRSE-GE/Photogrammetry Lab, 2026

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()


# ── Logging ──────────────────────────────────────────────────────────

CLR_RESET  = "\033[0m"
CLR_GREEN  = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED    = "\033[1;31m"
CLR_CYAN   = "\033[1;36m"
CLR_BLUE   = "\033[1;34m"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ok(msg: str)   -> None: print(f"{CLR_GREEN}[{_ts()}] OK  {CLR_RESET} {msg}")
def _warn(msg: str)  -> None: print(f"{CLR_YELLOW}[{_ts()}] WARN{CLR_RESET} {msg}")
def _err(msg: str)   -> None: print(f"{CLR_RED}[{_ts()}] ERR {CLR_RESET} {msg}", file=sys.stderr)
def _step(msg: str)  -> None: print(f"{CLR_BLUE}[{_ts()}] STEP{CLR_RESET} {msg}")


def _section(title: str) -> None:
    bar = "─" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}  {title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")


def run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET} {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


# ── Constants ────────────────────────────────────────────────────────

RPC00B_MAX_OFF   = 99999.0
MAX_TILE_KM_DEF  = 55.0
BUFFER_M_DEF     = 3000.0
NITF_BLOCK       = 512


# ── TSAI camera I/O ─────────────────────────────────────────────────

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
    path.parent.mkdir(parents=True, exist_ok=True)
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
    w, h = int(ds.RasterXSize), int(ds.RasterYSize)
    ds = None
    return w, h


# ── Full-res camera inference from sub16 ─────────────────────────────

def infer_fullres_camera(
    refined_sub16_cam: Path,
    sub16_img: Path,
    full_img: Path,
    out_cam: Path,
) -> None:
    """Scale sub16 refined camera to full-resolution mosaic.

    - pitch: sub16_pitch / scale_x (to keep physical pixel size)
    - image_center: scaled by (sx, sy)
    - image_size: full-res dimensions
    - scan_time: UNCHANGED (physical time, resolution-independent)
    """
    fields = parse_tsai(refined_sub16_cam)
    sub_w, sub_h = image_dims(sub16_img)
    full_w, full_h = image_dims(full_img)
    sx = full_w / sub_w
    sy = full_h / sub_h
    if sx <= 0 or sy <= 0:
        raise RuntimeError(f"Invalid scale: sub16={sub_w}×{sub_h} full={full_w}×{full_h}")

    ic = [float(x) for x in fields["image_center"].split()]
    pitch_sub = float(fields["pitch"])
    scan_time = float(fields.get("scan_time", "1"))

    fields["image_size"] = f"{full_w} {full_h}"
    fields["image_center"] = f"{ic[0] * sx:.6f} {ic[1] * sy:.6f}"
    fields["pitch"] = f"{(pitch_sub / sx):.12g}"
    fields["scan_time"] = f"{scan_time:.12g}"

    write_tsai(out_cam, fields)
    _ok(
        f"Inferred full-res camera: {full_w}×{full_h}, "
        f"ICC={ic[0]*sx:.1f}, pitch={pitch_sub/sx:.4e}, scan_time={scan_time}"
    )


# ── Rotation / quaternion helpers for tile camera interpolation ──────

def _axis_angle_to_rotmat(ax: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(ax)
    if ang < 1e-15:
        return np.eye(3)
    u = ax / ang
    x, y, z = u
    c, s = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c  ],
    ], dtype=float)


def _rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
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


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25*s, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
        w, x, y, z = (R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
        w, x, y, z = (R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s
    else:
        s = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
        w, x, y, z = (R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)    ],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)    ],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=float)


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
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
    return math.sin(th0 - th) / sth0 * q0 + math.sin(th) / sth0 * q1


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
    """Infer a tile camera by SLERP-interpolating the mosaic camera's
    rotation over the tile's column fraction, and adjusting iC, ICC,
    and scan_time accordingly."""
    fields = parse_tsai(full_cam)

    ic = [float(x) for x in fields["image_center"].split()]
    scan_time = float(fields.get("scan_time", "1"))
    vel = np.array([float(x) for x in fields.get("velocity", "0 0 0").split()], dtype=float)
    iC = np.array([float(x) for x in fields.get("iC", "0 0 0").split()], dtype=float)

    iR_vals = [float(x) for x in fields["iR"].split()]
    R0 = np.array(iR_vals, dtype=float).reshape(3, 3)
    if "final_pose" in fields:
        fp = np.array([float(x) for x in fields["final_pose"].split()], dtype=float)
        R1 = _axis_angle_to_rotmat(fp)
    else:
        R1 = R0.copy()

    q0 = _rotmat_to_quat(R0)
    q1 = _rotmat_to_quat(R1)

    s0 = max(0.0, min(1.0, xoff / float(full_width)))
    s1 = max(0.0, min(1.0, (xoff + tile_w) / float(full_width)))
    if s1 <= s0:
        raise RuntimeError("Invalid tile fractions for camera interpolation.")

    R_start = _quat_to_rotmat(_slerp(q0, q1, s0))
    R_end = _quat_to_rotmat(_slerp(q0, q1, s1))
    end_axis_angle = _rotmat_to_axis_angle(R_end)

    fields["image_size"] = f"{tile_w} {tile_h}"
    fields["image_center"] = f"{ic[0] - xoff:.6f} {ic[1] - yoff:.6f}"
    fields["scan_time"] = f"{scan_time * (s1 - s0):.12g}"
    fields["iC"] = " ".join(f"{v:.17g}" for v in iC + vel * scan_time * s0)
    fields["iR"] = " ".join(f"{v:.17g}" for v in R_start.flatten())
    fields["final_pose"] = " ".join(f"{v:.17g}" for v in end_axis_angle)

    write_tsai(out_cam, fields)


# ── Geo helpers ──────────────────────────────────────────────────────

def _set_traditional_axis(srs: osr.SpatialReference) -> None:
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass


def _transform_geometry(geom, src_srs, dst_srs):
    tx = osr.CoordinateTransformation(src_srs, dst_srs)
    g2 = geom.Clone()
    g2.Transform(tx)
    return g2


def _read_union_aoi(aoi_path: Path, layer_name: Optional[str] = None):
    ds = ogr.Open(str(aoi_path))
    if ds is None:
        raise RuntimeError(f"Cannot open AOI: {aoi_path}")
    lyr = ds.GetLayerByName(layer_name) if layer_name else ds.GetLayer(0)
    srs = lyr.GetSpatialRef().Clone()
    _set_traditional_axis(srs)
    union = None
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None:
            continue
        union = g.Clone() if union is None else union.Union(g.Clone())
    ds = None
    if union is None or union.IsEmpty():
        raise RuntimeError(f"AOI is empty: {aoi_path}")
    return union, srs


# ── Step 1: Full-mosaic RPC ──────────────────────────────────────────

def compute_fullmosaic_rpc(
    cam2rpc_bin: str,
    mosaic: Path,
    camera: Path,
    dem: Path,
    out_xml: Path,
    dry_run: bool = False,
) -> Path:
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        cam2rpc_bin, "-t", "opticalbar",
        str(mosaic), str(camera), str(out_xml),
        "--dem-file", str(dem),
        "--save-tif-image",
    ], dry_run=dry_run)
    rpc_tif = out_xml.with_suffix(".tif")
    if not dry_run and not rpc_tif.exists():
        raise RuntimeError(f"cam2rpc did not produce TIF: {rpc_tif}")
    return rpc_tif


# ── Step 2: AOI → pixel bounds via inverse RPC ──────────────────────

def _inverse_rpc_points(
    gdaltransform_bin: str,
    rpc_tif: Path,
    lonlat_h: List[Tuple[float, float, float]],
) -> List[Tuple[float, float]]:
    input_str = "\n".join(f"{lon} {lat} {h}" for lon, lat, h in lonlat_h) + "\n"
    result = subprocess.run(
        [gdaltransform_bin, "-rpc", "-i", str(rpc_tif)],
        input=input_str, capture_output=True, text=True, check=True,
    )
    pixels = []
    for line in result.stdout.strip().split("\n"):
        parts = line.split()
        if len(parts) >= 2:
            pixels.append((float(parts[0]), float(parts[1])))
    return pixels


def aoi_to_pixel_bounds(
    gdaltransform_bin: str,
    rpc_tif: Path,
    aoi_geom_lonlat: ogr.Geometry,
    dem_path: Path,
    buffer_m: float,
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """Project AOI polygon to pixel space via full-mosaic inverse RPC.
    Returns (xoff, yoff, xsize, ysize) covering the AOI with buffer.
    """
    centroid = aoi_geom_lonlat.Centroid()
    lon_c = centroid.GetX()
    utm_zone = int((lon_c + 180) / 6) + 1
    utm_srs = osr.SpatialReference()
    utm_srs.ImportFromEPSG(32600 + utm_zone)
    _set_traditional_axis(utm_srs)

    ll_srs = osr.SpatialReference()
    ll_srs.ImportFromEPSG(4326)
    _set_traditional_axis(ll_srs)

    aoi_utm = _transform_geometry(aoi_geom_lonlat, ll_srs, utm_srs)
    if buffer_m > 0:
        aoi_utm = aoi_utm.Buffer(buffer_m)
    aoi_buffered_ll = _transform_geometry(aoi_utm, utm_srs, ll_srs)

    ring = aoi_buffered_ll.GetGeometryRef(0) if aoi_buffered_ll.GetGeometryCount() > 0 else aoi_buffered_ll
    n_pts = ring.GetPointCount()

    # Get height from DEM at AOI centroid
    dem_ds = gdal.Open(str(dem_path), gdal.GA_ReadOnly)
    h_avg = 500.0
    if dem_ds:
        dem_gt = dem_ds.GetGeoTransform()
        dem_w_px, dem_h_px = dem_ds.RasterXSize, dem_ds.RasterYSize
        band = dem_ds.GetRasterBand(1)
        dem_srs = osr.SpatialReference()
        dem_srs.ImportFromWkt(dem_ds.GetProjectionRef())
        _set_traditional_axis(dem_srs)
        c_in_dem = _transform_geometry(centroid, ll_srs, dem_srs)
        col = int((c_in_dem.GetX() - dem_gt[0]) / dem_gt[1])
        row = int((c_in_dem.GetY() - dem_gt[3]) / dem_gt[5])
        col = max(0, min(dem_w_px - 1, col))
        row = max(0, min(dem_h_px - 1, row))
        val = float(band.ReadAsArray(col, row, 1, 1)[0, 0])
        dem_ds = None
        if math.isfinite(val) and val > -500:
            h_avg = val
    _ok(f"AOI centroid height from DEM: {h_avg:.0f} m")

    lonlat_h = [(ring.GetPoint(i)[0], ring.GetPoint(i)[1], h_avg) for i in range(n_pts)]
    pixels = _inverse_rpc_points(gdaltransform_bin, rpc_tif, lonlat_h)
    if not pixels:
        raise RuntimeError("Inverse RPC returned no points.")

    cols = [p[0] for p in pixels]
    rows = [p[1] for p in pixels]
    px_min_col = max(0, int(math.floor(min(cols))))
    px_max_col = min(img_w, int(math.ceil(max(cols))))
    px_min_row = max(0, int(math.floor(min(rows))))
    px_max_row = min(img_h, int(math.ceil(max(rows))))

    xoff = px_min_col
    yoff = px_min_row
    xsize = px_max_col - px_min_col
    ysize = px_max_row - px_min_row

    _ok(
        f"AOI pixel bounds: x={xoff}:{xoff+xsize} ({xsize}px), "
        f"y={yoff}:{yoff+ysize} ({ysize}px)"
    )
    return xoff, yoff, xsize, ysize


# ── Step 3: Split into tiles ─────────────────────────────────────────

def compute_tiles(
    xoff: int, yoff: int, xsize: int, ysize: int,
    max_tile_px: int,
    overlap_px: int,
    img_w: int, img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Split pixel region into column tiles <= max_tile_px wide.
    Full image height for each tile.
    Adjacent tiles overlap by overlap_px columns.
    Allows up to 10% overshoot on max_tile_px to avoid creating
    a near-empty extra tile when the total barely exceeds N * max.
    Returns list of (txoff, tyoff, txsize, tysize).
    """
    tyoff = 0
    tysize = img_h

    if xsize <= max_tile_px:
        return [(xoff, tyoff, xsize, tysize)]

    # Effective step between tile starts = tile_width - overlap
    # Total coverage: tile_w + (n-1) * step >= xsize
    # So: n >= 1 + (xsize - tile_w) / step
    # With tile_w = max_tile_px, step = max_tile_px - overlap_px
    step = max(1, max_tile_px - overlap_px)
    n_tiles = max(1, math.ceil((xsize - overlap_px) / step))

    # Try N-1 tiles: if each tile stays within 110% of max, use fewer
    if n_tiles > 1:
        fewer = n_tiles - 1
        # fewer tiles need: tile_w = (xsize + (fewer-1)*overlap) / fewer
        fewer_w = int(math.ceil((xsize + (fewer - 1) * overlap_px) / fewer))
        if fewer_w <= max_tile_px * 1.10:
            _ok(f"Tiling: {xsize}px fits in {fewer} tiles of {fewer_w}px "
                f"({fewer_w / max_tile_px * 100:.0f}% of max, "
                f"overlap={overlap_px}px) instead of {n_tiles}")
            n_tiles = fewer

    # Recompute tile_w for chosen n_tiles
    # n tiles with overlap: tile_w * n - overlap * (n-1) >= xsize
    # tile_w >= (xsize + overlap * (n-1)) / n
    tile_w = int(math.ceil((xsize + (n_tiles - 1) * overlap_px) / n_tiles))
    tile_w = min(tile_w, int(max_tile_px * 1.10))
    step = max(1, tile_w - overlap_px)

    tiles = []
    for i in range(n_tiles):
        tx = xoff + i * step
        tw = tile_w
        # Last tile: extend to cover remaining
        if i == n_tiles - 1:
            tw = xoff + xsize - tx
        # Clamp to image bounds
        tx = max(0, min(img_w - 1, tx))
        tw = max(1, min(img_w - tx, tw))
        tiles.append((tx, tyoff, tw, tysize))

    return tiles


# ── Step 4: Chip + per-chip RPC00B NITF ──────────────────────────────

def chip_and_build_ntf(
    cam2rpc_bin: str,
    gdalinfo_bin: str,
    gdaltransform_bin: str,
    gdal_translate_bin: str,
    mosaic: Path,
    fullres_camera: Path,
    dem: Path,
    tile_window: Tuple[int, int, int, int],
    tile_name: str,
    img_w: int,
    img_h: int,
    out_dir: Path,
    cam_dir: Path,
    tmp_dir: Path,
    dry_run: bool = False,
) -> Optional[Tuple[Path, List[Tuple[float, float]]]]:
    """Chip tile from mosaic, infer tile camera, compute per-tile RPC, build NITF."""
    txoff, tyoff, txsize, tysize = tile_window
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if txsize / 2.0 > RPC00B_MAX_OFF or tysize / 2.0 > RPC00B_MAX_OFF:
        _err(f"Tile {tile_name} exceeds RPC00B limits: {txsize}x{tysize}")
        return None

    # 1. Chip tile from mosaic
    tile_tif = tmp_dir / f"{tile_name}.tif"
    run_cmd([
        gdal_translate_bin, "-of", "GTiff",
        "-srcwin", str(txoff), str(tyoff), str(txsize), str(tysize),
        str(mosaic), str(tile_tif),
    ], dry_run=dry_run)

    # 2. Infer tile camera
    tile_cam = cam_dir / f"{tile_name}.tsai"
    if not dry_run:
        infer_tile_camera_from_mosaic_camera(
            fullres_camera, img_w, img_h,
            xoff=txoff, yoff=tyoff,
            tile_w=txsize, tile_h=tysize,
            out_cam=tile_cam,
        )

    # 3. cam2rpc on tile
    tmp_xml = tmp_dir / f"{tile_name}_rpc.xml"
    run_cmd([
        cam2rpc_bin, "-t", "opticalbar",
        str(tile_tif), str(tile_cam), str(tmp_xml),
        "--dem-file", str(dem),
        "--save-tif-image",
    ], dry_run=dry_run)

    tmp_tif = tmp_xml.with_suffix(".tif")
    if dry_run:
        return None

    # 4. Read RPC metadata
    rpc_info = subprocess.run(
        [gdalinfo_bin, "-json", "-mdd", "RPC", str(tmp_tif)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(rpc_info.stdout)
    rpc = info.get("metadata", {}).get("RPC", {})
    chip_w = info.get("size", [0, 0])[0]
    chip_h = info.get("size", [0, 0])[1]
    h_off = float(rpc.get("HEIGHT_OFF", 0.0))

    # 5. Compute corners via forward RPC
    corner_pixels = [(0, 0), (chip_w, 0), (chip_w, chip_h), (0, chip_h)]
    input_str = "\n".join(f"{px} {py} {h_off}" for px, py in corner_pixels) + "\n"
    result = subprocess.run(
        [gdaltransform_bin, "-rpc", str(tmp_tif)],
        input=input_str, capture_output=True, text=True, check=True,
    )
    corners = []
    for line in result.stdout.strip().split("\n"):
        parts = line.split()
        if len(parts) >= 2:
            corners.append((float(parts[0]), float(parts[1])))

    # 6. Build IGEOLO
    igeolo = ""
    for lon, lat in corners:
        igeolo += f"{lat:+07.3f}{lon:+08.3f}"

    # 7. Build NITF with RPC00B
    tile_ntf = out_dir / f"{tile_name}_rpc00b.ntf"
    run_cmd([
        gdal_translate_bin,
        "-ot", "Byte",
        "-of", "NITF",
        "-co", "FHDR=NITF02.10",
        "-co", f"BLOCKXSIZE={NITF_BLOCK}",
        "-co", f"BLOCKYSIZE={NITF_BLOCK}",
        "-co", "RPC00B=YES",
        "-co", "RPCTXT=NO",
        "-co", "ICORDS=D",
        "-co", f"IGEOLO={igeolo}",
        str(tmp_tif), str(tile_ntf),
    ], dry_run=dry_run)

    # Embed signature
    ntf_ds = gdal.Open(str(tile_ntf), gdal.GA_Update)
    if ntf_ds:
        ntf_ds.SetMetadataItem("KH_SIGNATURE_AUTHOR", "Panagiotis Fragkos, PhDc")
        ntf_ds.SetMetadataItem("KH_SIGNATURE_LAB", "NTUA/SRSE-GE/Photogrammetry Lab, 2026")
        ntf_ds = None

    # Cleanup intermediates
    for tmp_f in [tmp_tif, tile_tif, tmp_xml]:
        if tmp_f.exists():
            try:
                tmp_f.unlink()
            except OSError:
                pass

    _ok(f"Built NITF: {tile_ntf.name} ({txsize}x{tysize}px)")
    return tile_ntf, corners


# ── Step 5: Footprint shapefiles ─────────────────────────────────────

def write_footprint_shp(
    shp_path: Path,
    name: str,
    corners: List[Tuple[float, float]],
) -> None:
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if shp_path.exists():
        drv.DeleteDataSource(str(shp_path))
    ds = drv.CreateDataSource(str(shp_path))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    _set_traditional_axis(srs)
    lyr = ds.CreateLayer("footprint", srs, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("image_id", ogr.OFTString))
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in corners:
        ring.AddPoint(lon, lat)
    ring.AddPoint(corners[0][0], corners[0][1])
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetField("image_id", name)
    feat.SetGeometry(poly)
    lyr.CreateFeature(feat)
    ds = None
    _ok(f"Wrote footprint: {shp_path.name}")


# ── cam2rpc resolver ─────────────────────────────────────────────────

def _resolve_cam2rpc(cam2rpc_arg: Optional[str]) -> str:
    if cam2rpc_arg:
        found = shutil.which(cam2rpc_arg)
        if found:
            return found
        if Path(cam2rpc_arg).is_file():
            return cam2rpc_arg
        raise RuntimeError(f"cam2rpc not found: {cam2rpc_arg}")
    for c in ["cam2rpc", "/home/developer/StereoPipeline-3.6.0/bin/cam2rpc"]:
        found = shutil.which(c)
        if found:
            return found
    raise RuntimeError("cam2rpc not found. Add to PATH or pass --cam2rpc-bin.")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="RPC-guided AOI tiling for KH-9 mosaics (self-contained)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # From sub16 refined camera (infers full-res automatically):\n"
            "  python rpc_mosaic_tiler.py \\\n"
            "    --img-id D3C1213-200366F025 \\\n"
            "    --mosaic data/images/mosaics/.../mosaic.tif \\\n"
            "    --sub16-mosaic data/images/mosaics/.../mosaic_sub16.tif \\\n"
            "    --sub16-camera results_.../cameras/..._sub16_refined.tsai \\\n"
            "    --dem results_.../dem/ref_utm.tif \\\n"
            "    --aoi data/aoi/my_aoi.shp \\\n"
            "    --out-dir /tmp/test_rpc_tiler\n\n"
            "  # With pre-existing full-res camera (skips inference):\n"
            "  python rpc_mosaic_tiler.py \\\n"
            "    --img-id D3C1213-200366F025 \\\n"
            "    --mosaic data/images/mosaics/.../mosaic.tif \\\n"
            "    --camera results_.../cameras/..._fullres_refined.tsai \\\n"
            "    --dem results_.../dem/ref_utm.tif \\\n"
            "    --aoi data/aoi/my_aoi.shp \\\n"
            "    --out-dir /tmp/test_rpc_tiler\n"
        ),
    )

    # Image / camera inputs
    ap.add_argument("--img-id", required=True, help="Image ID (e.g. D3C1213-200366F025)")
    ap.add_argument("--mosaic", required=True, type=Path, help="Full-resolution mosaic TIF")

    cam_group = ap.add_argument_group("Camera (choose one)")
    cam_group.add_argument("--camera", type=Path, default=None,
                           help="Pre-existing full-resolution refined TSAI camera (skips inference)")
    cam_group.add_argument("--sub16-camera", type=Path, default=None,
                           help="Sub16 refined TSAI camera (will infer full-res from it)")
    cam_group.add_argument("--sub16-mosaic", type=Path, default=None,
                           help="Sub16 mosaic TIF (required with --sub16-camera)")

    # DEM / AOI
    ap.add_argument("--dem", required=True, type=Path, help="Reference DEM (ellipsoidal HAE)")
    ap.add_argument("--aoi", required=True, type=Path, help="AOI vector (shapefile/geojson)")
    ap.add_argument("--aoi-layer", default=None, help="Layer name within AOI vector")

    # Output
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory")

    # Tiling params
    ap.add_argument("--buffer-m", type=float, default=BUFFER_M_DEF,
                    help=f"AOI buffer in metres (default: {BUFFER_M_DEF})")
    ap.add_argument("--max-tile-km", type=float, default=MAX_TILE_KM_DEF,
                    help=f"Max tile width in km (default: {MAX_TILE_KM_DEF})")

    # Tool paths
    ap.add_argument("--cam2rpc-bin", default=None)
    ap.add_argument("--gdalinfo-bin", default="gdalinfo")
    ap.add_argument("--gdaltransform-bin", default="gdaltransform")
    ap.add_argument("--gdal-translate-bin", default="gdal_translate")

    # Flags
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Skip steps whose outputs already exist")

    args = ap.parse_args()

    # ── Validate camera args ─────────────────────────────────────
    if args.camera is None and args.sub16_camera is None:
        ap.error("Provide either --camera (full-res) or --sub16-camera + --sub16-mosaic.")
    if args.sub16_camera is not None and args.sub16_mosaic is None:
        ap.error("--sub16-mosaic is required when using --sub16-camera.")
    if args.camera is not None and args.sub16_camera is not None:
        _warn("Both --camera and --sub16-camera given. Using --camera (full-res), ignoring sub16.")
        args.sub16_camera = None
        args.sub16_mosaic = None

    cam2rpc_bin = _resolve_cam2rpc(args.cam2rpc_bin)

    # ── Banner ───────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  RPC-Guided AOI Mosaic Tiler")
    print("=" * 60)
    _ok(f"Image ID:       {args.img_id}")
    _ok(f"Mosaic:         {args.mosaic}")
    if args.camera:
        _ok(f"Camera:         {args.camera} (full-res)")
    else:
        _ok(f"Sub16 camera:   {args.sub16_camera}")
        _ok(f"Sub16 mosaic:   {args.sub16_mosaic}")
    _ok(f"DEM:            {args.dem}")
    _ok(f"AOI:            {args.aoi}")
    _ok(f"Output:         {args.out_dir}")
    _ok(f"Buffer:         {args.buffer_m:.0f} m")
    _ok(f"Max tile:       {args.max_tile_km:.0f} km")
    _ok(f"cam2rpc:        {cam2rpc_bin}")
    print()

    # ── Validate inputs exist ────────────────────────────────────
    checks = [(args.mosaic, "Mosaic"), (args.dem, "DEM"), (args.aoi, "AOI")]
    if args.camera:
        checks.append((args.camera, "Camera"))
    else:
        checks.append((args.sub16_camera, "Sub16 camera"))
        checks.append((args.sub16_mosaic, "Sub16 mosaic"))
    for p, label in checks:
        if not p.exists():
            raise RuntimeError(f"{label} not found: {p}")

    img_w, img_h = image_dims(args.mosaic)
    _ok(f"Mosaic dimensions: {img_w} x {img_h}")

    # ── Dirs ─────────────────────────────────────────────────────
    images_dir = args.out_dir / "NITF_Images"
    fp_dir = args.out_dir / "NITF_footprints"
    cam_dir = args.out_dir / "cameras"
    tmp_dir = args.out_dir / "tmp_rpc"
    for d in [images_dir, fp_dir, cam_dir, tmp_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Step 0: Infer full-res camera if needed ──────────────────
    if args.camera:
        fullres_cam = args.camera
    else:
        _section("Step 0: Infer full-resolution camera from sub16")
        fullres_cam = cam_dir / f"{args.img_id}_fullres_refined.tsai"
        if args.resume and fullres_cam.exists():
            _ok(f"Resume: reusing {fullres_cam.name}")
        else:
            infer_fullres_camera(
                refined_sub16_cam=args.sub16_camera,
                sub16_img=args.sub16_mosaic,
                full_img=args.mosaic,
                out_cam=fullres_cam,
            )

    # ── Step 1: Full-mosaic RPC ──────────────────────────────────
    _section("Step 1: Compute full-mosaic RPC")

    rpc_xml = cam_dir / f"{args.img_id}_fullmosaic_rpc.xml"
    rpc_tif = rpc_xml.with_suffix(".tif")

    if args.resume and rpc_tif.exists() and rpc_tif.stat().st_size > 0:
        _ok(f"Resume: reusing existing full-mosaic RPC: {rpc_tif.name}")
    else:
        rpc_tif = compute_fullmosaic_rpc(
            cam2rpc_bin, args.mosaic, fullres_cam, args.dem,
            rpc_xml, dry_run=args.dry_run,
        )

    # ── Step 2: AOI → pixel bounds ───────────────────────────────
    _section("Step 2: Project AOI to pixel space via inverse RPC")

    aoi_geom, aoi_srs = _read_union_aoi(args.aoi, args.aoi_layer)
    ll_srs = osr.SpatialReference()
    ll_srs.ImportFromEPSG(4326)
    _set_traditional_axis(ll_srs)
    aoi_ll = _transform_geometry(aoi_geom, aoi_srs, ll_srs)

    xoff, yoff, xsize, ysize = aoi_to_pixel_bounds(
        args.gdaltransform_bin, rpc_tif,
        aoi_ll, args.dem,
        buffer_m=args.buffer_m,
        img_w=img_w, img_h=img_h,
    )

    # GSD from RPC metadata
    rpc_ds = gdal.Open(str(rpc_tif), gdal.GA_ReadOnly)
    rpc_md = rpc_ds.GetMetadata("RPC") if rpc_ds else {}
    rpc_ds = None
    lon_scale = float(rpc_md.get("LONG_SCALE", 2.0))
    samp_scale = float(rpc_md.get("SAMP_SCALE", img_w / 2))
    lat_off = float(rpc_md.get("LAT_OFF", 41.0))
    deg_per_px = lon_scale / samp_scale
    gsd_m = deg_per_px * 111_000 * math.cos(math.radians(lat_off))
    max_tile_px = int(math.floor(args.max_tile_km * 1000.0 / gsd_m))
    _ok(f"Estimated GSD: {gsd_m:.3f} m/px -> max_tile_px = {max_tile_px}")

    # ── Step 3: Compute tiles ────────────────────────────────────
    _section("Step 3: Compute tiles")

    tiles = compute_tiles(xoff, yoff, xsize, ysize, max_tile_px, img_w, img_h)
    aoi_name = args.aoi.stem

    for i, (tx, ty, tw, th) in enumerate(tiles, 1):
        _ok(f"  tile {i}/{len(tiles)}: px x={tx}:{tx+tw} ({tw}px ~{tw*gsd_m/1000:.1f} km)")

    # ── Step 4: Chip + NITF per tile ─────────────────────────────
    _section("Step 4: Build per-tile NITF RPC00B")

    success = 0
    failed = 0
    for i, (tx, ty, tw, th) in enumerate(tiles, 1):
        tile_name = f"{args.img_id}__{aoi_name}" if len(tiles) == 1 else f"{args.img_id}__{aoi_name}_tile{i}"
        tile_ntf = images_dir / f"{tile_name}_rpc00b.ntf"
        tile_shp = fp_dir / f"{tile_name}_rpc00b.shp"

        if args.resume and tile_ntf.exists() and tile_ntf.stat().st_size > 0:
            _ok(f"Resume: skipping existing {tile_ntf.name}")
            success += 1
            continue

        try:
            result = chip_and_build_ntf(
                cam2rpc_bin=cam2rpc_bin,
                gdalinfo_bin=args.gdalinfo_bin,
                gdaltransform_bin=args.gdaltransform_bin,
                gdal_translate_bin=args.gdal_translate_bin,
                mosaic=args.mosaic,
                fullres_camera=fullres_cam,
                dem=args.dem,
                tile_window=(tx, ty, tw, th),
                tile_name=tile_name,
                img_w=img_w,
                img_h=img_h,
                out_dir=images_dir,
                cam_dir=cam_dir,
                tmp_dir=tmp_dir,
                dry_run=args.dry_run,
            )
            if result:
                ntf_path, corners = result
                write_footprint_shp(tile_shp, tile_name, corners)
                success += 1
            else:
                failed += 1
        except Exception as e:
            _err(f"Failed tile {i}: {e}")
            failed += 1

    # ── Cleanup tmp ──────────────────────────────────────────────
    if tmp_dir.exists():
        try:
            remaining = list(tmp_dir.iterdir())
            if not remaining:
                tmp_dir.rmdir()
        except OSError:
            pass

    # ── Summary ──────────────────────────────────────────────────
    print()
    print("=" * 60)
    _ok(f"Done. ✅ processed={success} ❌ failed={failed}")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
