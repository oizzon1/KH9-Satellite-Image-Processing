#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORTHOS_DIR = Path('/mnt/d/Work/KH9_BaseMaps_GR/Orthos')
# Supported raster extensions for basemap / ortho discovery.
BASEMAP_EXTS = {'.tif', '.tiff', '.jp2', '.ecw', '.vrt', '.img'}
DEFAULT_OUT_DIR = Path('/mnt/d/Work/KH9_BaseMaps_GR/kh_refined_ortho_QC')
DEFAULT_ESRI_WMTS = 'https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/WMTS/1.0.0/WMTSCapabilities.xml'
AOI_NO_OVERLAP_MSG = 'NO SPATIAL OVERLAP BETWEEN AOI AND ORTHO. PLEASE CHECK AOI'

CLR_RESET = "\033[0m"
CLR_BLUE = "\033[1;34m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"


def _ts() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _section(title: str) -> None:
    bar = '=' * max(24, len(title) + 4)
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


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def srs_from_epsg(epsg: int) -> osr.SpatialReference:
    s = osr.SpatialReference()
    s.ImportFromEPSG(int(epsg))
    try:
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    return s


def srs_from_wkt(wkt: str) -> Optional[osr.SpatialReference]:
    if not wkt or not wkt.strip():
        return None
    s = osr.SpatialReference()
    s.ImportFromWkt(wkt)
    try:
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    return s


def get_epsg_code(srs: Optional[osr.SpatialReference]) -> Optional[int]:
    if srs is None:
        return None
    out = srs.Clone()
    try:
        out.AutoIdentifyEPSG()
    except Exception:
        pass
    for key in (None, 'PROJCS', 'GEOGCS'):
        try:
            v = out.GetAuthorityCode(key)
            if v:
                return int(v)
        except Exception:
            pass
    # Fallback for ERDAS IMG BOUNDCRS cases where authority is dropped but
    # projection is clearly EGSA87 / Greek Grid.
    try:
        n0 = (out.GetName() or '').upper()
        n1 = (out.GetAttrValue('PROJCS') or '').upper()
        n2 = (out.GetAttrValue('GEOGCS') or '').upper()
        txt = f'{n0} {n1} {n2}'
        if 'EGSA87' in txt or 'GREEK GRID' in txt:
            return 2100
    except Exception:
        pass
    return None


def geom_from_raster_bounds(gt: Tuple[float, float, float, float, float, float], w: int, h: int) -> ogr.Geometry:
    def px_to_xy(col: float, row: float) -> Tuple[float, float]:
        x = gt[0] + col * gt[1] + row * gt[2]
        y = gt[3] + col * gt[4] + row * gt[5]
        return x, y

    corners = [
        px_to_xy(0, 0),
        px_to_xy(w, 0),
        px_to_xy(w, h),
        px_to_xy(0, h),
        px_to_xy(0, 0),
    ]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in corners:
        ring.AddPoint(float(x), float(y))
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly


def transform_geom(geom: ogr.Geometry, src_srs: osr.SpatialReference, dst_srs: osr.SpatialReference) -> ogr.Geometry:
    g = geom.Clone()
    ct = osr.CoordinateTransformation(src_srs, dst_srs)
    g.Transform(ct)
    return g


def load_aoi_union(path: Path, layer_name: Optional[str]) -> Tuple[ogr.Geometry, Optional[osr.SpatialReference], str]:
    ds = ogr.Open(str(path), 0)
    if ds is None:
        raise RuntimeError(f'Failed to open AOI: {path}')
    if layer_name:
        lyr = ds.GetLayerByName(layer_name)
    else:
        lyr = ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError(f'Failed to open AOI layer from {path}')

    srs = lyr.GetSpatialRef()
    g_union = None
    count = 0
    for feat in lyr:
        g = feat.GetGeometryRef()
        if g is None or g.IsEmpty():
            continue
        gg = g.Clone()
        if not gg.IsValid():
            gg = gg.Buffer(0)
        if gg is None or gg.IsEmpty():
            continue
        g_union = gg if g_union is None else g_union.Union(gg)
        count += 1

    if g_union is None or g_union.IsEmpty():
        raise RuntimeError(f'AOI has no valid geometry: {path}')

    return g_union, srs, f'{Path(path).name}:{lyr.GetName()} ({count} feature(s))'


def sample_valid_fraction(ds: gdal.Dataset, max_size: int) -> float:
    w = ds.RasterXSize
    h = ds.RasterYSize
    if w <= 0 or h <= 0:
        return 0.0

    out_w = min(max_size, w)
    out_h = min(max_size, h)
    tmp = gdal.Translate(
        '',
        ds,
        format='MEM',
        width=out_w,
        height=out_h,
        resampleAlg='nearest',
    )
    if tmp is None:
        return 0.0

    n_bands = tmp.RasterCount
    if n_bands <= 0:
        return 0.0

    alpha = None
    for i in range(1, n_bands + 1):
        b = tmp.GetRasterBand(i)
        if b.GetColorInterpretation() == gdal.GCI_AlphaBand:
            alpha = b
            break

    if alpha is not None:
        arr = alpha.ReadAsArray()
        if arr is None:
            return 0.0
        valid = np.count_nonzero(arr > 0)
        return float(valid) / float(arr.size)

    b1 = tmp.GetRasterBand(1)
    arr = b1.ReadAsArray()
    if arr is None:
        return 0.0
    nodata = b1.GetNoDataValue()
    if nodata is None:
        return 1.0
    valid = np.count_nonzero(arr != nodata)
    return float(valid) / float(arr.size)


def _open_wmts_source(service_url: str) -> Optional[gdal.Dataset]:
    url = service_url.strip()
    if not url:
        return None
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
        if int(ds.RasterCount) == 0:
            md = ds.GetMetadata("SUBDATASETS") or {}
            names = [v for k, v in md.items() if k.endswith("_NAME")]
            picked = None
            for n in names:
                if "world_imagery" in n.lower():
                    picked = n
                    break
            if picked is None and names:
                picked = names[0]
            if picked:
                try:
                    sub = gdal.Open(picked, gdal.GA_ReadOnly)
                except Exception:
                    sub = None
                if sub is not None and int(sub.RasterCount) >= 1:
                    return sub
            continue
        return ds
    return None


def _open_basemap_dataset(basemap_path: Optional[Path], esri_url: Optional[str]) -> Tuple[Optional[gdal.Dataset], str]:
    if basemap_path is not None:
        ds = gdal.Open(str(basemap_path), gdal.GA_ReadOnly)
        return ds, str(basemap_path)
    if esri_url:
        ds = _open_wmts_source(esri_url)
        return ds, f'ESRI_World_Imagery_WMTS:{esri_url}'
    return None, ''


def validate_basemap(basemap_path: Optional[Path], esri_url: Optional[str]) -> Tuple[bool, str]:
    """Check that a basemap source can be opened by GDAL and has valid geometry."""
    if basemap_path is not None and not basemap_path.is_file():
        return False, f'File does not exist: {basemap_path}'
    ds, label = _open_basemap_dataset(basemap_path, esri_url)
    if ds is None:
        return False, f'GDAL cannot open basemap source: {label or "None"}'
    if ds.RasterXSize <= 0 or ds.RasterYSize <= 0:
        return False, f'Basemap has invalid dimensions: {ds.RasterXSize}x{ds.RasterYSize} ({label})'
    gt = ds.GetGeoTransform(can_return_null=True)
    if gt is None:
        return False, 'Basemap has no geotransform.'
    proj = ds.GetProjectionRef() or ''
    srs = srs_from_wkt(proj)
    if srs is None:
        return False, 'Basemap has no CRS.'
    if basemap_path is None:
        # Web WMTS is a dynamic/global source; size is not meaningful for local QC.
        return True, f'ESRI_World_Imagery_WMTS (dynamic source, EPSG:{get_epsg_code(srs) or "?"})'
    name = basemap_path.name
    return True, f'{name} ({ds.RasterXSize}x{ds.RasterYSize}, EPSG:{get_epsg_code(srs) or "?"})'


def _band_data_and_valid_mask(ds: gdal.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    if ds.RasterCount < 1:
        raise RuntimeError('Raster has no bands.')
    b1 = ds.GetRasterBand(1)
    arr = b1.ReadAsArray().astype(np.float32, copy=False)
    if arr is None:
        raise RuntimeError('Failed to read raster band.')

    valid = np.isfinite(arr)
    nodata = b1.GetNoDataValue()
    if nodata is not None:
        valid &= (arr != float(nodata))

    # Prefer alpha if present.
    alpha = None
    for i in range(1, ds.RasterCount + 1):
        b = ds.GetRasterBand(i)
        if b.GetColorInterpretation() == gdal.GCI_AlphaBand:
            alpha = b
            break
    if alpha is not None:
        a = alpha.ReadAsArray()
        if a is not None:
            valid &= (a > 0)

    return arr, valid


def _akaze_match(
    arr_o: np.ndarray,
    arr_b: np.ndarray,
    mask_o: np.ndarray,
    mask_b: np.ndarray,
    max_features: int = 10000,
    ratio_thresh: float = 0.75,
    ransac_reproj: float = 5.0,
) -> List[Tuple[float, float, float, float]]:
    """Detect AKAZE features and match between ortho and basemap.

    Returns list of (x_ortho, y_ortho, x_base, y_base) in pixel coords
    of the common-grid arrays, after RANSAC geometric filtering.
    """
    # Convert to uint8 for OpenCV.
    def _to_u8(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        a = arr.copy()
        a[~mask] = np.nan
        lo = float(np.nanpercentile(a[mask], 1)) if np.any(mask) else 0.0
        hi = float(np.nanpercentile(a[mask], 99)) if np.any(mask) else 1.0
        if hi - lo < 1e-6:
            hi = lo + 1.0
        a = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255)
        a[~mask] = 0
        return a.astype(np.uint8)

    img_o = _to_u8(arr_o, mask_o)
    img_b = _to_u8(arr_b, mask_b)

    # Mask: OpenCV expects 255=valid, 0=invalid.
    cv_mask_o = (mask_o.astype(np.uint8)) * 255
    cv_mask_b = (mask_b.astype(np.uint8)) * 255

    # Erode masks slightly so keypoints aren't on nodata edges.
    kernel = np.ones((5, 5), np.uint8)
    cv_mask_o = cv2.erode(cv_mask_o, kernel)
    cv_mask_b = cv2.erode(cv_mask_b, kernel)

    akaze = cv2.AKAZE_create()
    kp_o, desc_o = akaze.detectAndCompute(img_o, cv_mask_o)
    kp_b, desc_b = akaze.detectAndCompute(img_b, cv_mask_b)

    if desc_o is None or desc_b is None or len(kp_o) < 4 or len(kp_b) < 4:
        return []

    # Brute-force match with Hamming distance + Lowe's ratio test.
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(desc_o, desc_b, k=2)

    good = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    if len(good) < 4:
        return []

    pts_o = np.array([kp_o[m.queryIdx].pt for m in good], dtype=np.float64)
    pts_b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64)

    # RANSAC geometric filter (affine model — handles local rotation/scale).
    _, inlier_mask = cv2.estimateAffinePartial2D(
        pts_o, pts_b, method=cv2.RANSAC, ransacReprojThreshold=ransac_reproj,
    )
    if inlier_mask is None:
        return []

    inliers = inlier_mask.ravel().astype(bool)
    pts_o = pts_o[inliers]
    pts_b = pts_b[inliers]

    result = []
    for (xo, yo), (xb, yb) in zip(pts_o, pts_b):
        result.append((float(xo), float(yo), float(xb), float(yb)))
    return result


def _compute_common_bounds(
    ds_ortho: gdal.Dataset,
    ds_base: gdal.Dataset,
    target_srs: osr.SpatialReference,
    aoi_union: Optional[ogr.Geometry],
    aoi_srs: Optional[osr.SpatialReference],
    basemap_is_dynamic_web: bool = False,
) -> Optional[Tuple[float, float, float, float]]:
    """Compute intersection bounds in target CRS.  Logs CRS/extent warnings."""
    def fp_for(ds: gdal.Dataset, label: str) -> Tuple[ogr.Geometry, osr.SpatialReference]:
        gt = ds.GetGeoTransform(can_return_null=True)
        if gt is None:
            raise RuntimeError(f'{label}: missing geotransform.')
        proj = ds.GetProjectionRef() or ''
        srs = srs_from_wkt(proj)
        if srs is None:
            raise RuntimeError(f'{label}: missing CRS.')
        fp = geom_from_raster_bounds(gt, ds.RasterXSize, ds.RasterYSize)
        return fp, srs

    fp_o, srs_o = fp_for(ds_ortho, 'ortho')
    fp_b, srs_b = fp_for(ds_base, 'basemap')

    # CRS comparison — warn + on-the-fly reproject when they differ.
    epsg_o = get_epsg_code(srs_o)
    epsg_b = get_epsg_code(srs_b)
    target_epsg_code = get_epsg_code(target_srs)
    if not srs_o.IsSame(srs_b):
        _warn(
            f'CRS mismatch: ortho EPSG:{epsg_o or "?"} vs basemap EPSG:{epsg_b or "?"}. '
            f'Both will be reprojected on-the-fly to EPSG:{target_epsg_code or "?"} for comparison.'
        )
    elif not srs_o.IsSame(target_srs):
        _step(
            f'Ortho+basemap CRS EPSG:{epsg_o or "?"} differs from target EPSG:{target_epsg_code or "?"}. '
            f'Reprojecting to target CRS for QC grid.'
        )

    fp_o_tgt = transform_geom(fp_o, srs_o, target_srs)
    area_o = fp_o_tgt.GetArea()
    inter: Optional[ogr.Geometry]

    if basemap_is_dynamic_web:
        _step('Dynamic web basemap mode: requesting basemap only for ortho/AOI extent.')
        inter = fp_o_tgt.Clone()
    else:
        fp_b_tgt: Optional[ogr.Geometry] = None
        try:
            fp_b_tgt = transform_geom(fp_b, srs_b, target_srs)
        except Exception:
            fp_b_tgt = None

        if fp_b_tgt is None or fp_b_tgt.IsEmpty() or fp_b_tgt.GetArea() <= 0:
            _warn(
                'Basemap footprint cannot be reliably transformed to target CRS. '
                'Using ortho/AOI bounds directly for QC.'
            )
            inter = fp_o_tgt.Clone()
        else:
            inter = fp_o_tgt.Intersection(fp_b_tgt)
            if inter is None or inter.IsEmpty() or inter.GetArea() <= 0:
                return None

            inter_area = inter.GetArea()
            ortho_covered_pct = (inter_area / area_o * 100.0) if area_o > 0 else 0.0
            if ortho_covered_pct < 99.5:
                _warn(
                    f'Extents differ: basemap covers {ortho_covered_pct:.1f}% of ortho area. '
                    f'QC will use intersection only.'
                )
            else:
                _ok(f'Basemap fully covers ortho extent ({ortho_covered_pct:.1f}%).')

    if aoi_union is not None and aoi_srs is not None:
        if aoi_srs.IsSame(target_srs):
            aoi_tgt = aoi_union.Clone()
        else:
            aoi_tgt = transform_geom(aoi_union, aoi_srs, target_srs)
        inter = inter.Intersection(aoi_tgt)
        if inter is None or inter.IsEmpty() or inter.GetArea() <= 0:
            return None
    minx, maxx, miny, maxy = inter.GetEnvelope()
    if minx >= maxx or miny >= maxy:
        return None
    return (float(minx), float(miny), float(maxx), float(maxy))


def compute_auto_qc_metrics(
    ortho_path: Path,
    basemap_path: Optional[Path],
    esri_url: Optional[str],
    target_epsg: int,
    aoi_union: Optional[ogr.Geometry],
    aoi_srs: Optional[osr.SpatialReference],
    max_shift_m: float,
    target_res_m: Optional[float],
    ratio_thresh: float,
    ransac_reproj: float,
    out_matches_xls: Path,
    out_points_shp: Path,
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    ds_o = gdal.Open(str(ortho_path), gdal.GA_ReadOnly)
    ds_b, basemap_label = _open_basemap_dataset(basemap_path, esri_url)
    if ds_o is None:
        return None, f'Failed to open ortho for QC: {ortho_path}'
    if ds_b is None:
        return None, f'Failed to open basemap for QC: {basemap_label or basemap_path}'

    target_srs = srs_from_epsg(target_epsg)
    basemap_is_dynamic_web = basemap_path is None and bool(esri_url)
    bounds = _compute_common_bounds(
        ds_o,
        ds_b,
        target_srs,
        aoi_union,
        aoi_srs,
        basemap_is_dynamic_web=basemap_is_dynamic_web,
    )
    if bounds is None:
        return None, 'No common overlap between ortho and basemap (after AOI clip).'

    base_gt = ds_b.GetGeoTransform(can_return_null=True)
    if base_gt is None:
        return None, 'Basemap missing geotransform.'
    base_res = abs(float(base_gt[1])) if abs(float(base_gt[1])) > 0 else 10.0
    res_m = float(target_res_m) if target_res_m and target_res_m > 0 else base_res

    warp_kwargs = dict(
        format='MEM',
        dstSRS=f'EPSG:{target_epsg}',
        outputBounds=bounds,
        xRes=res_m,
        yRes=res_m,
        resampleAlg='bilinear',
        multithread=True,
        dstAlpha=True,
        errorThreshold=0.0,
    )
    w_o = gdal.Warp('', ds_o, **warp_kwargs)
    w_b = gdal.Warp('', ds_b, **warp_kwargs)
    if w_o is None or w_b is None:
        return None, 'Failed to warp ortho/basemap to common grid for QC.'

    arr_o, mask_o = _band_data_and_valid_mask(w_o)
    arr_b, mask_b = _band_data_and_valid_mask(w_b)
    if arr_o.shape != arr_b.shape:
        return None, 'Warped ortho/basemap shape mismatch.'
    h, w = arr_o.shape
    if h < 32 or w < 32:
        return None, 'Common overlap too small for feature matching.'

    gt = w_o.GetGeoTransform(can_return_null=True)
    if gt is None:
        return None, 'Missing geotransform in warped QC grid.'

    _step(f'  AKAZE feature matching (grid {w}x{h} @ {res_m:.1f} m/px)')

    matches = _akaze_match(
        arr_o, arr_b, mask_o, mask_b,
        ratio_thresh=ratio_thresh,
        ransac_reproj=ransac_reproj,
    )

    if not matches:
        return None, 'AKAZE matching produced no inlier correspondences.'

    _ok(f'  AKAZE inliers: {len(matches)}')

    max_shift_px = max_shift_m / max(res_m, 1e-9)
    rows: List[Dict[str, float]] = []
    dx_vals: List[float] = []
    dy_vals: List[float] = []
    r_vals: List[float] = []

    for xo_px, yo_px, xb_px, yb_px in matches:
        dx_px = xb_px - xo_px
        dy_px = yb_px - yo_px
        if abs(dx_px) > max_shift_px or abs(dy_px) > max_shift_px:
            continue

        dx_m = dx_px * res_m
        dy_m = dy_px * res_m
        r_m = math.hypot(dx_m, dy_m)

        # Map ortho keypoint pixel to projected coordinates.
        x_map = gt[0] + (xo_px + 0.5) * gt[1] + (yo_px + 0.5) * gt[2]
        y_map = gt[3] + (xo_px + 0.5) * gt[4] + (yo_px + 0.5) * gt[5]

        rows.append(
            {
                'x_2100': float(x_map),
                'y_2100': float(y_map),
                'dx_px': float(dx_px),
                'dy_px': float(dy_px),
                'dx_m': float(dx_m),
                'dy_m': float(dy_m),
                'radial_m': float(r_m),
            }
        )
        dx_vals.append(dx_m)
        dy_vals.append(dy_m)
        r_vals.append(r_m)

    out_matches_xls.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ['x_2100', 'y_2100', 'dx_px', 'dy_px', 'dx_m', 'dy_m', 'radial_m']
    write_xlsx(out_matches_xls, fieldnames, rows)
    write_qc_points_shapefile(out_points_shp, rows, epsg=target_epsg)

    if not r_vals:
        return None, 'No matches survived max-shift filter for CE90/RMSE.'

    dx_arr = np.array(dx_vals, dtype=np.float64)
    dy_arr = np.array(dy_vals, dtype=np.float64)
    rr_arr = np.array(r_vals, dtype=np.float64)
    metrics = {
        'match_count': float(rr_arr.size),
        'mean_dx_m': float(np.mean(dx_arr)),
        'mean_dy_m': float(np.mean(dy_arr)),
        'rmse_x_m': float(np.sqrt(np.mean(dx_arr ** 2))),
        'rmse_y_m': float(np.sqrt(np.mean(dy_arr ** 2))),
        'rmse_r_m': float(np.sqrt(np.mean(rr_arr ** 2))),
        'ce90_m': float(np.percentile(rr_arr, 90)),
        'median_r_m': float(np.median(rr_arr)),
        'p95_r_m': float(np.percentile(rr_arr, 95)),
        'target_res_m': float(res_m),
    }
    return metrics, None


def _xlsx_col_name(idx1: int) -> str:
    out = ''
    n = idx1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _xml_escape(s: str) -> str:
    return (
        s.replace('&', '&amp;')
        .replace('<', '&lt;')
        .replace('>', '&gt;')
        .replace('\"', '&quot;')
        .replace("'", '&apos;')
    )


def write_xlsx(path: Path, headers: List[str], rows: List[Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers_esc = [_xml_escape(str(h)) for h in headers]

    sheet_rows: List[str] = []
    header_cells: List[str] = []
    for ci, h in enumerate(headers_esc, start=1):
        ref = f'{_xlsx_col_name(ci)}1'
        header_cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{h}</t></is></c>')
    sheet_rows.append(f'<row r="1">{"".join(header_cells)}</row>')

    for ri, row in enumerate(rows, start=2):
        cells: List[str] = []
        for ci, h in enumerate(headers, start=1):
            ref = f'{_xlsx_col_name(ci)}{ri}'
            v = row.get(h, '')
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                txt = _xml_escape(str(v))
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{txt}</t></is></c>')
        sheet_rows.append(f'<row r="{ri}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData>'
        '</worksheet>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )
    rels_root = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="matches" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        '</Relationships>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf/></cellStyleXfs>'
        '<cellXfs count="1"><xf xfId="0"/></cellXfs>'
        '</styleSheet>'
    )
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', content_types)
        zf.writestr('_rels/.rels', rels_root)
        zf.writestr('xl/workbook.xml', workbook_xml)
        zf.writestr('xl/_rels/workbook.xml.rels', workbook_rels)
        zf.writestr('xl/worksheets/sheet1.xml', sheet_xml)
        zf.writestr('xl/styles.xml', styles_xml)


def write_qc_points_shapefile(path: Path, rows: List[Dict[str, float]], epsg: int = 2100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName('ESRI Shapefile')
    if drv is None:
        raise RuntimeError('OGR ESRI Shapefile driver is unavailable.')
    if path.exists():
        drv.DeleteDataSource(str(path))
    ds = drv.CreateDataSource(str(path))
    if ds is None:
        raise RuntimeError(f'Failed creating shapefile datasource: {path}')

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(int(epsg))
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass

    layer = ds.CreateLayer(path.stem, srs, ogr.wkbPoint)
    if layer is None:
        ds = None
        raise RuntimeError(f'Failed creating layer in shapefile: {path}')

    fields = [
        ('name', ogr.OFTString, 32),
        ('role', ogr.OFTString, 8),
        ('pair_id', ogr.OFTInteger, 0),
        ('x_2100', ogr.OFTReal, 0),
        ('y_2100', ogr.OFTReal, 0),
        ('dx_m', ogr.OFTReal, 0),
        ('dy_m', ogr.OFTReal, 0),
        ('radial_m', ogr.OFTReal, 0),
    ]
    for nm, ftype, width in fields:
        fd = ogr.FieldDefn(nm, ftype)
        if width > 0:
            fd.SetWidth(width)
        layer.CreateField(fd)

    def _add_point(name: str, role: str, pair_id: int, x: float, y: float, dx: float, dy: float, r: float) -> None:
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField('name', name)
        feat.SetField('role', role)
        feat.SetField('pair_id', int(pair_id))
        feat.SetField('x_2100', float(x))
        feat.SetField('y_2100', float(y))
        feat.SetField('dx_m', float(dx))
        feat.SetField('dy_m', float(dy))
        feat.SetField('radial_m', float(r))
        g = ogr.Geometry(ogr.wkbPoint)
        g.AddPoint(float(x), float(y))
        feat.SetGeometry(g)
        layer.CreateFeature(feat)
        feat = None

    for i, row in enumerate(rows, start=1):
        x_orth = float(row['x_2100'])
        y_orth = float(row['y_2100'])
        dx_m = float(row['dx_m'])
        dy_m = float(row['dy_m'])
        r_m = float(row['radial_m'])
        x_ref = x_orth + dx_m
        y_ref = y_orth + dy_m
        _add_point(f'ORTH{i}', 'ORTH', i, x_orth, y_orth, dx_m, dy_m, r_m)
        _add_point(f'REF{i}', 'REF', i, x_ref, y_ref, dx_m, dy_m, r_m)

    ds = None


@dataclass
class OrthoRecord:
    name: str
    path: str
    status: str
    accepted_for_tiling: bool
    width: int
    height: int
    bands: int
    epsg: Optional[int]
    crs_name: str
    pixel_size_x: float
    pixel_size_y: float
    rot_x: float
    rot_y: float
    valid_fraction: float
    aoi_intersection_fraction: Optional[float]
    max_overlap_fraction: float
    qc_basemap_path: str
    qc_match_csv: str
    qc_match_xls: str
    qc_points_shp: str
    qc_match_count: Optional[int]
    rmse_x_m: Optional[float]
    rmse_y_m: Optional[float]
    rmse_r_m: Optional[float]
    ce90_m: Optional[float]
    issues: List[str]
    warnings: List[str]
    recommended_action: str


def collect_orthos(orthos_dir: Path, explicit: List[Path]) -> List[Path]:
    out: List[Path] = []
    seen = set()

    for p in explicit:
        rp = p.resolve()
        if rp.is_file() and rp not in seen:
            out.append(rp)
            seen.add(rp)

    if orthos_dir.is_dir():
        exts = {'.tif', '.tiff', '.jp2', '.vrt', '.ecw', '.img'}
        for p in sorted(orthos_dir.rglob('*')):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            rp = p.resolve()
            if rp not in seen:
                out.append(rp)
                seen.add(rp)
    return out


def classify_record(rec: OrthoRecord) -> None:
    if rec.issues:
        rec.status = 'FAIL'
        rec.accepted_for_tiling = False
        rec.recommended_action = 'Fix critical issues before delivery tiling.'
        return

    if rec.aoi_intersection_fraction is not None and rec.aoi_intersection_fraction <= 0.0:
        rec.status = 'WARN'
        rec.accepted_for_tiling = False
        rec.recommended_action = 'No AOI overlap; skip for current AOI.'
        return

    if rec.valid_fraction <= 0.01:
        rec.status = 'WARN'
        rec.accepted_for_tiling = False
        rec.recommended_action = 'Mostly nodata/empty; inspect before tiling.'
        return

    if rec.warnings:
        rec.status = 'WARN'
        rec.accepted_for_tiling = True
        rec.recommended_action = 'Usable with caution; review warnings.'
        return

    rec.status = 'PASS'
    rec.accepted_for_tiling = True
    rec.recommended_action = 'Ready for D2 tiling.'


def write_reports(out_dir: Path, records: List[OrthoRecord], expected_epsg: int) -> None:
    ensure_dir(out_dir)
    csv_path = out_dir / 'd1_ortho_validation.csv'
    json_path = out_dir / 'd1_ortho_validation.json'
    md_path = out_dir / 'd1_ortho_validation.md'
    accepted_txt = out_dir / 'd1_accepted_orthos.txt'

    headers = [
        'name', 'path', 'status', 'accepted_for_tiling', 'width', 'height', 'bands',
        'epsg', 'crs_name', 'pixel_size_x', 'pixel_size_y', 'rot_x', 'rot_y',
        'valid_fraction', 'aoi_intersection_fraction', 'max_overlap_fraction',
        'qc_basemap_path', 'qc_match_csv', 'qc_match_xls', 'qc_points_shp', 'qc_match_count', 'rmse_x_m', 'rmse_y_m', 'rmse_r_m', 'ce90_m',
        'issues', 'warnings', 'recommended_action'
    ]

    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in records:
            row = asdict(r)
            row['issues'] = ' | '.join(r.issues)
            row['warnings'] = ' | '.join(r.warnings)
            w.writerow(row)

    summary = {
        'generated_at': datetime.now().isoformat(),
        'expected_epsg': expected_epsg,
        'total': len(records),
        'pass': sum(1 for r in records if r.status == 'PASS'),
        'warn': sum(1 for r in records if r.status == 'WARN'),
        'fail': sum(1 for r in records if r.status == 'FAIL'),
        'accepted_for_tiling': sum(1 for r in records if r.accepted_for_tiling),
        'qc_with_metrics': sum(1 for r in records if r.ce90_m is not None and r.rmse_r_m is not None),
    }

    with json_path.open('w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'records': [asdict(r) for r in records]}, f, indent=2)

    with accepted_txt.open('w', encoding='utf-8') as f:
        for r in records:
            if r.accepted_for_tiling:
                f.write(f"{r.path}\n")

    lines: List[str] = []
    lines.append('# Stage D1 - Ortho Validation Report')
    lines.append('')
    lines.append(f"Generated: {summary['generated_at']}")
    lines.append(f"Expected CRS: EPSG:{expected_epsg}")
    lines.append('')
    lines.append('## Summary')
    lines.append('')
    lines.append(f"- Total: {summary['total']}")
    lines.append(f"- PASS: {summary['pass']}")
    lines.append(f"- WARN: {summary['warn']}")
    lines.append(f"- FAIL: {summary['fail']}")
    lines.append(f"- Accepted for D2: {summary['accepted_for_tiling']}")
    lines.append(f"- Auto QC metrics computed: {summary['qc_with_metrics']}")
    lines.append('')
    lines.append('## Results')
    lines.append('')
    rows_for_table: List[List[str]] = []
    for r in records:
        notes = '; '.join(r.issues + r.warnings) if (r.issues or r.warnings) else ''
        rows_for_table.append(
            [
                r.name,
                r.status,
                '' if r.epsg is None else str(r.epsg),
                '' if r.rmse_x_m is None else f'{r.rmse_x_m:.3f}',
                '' if r.rmse_y_m is None else f'{r.rmse_y_m:.3f}',
                '' if r.rmse_r_m is None else f'{r.rmse_r_m:.3f}',
                '' if r.ce90_m is None else f'{r.ce90_m:.3f}',
                '' if r.qc_match_count is None else str(r.qc_match_count),
                notes,
            ]
        )

    headers_tab = ['Ortho', 'Status', 'EPSG', 'RMSE_X_m', 'RMSE_Y_m', 'RMSE_R_m', 'CE90_m', 'Matches', 'Notes']
    widths = [len(h) for h in headers_tab]
    for row in rows_for_table:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    # Keep report readable in plain text editors.
    widths[-1] = min(max(widths[-1], 20), 120)

    def _fmt_row(vals: List[str]) -> str:
        out_cells: List[str] = []
        for i, val in enumerate(vals):
            v = val
            if i == len(vals) - 1 and len(v) > widths[i]:
                v = v[: widths[i] - 3] + '...'
            out_cells.append(v.ljust(widths[i]))
        return ' | '.join(out_cells)

    lines.append('```text')
    lines.append(_fmt_row(headers_tab))
    lines.append('-+-'.join('-' * w for w in widths))
    for row in rows_for_table:
        lines.append(_fmt_row(row))
    qc_rmse_x = [float(r.rmse_x_m) for r in records if r.rmse_x_m is not None]
    qc_rmse_y = [float(r.rmse_y_m) for r in records if r.rmse_y_m is not None]
    qc_rmse = [float(r.rmse_r_m) for r in records if r.rmse_r_m is not None]
    qc_ce90 = [float(r.ce90_m) for r in records if r.ce90_m is not None]
    if qc_rmse_x or qc_rmse_y or qc_rmse or qc_ce90:
        lines.append('-+-'.join('-' * w for w in widths))
        mean_rmse_x = f'{float(np.mean(np.array(qc_rmse_x, dtype=np.float64))):.3f}' if qc_rmse_x else ''
        mean_rmse_y = f'{float(np.mean(np.array(qc_rmse_y, dtype=np.float64))):.3f}' if qc_rmse_y else ''
        mean_rmse = f'{float(np.mean(np.array(qc_rmse, dtype=np.float64))):.3f}' if qc_rmse else ''
        mean_ce90 = f'{float(np.mean(np.array(qc_ce90, dtype=np.float64))):.3f}' if qc_ce90 else ''
        summary_row = ['MEAN (all validated orthos)', '', '', mean_rmse_x, mean_rmse_y, mean_rmse, mean_ce90, '', '']
        lines.append(_fmt_row(summary_row))
    lines.append('```')

    md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    _ok(f'Wrote CSV report: {csv_path}')
    _ok(f'Wrote JSON report: {json_path}')
    _ok(f'Wrote Markdown report: {md_path}')
    _ok(f'Wrote accepted ortho list: {accepted_txt}')


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Stage D1: Validate orthos before LSO delivery tiling.')
    ap.add_argument('--orthos-dir', default=str(DEFAULT_ORTHOS_DIR), help='Directory with refined orthos.')
    ap.add_argument('--ortho', action='append', default=[], help='Explicit ortho path (repeatable).')
    ap.add_argument('--aoi-path', default=None, help='Optional AOI vector used for overlap checks.')
    ap.add_argument('--aoi-layer', default=None, help='Optional AOI layer name.')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR), help='Output directory for D1 reports.')
    ap.add_argument('--basemap', default=None, help='Reference basemap raster for QC (TIFF/BigTIFF/JP2/ECW/IMG/VRT).')
    ap.add_argument('--esri-basemap', action='store_true', default=False, help='Use ESRI World Imagery WMTS as QC reference basemap.')
    ap.add_argument('--esri-url', default=DEFAULT_ESRI_WMTS, help='ESRI WMTS capabilities URL (used with --esri-basemap).')
    ap.add_argument('--expected-epsg', type=int, default=2100, help='Expected projected CRS EPSG.')
    ap.add_argument('--sample-max-size', type=int, default=1024, help='Downsample size for valid-fraction estimation.')
    ap.add_argument('--max-rotation-abs', type=float, default=1e-7, help='Warn when |GT[2]| or |GT[4]| exceeds this.')
    ap.add_argument('--min-valid-frac', type=float, default=0.01, help='Warn if valid fraction is below this threshold.')
    ap.add_argument('--min-pixel-size', type=float, default=0.05, help='Warn if pixel size is below this value.')
    ap.add_argument('--max-pixel-size', type=float, default=50.0, help='Warn if pixel size is above this value.')
    ap.add_argument('--compute-ce90', dest='compute_ce90', action='store_true', default=True, help='Compute RMSE/CE90 using automatic dense matching.')
    ap.add_argument('--no-compute-ce90', dest='compute_ce90', action='store_false', help='Disable RMSE/CE90 matching step.')
    ap.add_argument('--qc-target-res-m', type=float, default=0.8, help='Target QC grid resolution in meters.')
    ap.add_argument('--qc-max-shift-m', type=float, default=300.0, help='Maximum accepted displacement per match (meters).')
    ap.add_argument('--qc-ratio-thresh', type=float, default=0.75, help='Lowe ratio test threshold for AKAZE matching.')
    ap.add_argument('--qc-ransac-reproj', type=float, default=5.0, help='RANSAC reprojection threshold in pixels for geometric filtering.')
    ap.add_argument('--qc-min-matches', type=int, default=20, help='Minimum matches to accept RMSE/CE90 as reliable.')
    ap.add_argument('--qc-warn-ce90-m', type=float, default=25.0, help='Warn if CE90 exceeds this threshold (meters).')
    args = ap.parse_args(argv)

    orthos_dir = Path(args.orthos_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    basemap_path = Path(args.basemap).resolve() if args.basemap else None
    esri_url = ''.join(str(args.esri_url or '').split()) if args.esri_basemap else None
    explicit = [Path(p).resolve() for p in args.ortho]

    if basemap_path is not None and args.esri_basemap:
        _err('Use either --basemap or --esri-basemap, not both.')
        return 1
    if args.esri_basemap and not esri_url:
        _err('--esri-basemap was set but --esri-url is empty.')
        return 1

    _section('Stage D1 - Ortho Validation')
    _ok(f'Orthos dir: {orthos_dir}')
    _ok(f'Output dir: {out_dir}')
    _ok(f'Expected CRS: EPSG:{args.expected_epsg}')
    _ok(f'Compute CE90/RMSE: {args.compute_ce90}')
    if args.expected_epsg != 2100:
        _warn(f'Expected EPSG set to {args.expected_epsg}. Requested target is EPSG:2100.')
    if args.esri_basemap:
        _ok('QC basemap source: ESRI World Imagery WMTS')
    if args.compute_ce90:
        if basemap_path or args.esri_basemap:
            ok, info = validate_basemap(basemap_path, esri_url)
            if ok:
                _ok(f'Reference basemap: {info}')
            else:
                _err(f'Basemap validation failed: {info}')
                return 1
        else:
            _warn('No --basemap/--esri-basemap provided; CE90/RMSE will be skipped.')

    ortho_paths = collect_orthos(orthos_dir, explicit)
    if not ortho_paths:
        _err('No orthos found to validate.')
        return 1
    _ok(f'Orthos to validate: {len(ortho_paths)}')

    aoi_union = None
    aoi_srs = None
    if args.aoi_path:
        aoi_path = Path(args.aoi_path).resolve()
        if not aoi_path.is_file():
            _err(f'AOI does not exist: {aoi_path}')
            return 1
        aoi_union, aoi_srs, aoi_descr = load_aoi_union(aoi_path, args.aoi_layer)
        _ok(f'Loaded AOI: {aoi_descr}')

    expected_srs = srs_from_epsg(args.expected_epsg)
    matches_dir = out_dir / 'auto_qc_matches'

    records: List[OrthoRecord] = []
    footprints_expected: Dict[str, ogr.Geometry] = {}

    for idx, p in enumerate(ortho_paths, start=1):
        _step(f'[{idx}/{len(ortho_paths)}] Validate {p.name}')
        issues: List[str] = []
        warnings: List[str] = []

        width = 0
        height = 0
        bands = 0
        epsg = None
        crs_name = ''
        px = 0.0
        py = 0.0
        rot_x = 0.0
        rot_y = 0.0
        valid_frac = 0.0
        aoi_frac = None
        max_overlap = 0.0
        qc_basemap_path = ''
        qc_match_csv = ''
        qc_match_xls = ''
        qc_points_shp = ''
        qc_match_count: Optional[int] = None
        rmse_x_m: Optional[float] = None
        rmse_y_m: Optional[float] = None
        rmse_r_m: Optional[float] = None
        ce90_m: Optional[float] = None

        try:
            ds = gdal.Open(str(p), gdal.GA_ReadOnly)
            if ds is None:
                raise RuntimeError('GDAL failed to open raster')

            width = int(ds.RasterXSize)
            height = int(ds.RasterYSize)
            bands = int(ds.RasterCount)
            if width <= 0 or height <= 0 or bands <= 0:
                issues.append('Invalid raster dimensions or band count.')

            gt = ds.GetGeoTransform(can_return_null=True)
            if gt is None:
                issues.append('Missing geotransform.')
                gt = (0, 0, 0, 0, 0, 0)

            proj = ds.GetProjectionRef() or ''
            srs = srs_from_wkt(proj)
            if srs is None:
                issues.append('Missing CRS.')
            else:
                epsg = get_epsg_code(srs)
                crs_name = srs.GetName() or ''

            px = abs(float(gt[1]))
            py = abs(float(gt[5]))
            rot_x = float(gt[2])
            rot_y = float(gt[4])

            if px <= 0 or py <= 0:
                issues.append('Pixel size is zero or negative.')

            if abs(rot_x) > args.max_rotation_abs or abs(rot_y) > args.max_rotation_abs:
                warnings.append(
                    f'Non-negligible rotation/shear in geotransform (GT[2]={rot_x:.3e}, GT[4]={rot_y:.3e}).'
                )

            if px > 0 and (px < args.min_pixel_size or px > args.max_pixel_size):
                warnings.append(
                    f'Pixel size X out of expected range [{args.min_pixel_size}, {args.max_pixel_size}] m: {px:.4f}.'
                )
            if py > 0 and (py < args.min_pixel_size or py > args.max_pixel_size):
                warnings.append(
                    f'Pixel size Y out of expected range [{args.min_pixel_size}, {args.max_pixel_size}] m: {py:.4f}.'
                )

            if epsg is None:
                warnings.append('CRS has no resolvable EPSG authority code.')
            elif epsg != args.expected_epsg:
                warnings.append(f'CRS EPSG mismatch: got {epsg}, expected {args.expected_epsg}.')

            valid_frac = sample_valid_fraction(ds, max_size=args.sample_max_size)
            if valid_frac < args.min_valid_frac:
                warnings.append(
                    f'Low valid-data fraction ({valid_frac:.4f} < {args.min_valid_frac:.4f}).'
                )

            if srs is not None and width > 0 and height > 0:
                fp = geom_from_raster_bounds(gt, width, height)

                try:
                    fp_expected = transform_geom(fp, srs, expected_srs)
                    if fp_expected is not None and not fp_expected.IsEmpty():
                        footprints_expected[str(p)] = fp_expected
                except Exception as ex:
                    warnings.append(f'Failed to transform footprint to expected CRS: {ex}')

                if aoi_union is not None and aoi_srs is not None:
                    try:
                        if srs.IsSame(aoi_srs):
                            aoi_in_raster = aoi_union.Clone()
                        else:
                            aoi_in_raster = transform_geom(aoi_union, aoi_srs, srs)
                        inter = fp.Intersection(aoi_in_raster)
                        fp_area = fp.GetArea() if fp is not None else 0.0
                        inter_area = inter.GetArea() if inter is not None and not inter.IsEmpty() else 0.0
                        aoi_frac = (inter_area / fp_area) if fp_area > 0 else 0.0
                        if inter_area <= 0.0:
                            warnings.append(AOI_NO_OVERLAP_MSG)
                            _warn(f'{p.name}: {AOI_NO_OVERLAP_MSG}')
                    except Exception as ex:
                        warnings.append(f'Could not evaluate AOI intersection: {ex}')
            elif aoi_union is not None:
                warnings.append('AOI intersection check skipped due to missing raster CRS.')

        except Exception as ex:
            issues.append(f'Open/read failure: {ex}')

        rec = OrthoRecord(
            name=p.name,
            path=str(p),
            status='FAIL',
            accepted_for_tiling=False,
            width=width,
            height=height,
            bands=bands,
            epsg=epsg,
            crs_name=crs_name,
            pixel_size_x=px,
            pixel_size_y=py,
            rot_x=rot_x,
            rot_y=rot_y,
            valid_fraction=valid_frac,
            aoi_intersection_fraction=aoi_frac,
            max_overlap_fraction=max_overlap,
            qc_basemap_path=qc_basemap_path,
            qc_match_csv=qc_match_csv,
            qc_match_xls=qc_match_xls,
            qc_points_shp=qc_points_shp,
            qc_match_count=qc_match_count,
            rmse_x_m=rmse_x_m,
            rmse_y_m=rmse_y_m,
            rmse_r_m=rmse_r_m,
            ce90_m=ce90_m,
            issues=issues,
            warnings=warnings,
            recommended_action='',
        )

        if args.compute_ce90 and not rec.issues:
            if basemap_path is None and not args.esri_basemap:
                rec.warnings.append('No --basemap/--esri-basemap provided; CE90/RMSE skipped.')
            else:
                rec.qc_basemap_path = str(basemap_path) if basemap_path is not None else f'ESRI_World_Imagery_WMTS:{esri_url}'
                safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', p.stem)
                match_xls = (matches_dir / f'{safe_name}_auto_matches.xlsx').resolve()
                points_shp = (matches_dir / f'{safe_name}_QC_Points.shp').resolve()
                rec.qc_match_csv = ''
                rec.qc_match_xls = str(match_xls)
                rec.qc_points_shp = str(points_shp)
                metrics, qc_err = compute_auto_qc_metrics(
                    ortho_path=p,
                    basemap_path=basemap_path,
                    esri_url=esri_url,
                    target_epsg=args.expected_epsg,
                    aoi_union=aoi_union,
                    aoi_srs=aoi_srs,
                    max_shift_m=args.qc_max_shift_m,
                    target_res_m=args.qc_target_res_m,
                    ratio_thresh=args.qc_ratio_thresh,
                    ransac_reproj=args.qc_ransac_reproj,
                    out_matches_xls=match_xls,
                    out_points_shp=points_shp,
                )
                if qc_err:
                    rec.warnings.append(f'Auto QC failed: {qc_err}')
                elif metrics is None:
                    rec.warnings.append('Auto QC produced no metrics.')
                else:
                    rec.qc_match_count = int(round(float(metrics.get('match_count', 0.0))))
                    rec.rmse_x_m = float(metrics.get('rmse_x_m', float('nan')))
                    rec.rmse_y_m = float(metrics.get('rmse_y_m', float('nan')))
                    rec.rmse_r_m = float(metrics.get('rmse_r_m', float('nan')))
                    rec.ce90_m = float(metrics.get('ce90_m', float('nan')))
                    if rec.qc_match_count < int(args.qc_min_matches):
                        rec.warnings.append(
                            f'Auto QC has low match count ({rec.qc_match_count} < {args.qc_min_matches}).'
                        )
                    if rec.ce90_m is not None and rec.ce90_m > float(args.qc_warn_ce90_m):
                        rec.warnings.append(
                            f'High CE90 ({rec.ce90_m:.2f} m > {args.qc_warn_ce90_m:.2f} m).'
                        )

        records.append(rec)

    _step('Computing pairwise overlap awareness')
    for i in range(len(records)):
        pi = records[i].path
        gi = footprints_expected.get(pi)
        if gi is None or gi.IsEmpty():
            continue
        ai = gi.GetArea()
        if ai <= 0:
            continue
        best = 0.0
        for j in range(len(records)):
            if i == j:
                continue
            pj = records[j].path
            gj = footprints_expected.get(pj)
            if gj is None or gj.IsEmpty():
                continue
            aj = gj.GetArea()
            if aj <= 0:
                continue
            inter = gi.Intersection(gj)
            if inter is None or inter.IsEmpty():
                continue
            aij = inter.GetArea()
            frac = aij / min(ai, aj)
            if frac > best:
                best = frac
        records[i].max_overlap_fraction = float(best)
        if best > 0.98:
            records[i].warnings.append('Very high overlap with another ortho (>98%). Check duplicates.')

    for r in records:
        classify_record(r)

    write_reports(out_dir, records, args.expected_epsg)

    passed = sum(1 for r in records if r.status == 'PASS')
    warned = sum(1 for r in records if r.status == 'WARN')
    failed = sum(1 for r in records if r.status == 'FAIL')
    accepted = sum(1 for r in records if r.accepted_for_tiling)
    qc_done = [r for r in records if r.ce90_m is not None and r.rmse_r_m is not None]

    _section('Stage D1 Complete')
    _ok(f'PASS: {passed}')
    _warn(f'WARN: {warned}')
    if failed > 0:
        _err(f'FAIL: {failed}')
    else:
        _ok('FAIL: 0')
    _ok(f'Accepted for D2 tiling: {accepted}')
    if qc_done:
        ce90_vals = [float(r.ce90_m) for r in qc_done if r.ce90_m is not None]
        rmse_vals = [float(r.rmse_r_m) for r in qc_done if r.rmse_r_m is not None]
        _ok(f'Auto QC completed for: {len(qc_done)} ortho(s)')
        _ok(f'Median CE90: {float(np.median(np.array(ce90_vals))):.3f} m')
        _ok(f'Median RMSE_R: {float(np.median(np.array(rmse_vals))):.3f} m')
    elif args.compute_ce90:
        _warn('Auto QC did not produce CE90/RMSE metrics for any ortho.')

    # Hard fail only if nothing is usable.
    return 0 if accepted > 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
