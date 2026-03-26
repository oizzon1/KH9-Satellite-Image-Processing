#!/usr/bin/env python3
"""
Stage D2 — Ortho Tiling: mosaic & tile ortho images to a tiling scheme.

Replaces the standalone ortho_tiler.py GUI with a CLI-driven pipeline stage.
Supports: CRS assignment/reprojection, histogram matching, multiple AOI modes
(whole / whole_mosaic / per_feature / per_feature_mosaic), multiple output
formats (GeoTIFF / JPEG2000 / ERDAS Imagine), tile naming (auto XY / field),
and optional footprint shapefile export.

PhDc Panagiotis Fragkos | NTUA/SRSE-GE | Laboratory of Photogrammetry
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.io import MemoryFile
from pyproj import CRS as ProjCRS, Transformer
from shapely.geometry import box, mapping
from shapely.strtree import STRtree
from shapely.ops import transform as shapely_transform

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════
REPO_ROOT = Path(__file__).resolve().parents[2]

CRS_LIST = {
    "GGRS87 / TM87  (EPSG:2100)": 2100,
    "WGS84 lat/lon  (EPSG:4326)": 4326,
    "WGS84 UTM Zone 34N  (EPSG:32634)": 32634,
    "WGS84 UTM Zone 35N  (EPSG:32635)": 32635,
    "WGS84 UTM Zone 34S  (EPSG:32734)": 32734,
    "WGS84 UTM Zone 35S  (EPSG:32735)": 32735,
    "ETRS89 / LAEA  (EPSG:3035)": 3035,
}

TILE_FORMATS = {
    "GeoTIFF (.tif)":  ("GTiff", ".tif",  {"compress": "lzw", "tiled": True,
                                            "blockxsize": 256, "blockysize": 256}),
    "JPEG2000 (.jp2)": ("JP2OpenJPEG", ".jp2", {"quality": "25",
                                                  "reversible": False}),
}

MOSAIC_FORMATS = {
    "GeoTIFF (.tif)":       ("GTiff", ".tif",  {"compress": "lzw", "tiled": True,
                                                  "blockxsize": 256, "blockysize": 256}),
    "ERDAS Imagine (.img)": ("HFA",   ".img",  {"compressed": True}),
    "JPEG2000 (.jp2)":      ("JP2OpenJPEG", ".jp2", {"quality": "25",
                                                       "reversible": False}),
}

# ═══════════════════════════════════════════════════════════════════════════
# Output helpers (project standard)
# ═══════════════════════════════════════════════════════════════════════════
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
    print(f"{CLR_GREEN}[{_ts()}] ✅  {msg}{CLR_RESET}")


def _warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{_ts()}] ⚠️  {msg}{CLR_RESET}")


def _err(msg: str) -> None:
    print(f"{CLR_RED}[{_ts()}] ❌  {msg}{CLR_RESET}", file=sys.stderr)


def _info(msg: str) -> None:
    print(f"  {msg}")


# ═══════════════════════════════════════════════════════════════════════════
# CRS helpers
# ═══════════════════════════════════════════════════════════════════════════
def _to_pyproj(crs) -> ProjCRS:
    if isinstance(crs, ProjCRS):
        return crs
    return ProjCRS.from_user_input(crs)


def _crs_matches_epsg(crs, epsg: int) -> bool:
    try:
        pcrs = _to_pyproj(crs)
        code = pcrs.to_epsg()
        if code is not None:
            return code == epsg
        return pcrs == ProjCRS.from_epsg(epsg)
    except Exception:
        return False


def _resolve_target_crs(target_crs_str: str, ortho_info: list) -> int:
    """Resolve target CRS string to EPSG int. Supports int or 'auto_utm'."""
    if target_crs_str != "auto_utm":
        return int(target_crs_str)
    lons, lats = [], []
    wgs = ProjCRS.from_epsg(4326)
    for _, bounds, crs in ortho_info:
        cx = (bounds.left + bounds.right) / 2
        cy = (bounds.bottom + bounds.top) / 2
        if not _crs_matches_epsg(crs, 4326):
            tr = Transformer.from_crs(_to_pyproj(crs), wgs, always_xy=True)
            cx, cy = tr.transform(cx, cy)
        lons.append(cx)
        lats.append(cy)
    mean_lon = sum(lons) / len(lons)
    mean_lat = sum(lats) / len(lats)
    zone = int((mean_lon + 180) / 6) + 1
    base = 32600 if mean_lat >= 0 else 32700
    utm_epsg = base + zone
    _ok(f"Auto-detected UTM zone {zone} -> EPSG:{utm_epsg}")
    return utm_epsg


# ═══════════════════════════════════════════════════════════════════════════
# Input loading
# ═══════════════════════════════════════════════════════════════════════════
def collect_orthos(ortho_paths: Optional[List[str]],
                   orthos_dir: Optional[str],
                   accepted_file: Optional[str]) -> List[Path]:
    """Collect ortho raster paths from explicit list, accepted file, or dir scan."""
    out: List[Path] = []
    seen = set()

    # Explicit paths take priority
    if ortho_paths:
        for p_str in ortho_paths:
            rp = Path(p_str).resolve()
            if rp.is_file() and rp not in seen:
                out.append(rp)
                seen.add(rp)
        return out

    # Accepted file (from D1 validation)
    if accepted_file:
        af = Path(accepted_file).resolve()
        if af.is_file():
            for line in af.read_text(encoding='utf-8', errors='ignore').splitlines():
                p = Path(line.strip())
                if not p.name:
                    continue
                rp = p.resolve()
                if rp.is_file() and rp not in seen:
                    out.append(rp)
                    seen.add(rp)

    # Directory scan
    if not out and orthos_dir:
        od = Path(orthos_dir).resolve()
        if od.is_dir():
            exts = {'.tif', '.tiff', '.jp2', '.vrt'}
            for p in sorted(od.rglob('*')):
                if p.is_file() and p.suffix.lower() in exts:
                    rp = p.resolve()
                    if rp not in seen:
                        out.append(rp)
                        seen.add(rp)
    return out


def load_orthos(paths: List[Path],
                assign_crs_epsg: Optional[int]) -> List[Tuple[str, object, ProjCRS]]:
    """Open each ortho and return (path, bounds, crs) tuples."""
    results = []
    for p in paths:
        try:
            with rasterio.open(str(p)) as src:
                crs = src.crs
                if assign_crs_epsg is not None:
                    crs = ProjCRS.from_epsg(assign_crs_epsg)
                    _info(f"  Assigned EPSG:{assign_crs_epsg} -> {p.name}")
                elif crs is None or not crs:
                    _warn(f"{p.name} has no CRS -- skipping (use --assign-crs)")
                    continue
                else:
                    crs = _to_pyproj(crs)
                results.append((str(p), src.bounds, crs))
        except Exception as exc:
            _warn(f"Skipping {p.name}: {exc}")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Histogram matching
# ═══════════════════════════════════════════════════════════════════════════
def _read_sampled(path: str, max_pixels: int = 1_000_000) -> np.ndarray:
    with rasterio.open(path) as src:
        data = src.read()
    total = data.shape[1] * data.shape[2]
    if total > max_pixels:
        idx = np.random.choice(total, max_pixels, replace=False)
        flat = data.reshape(data.shape[0], -1)[:, idx]
        return flat
    return data.reshape(data.shape[0], -1)


def _histogram_match_array(source: np.ndarray,
                           reference: np.ndarray) -> np.ndarray:
    matched = source.copy()
    for b in range(source.shape[0]):
        src_band = source[b].ravel()
        src_vals, src_idx, src_counts = np.unique(
            src_band, return_inverse=True, return_counts=True
        )
        ref_vals, ref_counts = np.unique(reference[b], return_counts=True)
        src_cdf = np.cumsum(src_counts).astype(np.float64)
        src_cdf /= src_cdf[-1]
        ref_cdf = np.cumsum(ref_counts).astype(np.float64)
        ref_cdf /= ref_cdf[-1]
        interp_vals = np.interp(src_cdf, ref_cdf, ref_vals)
        matched[b] = interp_vals[src_idx].reshape(source[b].shape)
    return matched


# ═══════════════════════════════════════════════════════════════════════════
# Tile naming
# ═══════════════════════════════════════════════════════════════════════════
def _safe_name(val: str) -> str:
    return str(val).replace("/", "_").replace("\\", "_").replace(" ", "_").strip()


def compute_tile_name(geom, target_crs: ProjCRS, tile_idx: int,
                      tiles_gdf, naming_mode: str, naming_field: Optional[str],
                      prefix: str, suffix: str, tile_format: str) -> str:
    _, ext, _ = TILE_FORMATS.get(tile_format, ("GTiff", ".tif", {}))

    if naming_mode == "field" and naming_field and tiles_gdf is not None:
        field_val = str(tiles_gdf.iloc[tile_idx][naming_field])
        base = f"{prefix}{field_val}{suffix}"
    else:
        minx, miny, _, _ = geom.bounds
        if target_crs.is_geographic:
            bl = f"{miny:.6f}_{minx:.6f}"
        else:
            x5 = ("0" + str(int(round(abs(minx)))))[:5]
            y5 = str(int(round(abs(miny))))[:5]
            bl = f"{x5}{y5}"
        base = f"{prefix}{bl}{suffix}"
    base = base.replace("/", "_").replace("\\", "_").replace(" ", "_")
    return f"{base}{ext}"


def build_mosaic_name(aoi_mode: str, feat_name: str,
                      whole_mosaic_name: Optional[str],
                      naming_prefix: str, mosaic_format: str) -> str:
    _, ext, _ = MOSAIC_FORMATS.get(mosaic_format, ("GTiff", ".tif", {}))
    if aoi_mode == "whole_mosaic":
        base = _safe_name(whole_mosaic_name) if whole_mosaic_name else "mosaic"
        return f"{base}{ext}"
    else:
        parts = [_safe_name(feat_name)] if feat_name else []
        if naming_prefix:
            parts.append(_safe_name(naming_prefix.rstrip("_")))
        parts.append("mosaic")
        return "_".join(parts) + ext


# ═══════════════════════════════════════════════════════════════════════════
# Core tiling: mosaic + clip per tile
# ═══════════════════════════════════════════════════════════════════════════
def mosaic_and_clip(ortho_indices: list, ortho_info: list, tile_geom,
                    target_epsg: int, tile_name: str, ref_array,
                    tile_format: str, output_dir: str,
                    histogram_match: bool) -> bool:
    """Mosaic intersecting orthos, clip to tile geometry, write output.
    Returns True if tile has data, False if empty."""
    target_crs = ProjCRS.from_epsg(target_epsg)
    geom_geojson = [mapping(tile_geom)]
    tmp_files = []

    try:
        # --- Prepare source datasets (reproject if needed) ---
        src_paths = []
        for oi in ortho_indices:
            path, _, src_crs = ortho_info[oi]
            effective_crs = _to_pyproj(src_crs)

            if not _crs_matches_epsg(effective_crs, target_epsg):
                src_ds = rasterio.open(path)
                transform, width, height = calculate_default_transform(
                    effective_crs, target_crs,
                    src_ds.width, src_ds.height, *src_ds.bounds,
                )
                profile = src_ds.profile.copy()
                profile.update(
                    crs=target_crs, transform=transform,
                    width=width, height=height,
                )
                tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                tmp_files.append(tmp.name)
                tmp.close()
                with rasterio.open(tmp.name, "w", **profile) as dst:
                    for band in range(1, src_ds.count + 1):
                        reproject(
                            source=rasterio.band(src_ds, band),
                            destination=rasterio.band(dst, band),
                            src_transform=src_ds.transform,
                            src_crs=effective_crs,
                            dst_transform=transform,
                            dst_crs=target_crs,
                            resampling=Resampling.bilinear,
                        )
                src_ds.close()
                src_paths.append(tmp.name)
            else:
                src_paths.append(path)

        # --- Single ortho: clip directly ---
        if len(src_paths) == 1:
            with rasterio.open(src_paths[0]) as src_ds:
                clipped, clipped_transform = rio_mask(
                    src_ds, geom_geojson, crop=True,
                )
                if histogram_match and ref_array is not None:
                    clipped = _histogram_match_array(clipped, ref_array)
                clip_profile = src_ds.profile.copy()
                clip_profile.update(
                    height=clipped.shape[1],
                    width=clipped.shape[2],
                    transform=clipped_transform,
                )
        # --- Multiple orthos: merge then clip ---
        else:
            datasets = [rasterio.open(p) for p in src_paths]
            try:
                if histogram_match and ref_array is not None:
                    matched_datasets = []
                    for ds in datasets:
                        data = ds.read()
                        data = _histogram_match_array(data, ref_array)
                        tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                        tmp_files.append(tmp.name)
                        tmp.close()
                        profile = ds.profile.copy()
                        with rasterio.open(tmp.name, "w", **profile) as dst:
                            dst.write(data)
                        ds.close()
                        matched_datasets.append(rasterio.open(tmp.name))
                    datasets = matched_datasets

                mosaic_arr, mosaic_transform = merge(datasets)
                sample_profile = datasets[0].profile.copy()
            finally:
                for ds in datasets:
                    ds.close()

            mosaic_profile = sample_profile.copy()
            mosaic_profile.update(
                driver="GTiff",
                height=mosaic_arr.shape[1],
                width=mosaic_arr.shape[2],
                transform=mosaic_transform,
                crs=target_crs,
                count=mosaic_arr.shape[0],
            )
            with MemoryFile() as memfile:
                with memfile.open(**mosaic_profile) as mem_ds:
                    mem_ds.write(mosaic_arr)
                with memfile.open() as mem_ds:
                    clipped, clipped_transform = rio_mask(
                        mem_ds, geom_geojson, crop=True,
                    )
                    clip_profile = mem_ds.profile.copy()
                    clip_profile.update(
                        height=clipped.shape[1],
                        width=clipped.shape[2],
                        transform=clipped_transform,
                    )

        # --- Skip empty tiles ---
        nodata_val = clip_profile.get("nodata", 0) or 0
        if np.all(clipped == nodata_val):
            return False

        # --- Write final tile ---
        driver, _, fmt_kwargs = TILE_FORMATS.get(tile_format, ("GTiff", ".tif", {}))
        clip_profile.update(driver=driver, **fmt_kwargs)
        if driver == "GTiff" and clipped.nbytes > 3_500_000_000:
            clip_profile["bigtiff"] = "YES"
        if driver != "GTiff":
            for k in ("compress", "tiled", "blockxsize", "blockysize", "bigtiff"):
                clip_profile.pop(k, None)

        out_path = Path(output_dir) / tile_name
        with rasterio.open(str(out_path), "w", **clip_profile) as dst:
            dst.write(clipped)
        return True

    finally:
        for tf in tmp_files:
            try:
                os.unlink(tf)
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════
def run_tiling(
    ortho_info: list,
    ortho_boxes: list,
    tiles_gdf,
    target_epsg: int,
    target_crs: ProjCRS,
    aoi_gdf,
    aoi_mode: str,
    aoi_feature_field: Optional[str],
    histogram_match: bool,
    ref_array,
    naming_mode: str,
    naming_field: Optional[str],
    naming_prefix: str,
    naming_suffix: str,
    tile_format: str,
    mosaic_format: str,
    whole_mosaic_name: Optional[str],
    base_out: Path,
    overwrite: bool,
    dry_run: bool,
) -> Tuple[int, int]:
    """Run the tiling pipeline. Returns (success_count, fail_count)."""

    is_per_feature = aoi_mode in ("per_feature", "per_feature_mosaic")
    is_mosaic_mode = aoi_mode in ("whole_mosaic", "per_feature_mosaic")

    # --- Build region list ---
    regions = []
    if aoi_gdf is not None and is_per_feature:
        for feat_idx in range(len(aoi_gdf)):
            feat = aoi_gdf.iloc[feat_idx]
            feat_name = ""
            if aoi_feature_field and aoi_feature_field in aoi_gdf.columns:
                feat_name = _safe_name(aoi_gdf.iloc[feat_idx][aoi_feature_field])
            if not feat_name:
                feat_name = f"feature_{feat_idx}"
            regions.append((feat.geometry, feat_name, feat_idx))
    elif aoi_gdf is not None:
        regions.append((aoi_gdf.union_all(), "", None))
    else:
        regions.append((None, "", None))

    # Pre-filter per-feature regions
    if is_per_feature and aoi_gdf is not None:
        ortho_union = ortho_boxes[0]
        for ob in ortho_boxes[1:]:
            ortho_union = ortho_union.union(ob)
        filtered = []
        for region_geom, feat_name, feat_idx in regions:
            if region_geom is not None and region_geom.intersects(ortho_union):
                filtered.append((region_geom, feat_name, feat_idx))
            elif region_geom is not None:
                _info(f"  Feature '{feat_name}' does not intersect images -- skipped.")
        regions = filtered

    t0 = time.time()
    total_success = 0
    total_fail = 0
    summary_rows: List[Dict[str, str]] = []

    for region_geom, feat_name, feat_idx in regions:
        # Filter tiles by region
        if region_geom is not None:
            region_tiles = tiles_gdf[tiles_gdf.intersects(region_geom)].copy()
            region_tiles = region_tiles.reset_index(drop=True)
            if region_tiles.empty:
                _warn(f"{feat_name or 'AOI'}: no tiles intersect -- skipped.")
                continue
            label = feat_name or "AOI"
            _section(f"Region: {label}  ({len(region_tiles)} tiles)")
        else:
            region_tiles = tiles_gdf
            _section(f"Processing {len(region_tiles)} tiles")

        # Determine output directory
        if is_per_feature and not is_mosaic_mode:
            safe = _safe_name(feat_name) if feat_name else f"feature_{feat_idx}"
            out_dir = base_out / safe
        else:
            out_dir = base_out
        out_dir.mkdir(parents=True, exist_ok=True)

        # Spatial intersection with orthos
        tree = STRtree(ortho_boxes)
        tile_ortho_map = {}
        for idx in range(len(region_tiles)):
            tile_geom = region_tiles.geometry.iloc[idx]
            candidates = tree.query(tile_geom)
            hits = [int(c) for c in candidates
                    if ortho_boxes[int(c)].intersects(tile_geom)]
            if hits:
                tile_ortho_map[idx] = hits

        if not tile_ortho_map:
            _warn(f"No ortho images intersect tiles in {feat_name or 'extent'}.")
            continue

        total = len(tile_ortho_map)
        tile_paths_for_mosaic = []
        exported_footprints = []

        for step, (tile_idx, ortho_indices) in enumerate(tile_ortho_map.items()):
            tile_geom = region_tiles.geometry.iloc[tile_idx]
            tile_name = compute_tile_name(
                tile_geom, target_crs, tile_idx, region_tiles,
                naming_mode, naming_field, naming_prefix, naming_suffix,
                tile_format,
            )

            pct = int(((step + 1) / total) * 100)
            print(f"  [{pct:3d}%] {feat_name + ' ' if feat_name else ''}"
                  f"{step+1}/{total}: {tile_name}", end=" ... ", flush=True)

            out_tile = out_dir / tile_name
            if out_tile.exists() and not overwrite:
                print("SKIP (exists)")
                summary_rows.append({'tile': tile_name, 'region': feat_name,
                                     'status': 'SKIP', 'message': 'exists'})
                continue

            if dry_run:
                print("DRY-RUN")
                summary_rows.append({'tile': tile_name, 'region': feat_name,
                                     'status': 'DRYRUN', 'message': ''})
                continue

            try:
                has_data = mosaic_and_clip(
                    ortho_indices, ortho_info, tile_geom,
                    target_epsg, tile_name, ref_array,
                    tile_format, str(out_dir), histogram_match,
                )
                if has_data:
                    total_success += 1
                    print("OK")
                    summary_rows.append({'tile': tile_name, 'region': feat_name,
                                         'status': 'OK', 'message': ''})
                    exported_footprints.append((tile_name, tile_geom))
                    if is_mosaic_mode:
                        tile_paths_for_mosaic.append(str(out_dir / tile_name))
                else:
                    print("EMPTY")
                    summary_rows.append({'tile': tile_name, 'region': feat_name,
                                         'status': 'SKIP', 'message': 'empty'})
            except Exception as exc:
                total_fail += 1
                print(f"FAIL: {exc}")
                summary_rows.append({'tile': tile_name, 'region': feat_name,
                                     'status': 'FAIL', 'message': str(exc)})

        # --- Mosaic mode: merge tiles into single raster ---
        if is_mosaic_mode and tile_paths_for_mosaic:
            _step(f"Mosaicing {len(tile_paths_for_mosaic)} tiles ...")
            try:
                mosaic_name = build_mosaic_name(
                    aoi_mode, feat_name, whole_mosaic_name,
                    naming_prefix, mosaic_format,
                )
                mosaic_out_path = base_out / mosaic_name
                datasets = [rasterio.open(p) for p in tile_paths_for_mosaic]
                try:
                    mosaic_arr, mosaic_tf = merge(datasets)
                    m_driver, _, m_kwargs = MOSAIC_FORMATS.get(
                        mosaic_format, ("GTiff", ".tif", {}))
                    mosaic_profile = datasets[0].profile.copy()
                    mosaic_profile.update(
                        driver=m_driver,
                        height=mosaic_arr.shape[1],
                        width=mosaic_arr.shape[2],
                        transform=mosaic_tf,
                        count=mosaic_arr.shape[0],
                        **m_kwargs,
                    )
                    if m_driver == "GTiff" and mosaic_arr.nbytes > 3_500_000_000:
                        mosaic_profile["bigtiff"] = "YES"
                    if m_driver != "GTiff":
                        for k in ("compress", "tiled", "blockxsize",
                                  "blockysize", "bigtiff"):
                            mosaic_profile.pop(k, None)
                finally:
                    for ds in datasets:
                        ds.close()
                with rasterio.open(str(mosaic_out_path), "w",
                                   **mosaic_profile) as dst:
                    dst.write(mosaic_arr)
                _ok(f"Mosaic: {mosaic_name}")
                # Remove individual tiles after successful mosaic
                for tp in tile_paths_for_mosaic:
                    try:
                        os.unlink(tp)
                    except Exception:
                        pass
            except Exception as exc:
                _err(f"Mosaic failed: {exc} -- individual tiles kept.")

        # --- Export tile footprints shapefile ---
        if not is_mosaic_mode and exported_footprints and not dry_run:
            try:
                fp_gdf = gpd.GeoDataFrame(
                    {"tile_name": [n for n, _ in exported_footprints]},
                    geometry=[g for _, g in exported_footprints],
                    crs=f"EPSG:{target_epsg}",
                )
                fp_path = out_dir / "tiles_footprints.shp"
                fp_gdf.to_file(str(fp_path), driver="ESRI Shapefile")
                _ok(f"Footprints: tiles_footprints.shp ({len(fp_gdf)} features)")
            except Exception as exc:
                _warn(f"Could not write footprints: {exc}")

    # Write summary CSV
    if summary_rows and not dry_run:
        summary_csv = base_out / 'd2_tiling_summary.csv'
        with summary_csv.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['tile', 'region', 'status', 'message'])
            w.writeheader()
            for row in summary_rows:
                w.writerow(row)
        _ok(f"Summary CSV: {summary_csv}")

    elapsed = time.time() - t0
    _section("Stage D2 Complete")
    _ok(f"Done. ✅ processed={total_success} ❌ failed={total_fail}  "
        f"({elapsed:.1f}s)")

    return total_success, total_fail


# ═══════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description='Stage D2: Mosaic & tile ortho images to a tiling scheme.')

    # --- Input orthos ---
    inp = ap.add_argument_group('Input orthos')
    inp.add_argument('--ortho-paths', nargs='*', default=None,
                     help='Explicit list of ortho raster paths.')
    inp.add_argument('--orthos-dir', default=None,
                     help='Directory to scan for ortho rasters.')
    inp.add_argument('--accepted-orthos-file', default=None,
                     help='D1 accepted orthos list file.')
    inp.add_argument('--assign-crs', type=int, default=None, metavar='EPSG',
                     help='Force-assign this CRS to input orthos (no reprojection).')

    # --- Tiling scheme ---
    ts = ap.add_argument_group('Tiling scheme')
    ts.add_argument('--tiling-scheme', required=True,
                    help='Vector file defining the tile grid (.shp/.json/.geojson).')
    ts.add_argument('--assign-scheme-crs', type=int, default=None, metavar='EPSG',
                    help='Force-assign this CRS to the tiling scheme.')

    # --- AOI / export mode ---
    aoi = ap.add_argument_group('Area of Interest / export mode')
    aoi.add_argument('--aoi-path', default=None,
                     help='Optional AOI vector for spatial filtering.')
    aoi.add_argument('--assign-aoi-crs', type=int, default=None, metavar='EPSG',
                     help='Force-assign this CRS to the AOI.')
    aoi.add_argument('--aoi-mode', default='whole',
                     choices=['whole', 'whole_mosaic', 'per_feature',
                              'per_feature_mosaic'],
                     help='Export mode (default: whole).')
    aoi.add_argument('--aoi-feature-field', default=None,
                     help='AOI attribute field for per-feature naming.')

    # --- Tile naming ---
    nm = ap.add_argument_group('Tile naming')
    nm.add_argument('--naming-mode', default='auto', choices=['auto', 'field'],
                    help='Tile naming mode (default: auto XY).')
    nm.add_argument('--naming-field', default=None,
                    help='Scheme attribute field for tile naming (when --naming-mode=field).')
    nm.add_argument('--naming-prefix', default='',
                    help='Prefix prepended to every tile name.')
    nm.add_argument('--naming-suffix', default='',
                    help='Suffix appended to every tile name.')

    # --- Output ---
    out = ap.add_argument_group('Output')
    out.add_argument('--output-dir', required=True,
                     help='Base output directory.')
    out.add_argument('--output-folder-name', default='',
                     help='Subfolder name under output-dir for results.')
    out.add_argument('--whole-mosaic-name', default=None,
                     help='Filename stem for whole-AOI mosaic output.')
    out.add_argument('--target-crs', default='2100',
                     help='Target CRS: EPSG code or "auto_utm" (default: 2100).')
    out.add_argument('--tile-format', default='GeoTIFF (.tif)',
                     choices=list(TILE_FORMATS.keys()),
                     help='Output format for individual tiles.')
    out.add_argument('--mosaic-format', default='GeoTIFF (.tif)',
                     choices=list(MOSAIC_FORMATS.keys()),
                     help='Output format for merged mosaics.')

    # --- Options ---
    opts = ap.add_argument_group('Options')
    opts.add_argument('--histogram-match', action='store_true',
                      help='Equalise brightness across images before mosaicking.')
    opts.add_argument('--overwrite', action='store_true',
                      help='Overwrite existing output tiles.')
    opts.add_argument('--dry-run', action='store_true',
                      help='Print actions without writing outputs.')

    args = ap.parse_args(argv)

    _section('Stage D2 - Ortho Tiling')

    # --- Collect and load orthos ---
    _step("Collecting ortho images")
    ortho_paths_list = collect_orthos(
        args.ortho_paths, args.orthos_dir, args.accepted_orthos_file)
    if not ortho_paths_list:
        _err("No ortho images found.")
        return 1
    _ok(f"Found {len(ortho_paths_list)} ortho image(s)")
    for p in ortho_paths_list:
        _info(f"  {p.name}")

    _step("Loading ortho metadata")
    ortho_info = load_orthos(ortho_paths_list, args.assign_crs)
    if not ortho_info:
        _err("No valid ortho images after loading.")
        return 1
    _ok(f"Loaded {len(ortho_info)} ortho image(s)")

    # --- Resolve target CRS ---
    target_epsg = _resolve_target_crs(args.target_crs, ortho_info)
    target_crs = ProjCRS.from_epsg(target_epsg)
    _ok(f"Target CRS: EPSG:{target_epsg}")

    # --- Load tiling scheme ---
    _step("Loading tiling scheme")
    tiles_gdf = gpd.read_file(args.tiling_scheme)
    _ok(f"{len(tiles_gdf)} tile feature(s) loaded from {Path(args.tiling_scheme).name}")

    if args.assign_scheme_crs is not None:
        _info(f"  Assigned EPSG:{args.assign_scheme_crs} to tiling scheme")
        tiles_gdf = tiles_gdf.set_crs(epsg=args.assign_scheme_crs, allow_override=True)
    if tiles_gdf.crs is None or not tiles_gdf.crs:
        _warn(f"Tiling scheme has no CRS -- assuming EPSG:{target_epsg}")
        tiles_gdf = tiles_gdf.set_crs(epsg=target_epsg)
    if not _crs_matches_epsg(tiles_gdf.crs, target_epsg):
        tiles_gdf = tiles_gdf.to_crs(epsg=target_epsg)

    # --- Build ortho footprints in target CRS ---
    ortho_boxes = []
    for path, bounds, crs in ortho_info:
        b = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
        if not _crs_matches_epsg(crs, target_epsg):
            transformer = Transformer.from_crs(
                _to_pyproj(crs), target_crs, always_xy=True)
            b = shapely_transform(transformer.transform, b)
        ortho_boxes.append(b)

    _info("  Ortho extents (target CRS):")
    for i, ob in enumerate(ortho_boxes):
        _info(f"    [{i}] {Path(ortho_info[i][0]).name}: {ob.bounds}")
    _info(f"  Tiling scheme extent: {tiles_gdf.total_bounds}")

    # --- Load AOI ---
    aoi_gdf = None
    if args.aoi_path:
        _step("Loading AOI")
        aoi_gdf = gpd.read_file(args.aoi_path)
        if args.assign_aoi_crs is not None:
            _info(f"  Assigned EPSG:{args.assign_aoi_crs} to AOI")
            aoi_gdf = aoi_gdf.set_crs(epsg=args.assign_aoi_crs, allow_override=True)
        if aoi_gdf.crs is None or not aoi_gdf.crs:
            _warn(f"AOI has no CRS -- assuming EPSG:{target_epsg}")
            aoi_gdf = aoi_gdf.set_crs(epsg=target_epsg)
        if not _crs_matches_epsg(aoi_gdf.crs, target_epsg):
            aoi_gdf = aoi_gdf.to_crs(epsg=target_epsg)
        _ok(f"AOI: {len(aoi_gdf)} feature(s), extent: {aoi_gdf.total_bounds}")

    # --- Histogram matching reference ---
    ref_array = None
    if args.histogram_match:
        _step("Computing histogram reference (largest image)")
        ref_idx = max(range(len(ortho_info)),
                      key=lambda i: ortho_boxes[i].area)
        ref_array = _read_sampled(ortho_info[ref_idx][0])
        _ok(f"Reference: {Path(ortho_info[ref_idx][0]).name}")

    # --- Output directory ---
    if args.output_folder_name:
        base_out = Path(args.output_dir).resolve() / args.output_folder_name
    else:
        base_out = Path(args.output_dir).resolve()
    base_out.mkdir(parents=True, exist_ok=True)

    _ok(f"Output: {base_out}")
    _info(f"  AOI mode: {args.aoi_mode}")
    _info(f"  Naming: {args.naming_mode}"
          + (f" (field={args.naming_field})" if args.naming_field else "")
          + (f", prefix='{args.naming_prefix}'" if args.naming_prefix else "")
          + (f", suffix='{args.naming_suffix}'" if args.naming_suffix else ""))
    _info(f"  Tile format: {args.tile_format}")
    if args.aoi_mode in ("whole_mosaic", "per_feature_mosaic"):
        _info(f"  Mosaic format: {args.mosaic_format}")
    _info(f"  Histogram match: {args.histogram_match}")
    _info(f"  Overwrite: {args.overwrite}")

    # --- Run tiling ---
    success, fail = run_tiling(
        ortho_info=ortho_info,
        ortho_boxes=ortho_boxes,
        tiles_gdf=tiles_gdf,
        target_epsg=target_epsg,
        target_crs=target_crs,
        aoi_gdf=aoi_gdf,
        aoi_mode=args.aoi_mode,
        aoi_feature_field=args.aoi_feature_field,
        histogram_match=args.histogram_match,
        ref_array=ref_array,
        naming_mode=args.naming_mode,
        naming_field=args.naming_field,
        naming_prefix=args.naming_prefix,
        naming_suffix=args.naming_suffix,
        tile_format=args.tile_format,
        mosaic_format=args.mosaic_format,
        whole_mosaic_name=args.whole_mosaic_name,
        base_out=base_out,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    return 0 if fail == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
