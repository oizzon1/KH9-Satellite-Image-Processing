#!/usr/bin/env python3
"""Stage B3 — Ortho polynomial correction using dem2gcp GCPs.

Takes a mapproject orthoimage + dem2gcp GCPs, determines where each GCP pixel
actually lands in the ortho (via marker mapproject), compares with the true
ground position, and warps the ortho using a polynomial transform (gdalwarp).

This is a standalone test script — it does NOT modify any existing pipeline
outputs. All results go to results_ASP/<pair>/ortho_corrected/.

Usage:
    python stage_b3_ortho_correction.py \\
        --pair-dir results_ASP/<pair_name> \\
        --img1 D3C1213-200366F027 \\
        --img2 D3C1213-200366A028 \\
        --epsg EPSG:2100 \\
        [--order 2] [--max-gcp 50] [--tr 12.0]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

# ---------------------------------------------------------------------------
# Logging helpers (same style as stage_b2)
# ---------------------------------------------------------------------------
CLR_RESET = "\033[0m"
CLR_BLUE = "\033[1;34m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _step(msg: str) -> None:
    print(f"{CLR_BLUE}[{_ts()}] STEP{CLR_RESET} {msg}")

def _ok(msg: str) -> None:
    print(f"{CLR_GREEN}[{_ts()}] OK  {msg}{CLR_RESET}")

def _warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{_ts()}] WARN {msg}{CLR_RESET}")

def _err(msg: str) -> None:
    print(f"{CLR_RED}[{_ts()}] ERROR {msg}{CLR_RESET}", file=sys.stderr)

def _section(title: str) -> None:
    bar = "=" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}{title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")

def _cmd_str(cmd: Sequence[str]) -> str:
    import re
    out = []
    for c in cmd:
        if re.search(r"[\s\"'`$]", c):
            out.append("'" + c.replace("'", "'\\''") + "'")
        else:
            out.append(c)
    return " ".join(out)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# GCP parsing — handles multi-image dem2gcp format
# ---------------------------------------------------------------------------

def parse_dem2gcp_file(
    gcp_file: Path,
) -> List[Dict[str, Any]]:
    """Parse ASP dem2gcp .gcp file.

    Each line: id lat lon h σ σ σ [image col row σ σ]+
    Returns list of dicts with ground coords and per-image pixel positions.
    """
    points = []
    for line in gcp_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 12:
            continue

        pid = int(parts[0])
        lat = float(parts[1])
        lon = float(parts[2])
        h = float(parts[3])
        # sigma: parts[4:7]

        # Parse image observations (5 tokens each: path col row σcol σrow)
        observations = []
        idx = 7
        while idx + 4 < len(parts):
            observations.append({
                "image": parts[idx],
                "col": float(parts[idx + 1]),
                "row": float(parts[idx + 2]),
            })
            idx += 5

        points.append({
            "pid": pid,
            "lat": lat,
            "lon": lon,
            "h": h,
            "observations": observations,
        })
    return points


# ---------------------------------------------------------------------------
# Spatial subsampling — grid-based selection for well-distributed GCPs
# ---------------------------------------------------------------------------

def subsample_gcps_grid(
    gcps: List[Dict[str, Any]],
    max_gcp: int,
    epsg: str,
) -> List[Dict[str, Any]]:
    """Select well-distributed GCPs using grid-based subsampling."""
    if len(gcps) <= max_gcp:
        return gcps

    # Convert to projected CRS (force traditional lon/lat order)
    epsg_int = int(str(epsg).replace("EPSG:", "").strip())
    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(epsg_int)
    dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_proj = osr.CoordinateTransformation(src_srs, dst_srs)

    coords = []
    for g in gcps:
        pt = to_proj.TransformPoint(g["lon"], g["lat"])
        coords.append((pt[0], pt[1]))

    easts = [c[0] for c in coords]
    norths = [c[1] for c in coords]
    e_min, e_max = min(easts), max(easts)
    n_min, n_max = min(norths), max(norths)

    # Compute grid dimensions
    aspect = (e_max - e_min) / max(n_max - n_min, 1)
    n_cells_y = max(1, int(np.sqrt(max_gcp / max(aspect, 0.1))))
    n_cells_x = max(1, int(max_gcp / n_cells_y))

    cell_w = (e_max - e_min + 1) / n_cells_x
    cell_h = (n_max - n_min + 1) / n_cells_y

    # Assign each GCP to a cell, pick the one closest to cell center
    cells: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for i, (e, n) in enumerate(coords):
        cx = int((e - e_min) / cell_w)
        cy = int((n - n_min) / cell_h)
        cx = min(cx, n_cells_x - 1)
        cy = min(cy, n_cells_y - 1)
        center_e = e_min + (cx + 0.5) * cell_w
        center_n = n_min + (cy + 0.5) * cell_h
        dist = np.sqrt((e - center_e) ** 2 + (n - center_n) ** 2)
        cells.setdefault((cx, cy), []).append((i, dist))

    selected = []
    for cell_pts in cells.values():
        cell_pts.sort(key=lambda x: x[1])
        selected.append(gcps[cell_pts[0][0]])

    _ok(f"Subsampled {len(gcps)} GCPs → {len(selected)} (grid {n_cells_x}×{n_cells_y})")
    return selected


# ---------------------------------------------------------------------------
# Marker mapproject — project sub16 pixels to ground coordinates
# ---------------------------------------------------------------------------

def project_pixels_via_marker(
    sub16_image: Path,
    cam_tsai: Path,
    dem: Path,
    epsg: str,
    pixels: List[Tuple[float, float]],
    tmp_dir: Path,
    tr: float = 12.0,
) -> List[Optional[Tuple[float, float]]]:
    """Project sub16 pixel positions to ground using marker mapproject.

    Creates marker image with bright dots at pixel positions, mapprojects it,
    locates markers in output to find ground coordinates.

    Returns list of (east, north) in the given EPSG, or None for failed pixels.
    """
    from scipy import ndimage

    ensure_dir(tmp_dir)

    # Read sub16 dimensions
    sub_ds = gdal.Open(str(sub16_image), gdal.GA_ReadOnly)
    sub_w, sub_h = sub_ds.RasterXSize, sub_ds.RasterYSize
    sub_ds = None

    # Create marker image — all zeros with 5×5 bright patches
    marker_arr = np.zeros((sub_h, sub_w), dtype=np.uint8)
    marker_radius = 2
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

    # Mapproject marker image
    marker_map = tmp_dir / "marker_map.tif"
    cmd = [
        "mapproject", "--tr", f"{tr}", "--t_srs", epsg,
        "-t", "opticalbar",
        str(dem), str(marker_tif), str(cam_tsai), str(marker_map),
    ]
    print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET}{_cmd_str(cmd)}")
    rc = subprocess.run(cmd, capture_output=True, text=True)
    if rc.returncode != 0:
        _warn(f"Marker mapproject failed: {rc.stderr[-300:]}")
        return [None] * len(pixels)

    # Read output and locate bright patches
    map_ds = gdal.Open(str(marker_map), gdal.GA_ReadOnly)
    if map_ds is None:
        return [None] * len(pixels)
    gt = map_ds.GetGeoTransform()
    map_arr = map_ds.GetRasterBand(1).ReadAsArray()
    mw = map_ds.RasterXSize
    map_ds = None

    labeled, n_labels = ndimage.label(map_arr > 128)

    # Build centroid map for each label
    centroids: Dict[int, Tuple[float, float]] = {}
    for lbl in range(1, n_labels + 1):
        ys, xs = np.where(labeled == lbl)
        centroids[lbl] = (float(np.mean(xs)), float(np.mean(ys)))

    if n_labels == 0:
        return [None] * len(pixels)

    # Optimal matching via Hungarian algorithm (avoids greedy cascade errors)
    from scipy.optimize import linear_sum_assignment

    lbl_list = sorted(centroids.keys())
    n_gcps = len(pixels)
    n_blobs = len(lbl_list)

    # Cost matrix: |frac_x_gcp - frac_x_blob| + 0.3*|frac_y_gcp - frac_y_blob|
    cost = np.full((n_gcps, n_blobs), 1e6)
    for i, (col, row) in enumerate(pixels):
        fx = col / max(sub_w - 1, 1)
        fy = row / max(sub_h - 1, 1)
        for j, lbl in enumerate(lbl_list):
            cx, cy = centroids[lbl]
            bfx = cx / max(mw - 1, 1)
            mh = map_arr.shape[0]
            bfy = cy / max(mh - 1, 1)
            cost[i, j] = abs(fx - bfx) + 0.3 * abs(fy - bfy)

    row_ind, col_ind = linear_sum_assignment(cost)

    results: List[Optional[Tuple[float, float]]] = [None] * n_gcps
    for i, j in zip(row_ind, col_ind):
        # Skip if cost is too high (unmatched)
        if cost[i, j] > 0.5:
            continue
        cx, cy = centroids[lbl_list[j]]
        east = gt[0] + cx * gt[1] + cy * gt[2]
        north = gt[3] + cx * gt[4] + cy * gt[5]
        results[i] = (east, north)

    matched = sum(1 for r in results if r is not None)
    _ok(f"Matched {matched}/{n_gcps} GCPs to {n_blobs} marker blobs (Hungarian)")

    return results


# ---------------------------------------------------------------------------
# Main correction pipeline
# ---------------------------------------------------------------------------

def run_ortho_correction(
    pair_dir: Path,
    img1: str,
    img2: str,
    epsg: str,
    order: int = 2,
    max_gcp: int = 50,
    tr: float = 12.0,
    dem_override: Optional[Path] = None,
) -> None:
    """Run the full ortho polynomial correction pipeline."""

    _section(f"Stage B3 — Ortho Polynomial Correction")
    _ok(f"Pair dir: {pair_dir}")
    _ok(f"Images: {img1}, {img2}")
    _ok(f"EPSG: {epsg}, Order: {order}, Max GCPs: {max_gcp}")

    # ── Auto-discover inputs ──────────────────────────────────────────────
    _step("Discovering inputs")

    # dem2gcp GCPs
    dem2gcp_gcp = pair_dir / "dem2gcp" / "dem2gcp.gcp"
    if not dem2gcp_gcp.is_file():
        _err(f"dem2gcp GCP file not found: {dem2gcp_gcp}")
        sys.exit(1)
    _ok(f"dem2gcp GCPs: {dem2gcp_gcp}")

    # Reference DEM — prefer explicit override, then ref_blur, then ref_utm
    if dem_override and dem_override.is_file():
        ref_dem = dem_override
    else:
        ref_blur = pair_dir / "dem" / "ref_blur.tif"
        ref_utm = pair_dir / "dem" / "ref_utm.tif"
        if ref_blur.is_file():
            ref_dem = ref_blur
        elif ref_utm.is_file():
            ref_dem = ref_utm
        else:
            _err(f"No reference DEM found in {pair_dir / 'dem'} (tried ref_blur.tif, ref_utm.tif)")
            sys.exit(1)
    _ok(f"Reference DEM: {ref_dem}")

    # Best ortho per image (val3 > val_pt > val2)
    ortho_map: Dict[str, Path] = {}
    cam_map: Dict[str, Path] = {}
    sub16_map: Dict[str, Path] = {}

    for img_id in [img1, img2]:
        # Find best ortho
        candidates = [
            pair_dir / "val3" / f"{img_id}.map_pass3.tif",
            pair_dir / "val_post_translate" / f"{img_id}.map_translated.tif",
            pair_dir / "val2" / f"{img_id}.map_pass2.tif",
        ]
        ortho = None
        for c in candidates:
            if c.is_file():
                ortho = c
                break
        if ortho is None:
            _err(f"No mapproject ortho found for {img_id}")
            sys.exit(1)
        ortho_map[img_id] = ortho
        _ok(f"Ortho {img_id}: {ortho.relative_to(pair_dir)}")

        # Find camera (pass3 > pass2 > pass1)
        cam_candidates = [
            pair_dir / "cameras" / f"{img_id}_sub16_refined_pass3.tsai",
            pair_dir / "cameras" / f"{img_id}_sub16_refined_pass2.tsai",
            pair_dir / "cameras" / f"{img_id}_sub16_refined_pass1.tsai",
        ]
        cam = None
        for c in cam_candidates:
            if c.is_file():
                cam = c
                break
        if cam is None:
            _err(f"No refined camera found for {img_id}")
            sys.exit(1)
        cam_map[img_id] = cam
        _ok(f"Camera {img_id}: {cam.name}")

        # Find sub16 mosaic
        # Try to read from GCP file image paths
        sub16 = None
        gcps_peek = parse_dem2gcp_file(dem2gcp_gcp)
        if gcps_peek:
            for obs in gcps_peek[0]["observations"]:
                if img_id in obs["image"]:
                    sub16 = Path(obs["image"])
                    break
        if sub16 is None or not sub16.is_file():
            _err(f"Cannot find sub16 for {img_id}")
            sys.exit(1)
        sub16_map[img_id] = sub16

    # ── Parse and subsample GCPs ──────────────────────────────────────────
    _step("Parsing dem2gcp GCPs")
    all_gcps = parse_dem2gcp_file(dem2gcp_gcp)
    _ok(f"Total GCPs: {len(all_gcps)}")

    selected = subsample_gcps_grid(all_gcps, max_gcp, epsg)

    # ── Set up CRS transform (force traditional lon/lat order) ──────────
    epsg_int = int(str(epsg).replace("EPSG:", "").strip())
    src_srs = osr.SpatialReference()
    src_srs.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(epsg_int)
    dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_proj = osr.CoordinateTransformation(src_srs, dst_srs)

    # ── Output directory ──────────────────────────────────────────────────
    out_dir = pair_dir / "ortho_corrected"
    ensure_dir(out_dir)

    # ── Process each image ────────────────────────────────────────────────
    for img_id in [img1, img2]:
        _section(f"Correcting {img_id}")

        ortho = ortho_map[img_id]
        cam = cam_map[img_id]
        sub16 = sub16_map[img_id]

        # Extract pixel positions for this image from selected GCPs
        img_gcps = []
        for g in selected:
            for obs in g["observations"]:
                if img_id in obs["image"]:
                    img_gcps.append({
                        "pid": g["pid"],
                        "lat": g["lat"],
                        "lon": g["lon"],
                        "h": g["h"],
                        "col": obs["col"],
                        "row": obs["row"],
                    })
                    break

        if len(img_gcps) < 6:
            _warn(f"Only {len(img_gcps)} GCPs for {img_id} — need at least 6 for order 2. Skipping.")
            continue
        _ok(f"{len(img_gcps)} GCPs for {img_id}")

        # ── Marker mapproject: find where camera places each GCP pixel ────
        _step(f"Projecting {len(img_gcps)} GCP pixels via marker mapproject")
        tmp_dir = out_dir / f"tmp_{img_id}"
        ensure_dir(tmp_dir)

        pixels = [(g["col"], g["row"]) for g in img_gcps]
        t0 = time.perf_counter()
        projected = project_pixels_via_marker(
            sub16_image=sub16,
            cam_tsai=cam,
            dem=ref_dem,
            epsg=epsg,
            pixels=pixels,
            tmp_dir=tmp_dir,
            tr=tr,
        )
        elapsed = time.perf_counter() - t0
        _ok(f"Marker mapproject completed in {elapsed:.1f}s")

        # ── Compute true vs projected positions ───────────────────────────
        gcp_pairs = []  # (proj_east, proj_north, true_east, true_north)
        residuals = []

        for g, proj in zip(img_gcps, projected):
            if proj is None:
                continue

            proj_east, proj_north = proj
            # TRADITIONAL_GIS_ORDER: TransformPoint(lon, lat) → (easting, northing)
            true_pt = to_proj.TransformPoint(g["lon"], g["lat"])
            true_east, true_north = true_pt[0], true_pt[1]

            de = true_east - proj_east
            dn = true_north - proj_north
            dist = np.sqrt(de ** 2 + dn ** 2)

            gcp_pairs.append((proj_east, proj_north, true_east, true_north))
            residuals.append({
                "pid": g["pid"],
                "proj_e": proj_east,
                "proj_n": proj_north,
                "true_e": true_east,
                "true_n": true_north,
                "de": de,
                "dn": dn,
                "dist": dist,
            })

        if len(gcp_pairs) < 6:
            _warn(f"Only {len(gcp_pairs)} valid GCP pairs. Need >= 6 for order 2. Skipping.")
            continue

        # Report pre-correction residuals (before outlier filter)
        dists = [r["dist"] for r in residuals]
        des = [r["de"] for r in residuals]
        dns = [r["dn"] for r in residuals]
        _ok(f"Pre-correction residuals ({len(residuals)} GCPs, before outlier filter):")
        _ok(f"  ΔE: mean={np.mean(des):+.1f}m, std={np.std(des):.1f}m")
        _ok(f"  ΔN: mean={np.mean(dns):+.1f}m, std={np.std(dns):.1f}m")
        _ok(f"  Dist: mean={np.mean(dists):.1f}m, median={np.median(dists):.1f}m, "
            f"min={np.min(dists):.1f}m, max={np.max(dists):.1f}m")

        # ── Outlier filter: remove GCPs with dist > 3× median ─────────
        median_dist = np.median(dists)
        outlier_thresh = max(3.0 * median_dist, 500.0)  # at least 500m threshold
        clean_pairs = []
        clean_residuals = []
        n_outliers = 0
        for pair, res in zip(gcp_pairs, residuals):
            if res["dist"] <= outlier_thresh:
                clean_pairs.append(pair)
                clean_residuals.append(res)
            else:
                n_outliers += 1
        if n_outliers > 0:
            _warn(f"Removed {n_outliers} outlier GCPs (threshold: {outlier_thresh:.0f}m)")
            gcp_pairs = clean_pairs
            residuals = clean_residuals
            dists = [r["dist"] for r in residuals]
            des = [r["de"] for r in residuals]
            dns = [r["dn"] for r in residuals]
            _ok(f"After outlier filter ({len(residuals)} GCPs):")
            _ok(f"  ΔE: mean={np.mean(des):+.1f}m, std={np.std(des):.1f}m")
            _ok(f"  ΔN: mean={np.mean(dns):+.1f}m, std={np.std(dns):.1f}m")
            _ok(f"  Dist: mean={np.mean(dists):.1f}m, median={np.median(dists):.1f}m, "
                f"min={np.min(dists):.1f}m, max={np.max(dists):.1f}m")

        if len(gcp_pairs) < 6:
            _warn(f"Only {len(gcp_pairs)} GCPs remain after filtering. Need >= 6. Skipping.")
            continue

        # ── Build gdalwarp command with GCPs ──────────────────────────────
        _step(f"Warping ortho with order-{order} polynomial ({len(gcp_pairs)} GCPs)")

        # First embed GCPs into a VRT of the ortho
        gcp_vrt = tmp_dir / f"{img_id}_with_gcps.vrt"
        translate_cmd = ["gdal_translate", "-of", "VRT"]

        # Read ortho geotransform once to convert projected coords to pixel coords
        ods = gdal.Open(str(ortho), gdal.GA_ReadOnly)
        ogt = ods.GetGeoTransform()
        ods = None

        for proj_e, proj_n, true_e, true_n in gcp_pairs:
            px = (proj_e - ogt[0]) / ogt[1]
            py = (proj_n - ogt[3]) / ogt[5]
            translate_cmd.extend(["-gcp", f"{px:.6f}", f"{py:.6f}",
                                  f"{true_e:.6f}", f"{true_n:.6f}"])

        translate_cmd.extend([str(ortho), str(gcp_vrt)])
        print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET}gdal_translate -of VRT -gcp ... ({len(gcp_pairs)} GCPs) "
              f"{ortho.name} {gcp_vrt.name}")
        rc = subprocess.run(translate_cmd, capture_output=True, text=True)
        if rc.returncode != 0:
            _err(f"gdal_translate failed: {rc.stderr[-300:]}")
            continue

        # Warp with polynomial
        out_tif = out_dir / f"{img_id}_corrected.tif"
        warp_cmd = [
            "gdalwarp",
            "-overwrite",
            "-order", str(order),
            "-t_srs", epsg,
            "-tr", str(tr), str(tr),
            "-r", "bilinear",
            "-co", "COMPRESS=LZW",
            "-co", "TILED=YES",
            "-co", "BIGTIFF=YES",
            str(gcp_vrt), str(out_tif),
        ]
        print(f"{CLR_BLUE}[{_ts()}] CMD {CLR_RESET}{_cmd_str(warp_cmd)}")
        t0 = time.perf_counter()
        rc = subprocess.run(warp_cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        if rc.returncode != 0:
            _err(f"gdalwarp failed: {rc.stderr[-300:]}")
            continue
        _ok(f"Warped ortho: {out_tif.name} ({elapsed:.1f}s)")

        # ── Report output stats ───────────────────────────────────────────
        ods = gdal.Open(str(out_tif), gdal.GA_ReadOnly)
        if ods:
            ogt = ods.GetGeoTransform()
            ow, oh = ods.RasterXSize, ods.RasterYSize
            xmin, xmax = ogt[0], ogt[0] + ow * ogt[1]
            ymax, ymin = ogt[3], ogt[3] + oh * ogt[5]
            _ok(f"Output: {ow}x{oh}, E: {xmin:.0f}–{xmax:.0f}, N: {ymin:.0f}–{ymax:.0f}")
            ods = None

        # ── Save GCP residuals CSV ────────────────────────────────────────
        csv_path = out_dir / f"{img_id}_gcp_residuals.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "pid", "proj_e", "proj_n", "true_e", "true_n", "de", "dn", "dist",
            ])
            writer.writeheader()
            for r in residuals:
                writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v
                                 for k, v in r.items()})
        _ok(f"Residuals CSV: {csv_path.name}")

        # ── Cleanup tmp ───────────────────────────────────────────────────
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    _section("Stage B3 Complete")
    _ok(f"Results in: {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Stage B3 — Ortho polynomial correction using dem2gcp GCPs",
    )
    ap.add_argument("--pair-dir", required=True, type=Path,
                    help="Path to results_ASP/<pair_name> directory")
    ap.add_argument("--img1", required=True, help="First image ID (F camera)")
    ap.add_argument("--img2", required=True, help="Second image ID (A camera)")
    ap.add_argument("--epsg", required=True, help="Processing CRS (e.g. EPSG:2100)")
    ap.add_argument("--order", type=int, default=2,
                    help="Polynomial order for gdalwarp (default: 2)")
    ap.add_argument("--max-gcp", type=int, default=50,
                    help="Max GCPs to use after subsampling (default: 50)")
    ap.add_argument("--tr", type=float, default=12.0,
                    help="Output resolution in meters (default: 12.0)")
    ap.add_argument("--dem", type=Path, default=None,
                    help="Explicit DEM path (default: auto-discover in pair_dir/dem/)")
    args = ap.parse_args()

    run_ortho_correction(
        pair_dir=args.pair_dir.resolve(),
        img1=args.img1,
        img2=args.img2,
        epsg=args.epsg,
        order=args.order,
        max_gcp=args.max_gcp,
        tr=args.tr,
        dem_override=args.dem.resolve() if args.dem else None,
    )


if __name__ == "__main__":
    main()
