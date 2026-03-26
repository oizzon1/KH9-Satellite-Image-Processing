#!/usr/bin/env python3
"""Stage C2 — NITF RPC refinement with GCPs.

Adjusts the RPC sensor model inside a NITF using ground control points,
so that all downstream products (ortho, DEM) benefit from the correction
without any image resampling.

Correction models (--order flag):
  1  Affine (6 params): translation + rotation + scale
  2  2nd-order polynomial (12 params): + oblique-view distortion
  3  3rd-order polynomial (20 params): higher-order distortion

GCP sources:
  --dem2gcp-file   ASP dem2gcp .gcp file  (sub16 pixel coords → auto-converted)
  --gcp-csv        Manual CSV with columns: lon, lat, h, nitf_col, nitf_row

Usage:
    python stage_c2_rpc_refinement.py \\
        --pair-dir results_ASP/<pair_name> \\
        --nitf-dir results_NITF-RPC/<pair_name>/NITF_Images/<img_id> \\
        --img-id D3C1213-200366F027 \\
        [--dem2gcp-file dem2gcp/dem2gcp.gcp] \\
        [--gcp-csv manual_gcps.csv] \\
        [--order 1] [--max-gcp 200]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOSAICS_ROOT = REPO_ROOT / "data" / "images" / "mosaics"

# ---------------------------------------------------------------------------
# Logging helpers (project standard)
# ---------------------------------------------------------------------------
CLR_RESET = "\033[0m"
CLR_BLUE = "\033[1;34m"
CLR_CYAN = "\033[1;36m"
CLR_GREEN = "\033[1;32m"
CLR_YELLOW = "\033[1;33m"
CLR_RED = "\033[1;31m"

SIGNATURE_AUTHOR = "Panagiotis Fragkos, PhDc"
SIGNATURE_LAB = "NTUA/SRSE-GE/Photogrammetry Lab, 2026"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _step(msg: str) -> None:
    print(f"{CLR_BLUE}[{_ts()}] STEP{CLR_RESET} {msg}")

def _ok(msg: str) -> None:
    print(f"{CLR_GREEN}[{_ts()}] OK  {CLR_RESET} {msg}")

def _warn(msg: str) -> None:
    print(f"{CLR_YELLOW}[{_ts()}] WARN{CLR_RESET} {msg}")

def _err(msg: str) -> None:
    print(f"{CLR_RED}[{_ts()}] ERROR{CLR_RESET} {msg}", file=sys.stderr)

def _section(title: str) -> None:
    bar = "=" * max(24, len(title) + 4)
    print(f"\n{CLR_CYAN}{bar}{CLR_RESET}")
    print(f"{CLR_CYAN}  {title}{CLR_RESET}")
    print(f"{CLR_CYAN}{bar}{CLR_RESET}")


# ---------------------------------------------------------------------------
# RPC model — forward evaluation  (lon, lat, h) → (sample, line)
# ---------------------------------------------------------------------------

class RPCModel:
    """Rational Polynomial Coefficients model for ground → image mapping."""

    def __init__(self, rpc_md: Dict[str, str]):
        self.line_off = float(rpc_md["LINE_OFF"])
        self.line_scale = float(rpc_md["LINE_SCALE"])
        self.samp_off = float(rpc_md["SAMP_OFF"])
        self.samp_scale = float(rpc_md["SAMP_SCALE"])
        self.lat_off = float(rpc_md["LAT_OFF"])
        self.lat_scale = float(rpc_md["LAT_SCALE"])
        self.long_off = float(rpc_md["LONG_OFF"])
        self.long_scale = float(rpc_md["LONG_SCALE"])
        self.height_off = float(rpc_md["HEIGHT_OFF"])
        self.height_scale = float(rpc_md["HEIGHT_SCALE"])

        self.line_num = np.array([float(x) for x in rpc_md["LINE_NUM_COEFF"].split()])
        self.line_den = np.array([float(x) for x in rpc_md["LINE_DEN_COEFF"].split()])
        self.samp_num = np.array([float(x) for x in rpc_md["SAMP_NUM_COEFF"].split()])
        self.samp_den = np.array([float(x) for x in rpc_md["SAMP_DEN_COEFF"].split()])

    def _poly20(self, coeffs: np.ndarray, P: np.ndarray, L: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Evaluate 20-term cubic polynomial."""
        return (
            coeffs[0]
            + coeffs[1] * L + coeffs[2] * P + coeffs[3] * H
            + coeffs[4] * L * P + coeffs[5] * L * H + coeffs[6] * P * H
            + coeffs[7] * L * L + coeffs[8] * P * P + coeffs[9] * H * H
            + coeffs[10] * P * L * H
            + coeffs[11] * L * L * L
            + coeffs[12] * L * P * P + coeffs[13] * L * H * H
            + coeffs[14] * L * L * P
            + coeffs[15] * P * P * P
            + coeffs[16] * P * H * H + coeffs[17] * L * L * H
            + coeffs[18] * P * P * H
            + coeffs[19] * H * H * H
        )

    def forward(
        self, lon: np.ndarray, lat: np.ndarray, h: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(lon, lat, h) → (sample, line) in NITF pixel coordinates."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        h = np.asarray(h, dtype=np.float64)

        P = (lat - self.lat_off) / self.lat_scale
        L = (lon - self.long_off) / self.long_scale
        H = (h - self.height_off) / self.height_scale

        line_n = self._poly20(self.line_num, P, L, H) / self._poly20(self.line_den, P, L, H)
        samp_n = self._poly20(self.samp_num, P, L, H) / self._poly20(self.samp_den, P, L, H)

        line = line_n * self.line_scale + self.line_off
        samp = samp_n * self.samp_scale + self.samp_off
        return samp, line  # (column, row)

    def to_dict(self) -> Dict[str, str]:
        """Export back to GDAL RPC metadata dict."""
        def _fmt_coeffs(c: np.ndarray) -> str:
            return " ".join(f"{v:.15e}" for v in c)
        return {
            "LINE_OFF": f"{self.line_off:.6f}",
            "LINE_SCALE": f"{self.line_scale:.6f}",
            "SAMP_OFF": f"{self.samp_off:.6f}",
            "SAMP_SCALE": f"{self.samp_scale:.6f}",
            "LAT_OFF": f"{self.lat_off:.15f}",
            "LAT_SCALE": f"{self.lat_scale:.15f}",
            "LONG_OFF": f"{self.long_off:.15f}",
            "LONG_SCALE": f"{self.long_scale:.15f}",
            "HEIGHT_OFF": f"{self.height_off:.6f}",
            "HEIGHT_SCALE": f"{self.height_scale:.6f}",
            "LINE_NUM_COEFF": _fmt_coeffs(self.line_num),
            "LINE_DEN_COEFF": _fmt_coeffs(self.line_den),
            "SAMP_NUM_COEFF": _fmt_coeffs(self.samp_num),
            "SAMP_DEN_COEFF": _fmt_coeffs(self.samp_den),
            "ERR_BIAS": "0",
            "ERR_RAND": "0",
        }


# ---------------------------------------------------------------------------
# RPC reading / writing
# ---------------------------------------------------------------------------

def read_rpc_from_nitf(ntf_path: Path) -> Tuple[RPCModel, int, int]:
    """Read RPC metadata and image size from a NITF file."""
    ds = gdal.Open(str(ntf_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open {ntf_path}")
    w, h = ds.RasterXSize, ds.RasterYSize
    md = ds.GetMetadata("RPC")
    ds = None
    if not md:
        raise RuntimeError(f"No RPC metadata in {ntf_path}")
    return RPCModel(md), w, h


def embed_signature_sidecar(raster_path: Path) -> None:
    ds = gdal.Open(str(raster_path), gdal.GA_Update)
    if ds is None:
        _warn(f"Could not open raster for signature metadata: {raster_path}")
        return
    ds.SetMetadataItem("KH_SIGNATURE_AUTHOR", SIGNATURE_AUTHOR)
    ds.SetMetadataItem("KH_SIGNATURE_LAB", SIGNATURE_LAB)
    ds.FlushCache()
    ds = None


def replace_nitf_in_place(src_ntf: Path, refined_tmp_ntf: Path) -> None:
    src_aux = src_ntf.with_suffix(src_ntf.suffix + ".aux.xml")
    tmp_aux = refined_tmp_ntf.with_suffix(refined_tmp_ntf.suffix + ".aux.xml")

    # Replace main NITF
    refined_tmp_ntf.replace(src_ntf)

    # Replace sidecar if present from refined write
    if src_aux.exists():
        try:
            src_aux.unlink()
        except OSError as e:
            _warn(f"Could not remove old sidecar {src_aux}: {e}")
    if tmp_aux.exists():
        tmp_aux.replace(src_aux)

    embed_signature_sidecar(src_ntf)


def write_refined_nitf(
    src_ntf: Path,
    dst_ntf: Path,
    rpc: RPCModel,
    width: int,
    height: int,
) -> None:
    """Create a new NITF with updated RPC00B, copying pixel data from src.

    Important: keep source IGEOLO unchanged. Recomputing IGEOLO from a partially
    constrained refined RPC can corrupt NITF corner geolocation even when local
    GCP residuals are good.
    """
    src_ds = gdal.Open(str(src_ntf), gdal.GA_ReadOnly)
    if src_ds is None:
        raise RuntimeError(f"Cannot open source NITF: {src_ntf}")
    src_igeolo = src_ds.GetMetadataItem("NITF_IGEOLO", "")
    src_ds = None

    # gdal_translate reads RPC from source; use a temporary VRT with updated RPC.
    import tempfile as _tf
    with _tf.TemporaryDirectory() as tmpd2:
        src_vrt = Path(tmpd2) / "source_with_rpc.vrt"
        gdal.Translate(str(src_vrt), str(src_ntf), format="VRT")

        # Strip GCPList inherited from NITF IGEOLO — these 4 corner GCPs
        # define an affine georeference that conflicts with the RPC model.
        # Without removal, gdal_translate produces rotated/warped output.
        import xml.etree.ElementTree as ET
        tree = ET.parse(str(src_vrt))
        root = tree.getroot()
        for tag in ("GCPList", "SRS", "GeoTransform"):
            for elem in root.findall(tag):
                root.remove(elem)
        tree.write(str(src_vrt), xml_declaration=True, encoding="UTF-8")

        vrt_ds = gdal.Open(str(src_vrt), gdal.GA_Update)
        vrt_ds.SetMetadata(rpc.to_dict(), "RPC")
        vrt_ds.FlushCache()
        vrt_ds = None

        translate_cmd = [
            "gdal_translate",
            "-of", "NITF",
            "-co", "FHDR=NITF02.10",
            "-co", "BLOCKXSIZE=512",
            "-co", "BLOCKYSIZE=512",
            "-co", "RPC00B=YES",
            "-co", "RPCTXT=NO",
            "-co", "ICORDS=D",
        ]
        if src_igeolo:
            translate_cmd.extend(["-co", f"IGEOLO={src_igeolo}"])
        translate_cmd.extend([str(src_vrt), str(dst_ntf)])

        _step(f"Writing refined NITF: {dst_ntf.name}")
        rc = subprocess.run(translate_cmd, capture_output=True, text=True)
        if rc.returncode != 0:
            _err(f"gdal_translate failed: {rc.stderr[-500:]}")
            raise RuntimeError("NITF write failed")

    embed_signature_sidecar(dst_ntf)
    _ok(f"Refined NITF: {dst_ntf}")


# ---------------------------------------------------------------------------
# GCP parsing
# ---------------------------------------------------------------------------

def parse_dem2gcp_file(gcp_file: Path) -> List[Dict[str, Any]]:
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
        try:
            pid = int(parts[0])
            lat = float(parts[1])
            lon = float(parts[2])
            h = float(parts[3])
        except ValueError:
            continue

        observations = []
        idx = 7
        while idx + 4 < len(parts):
            try:
                observations.append({
                    "image": parts[idx],
                    "col": float(parts[idx + 1]),
                    "row": float(parts[idx + 2]),
                })
            except ValueError:
                pass
            idx += 5

        points.append({
            "pid": pid, "lat": lat, "lon": lon, "h": h,
            "observations": observations,
        })
    return points


def parse_gcp_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Parse manual GCP CSV: lon, lat, h, nitf_col, nitf_row"""
    points = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            points.append({
                "pid": i,
                "lon": float(row["lon"]),
                "lat": float(row["lat"]),
                "h": float(row["h"]),
                "nitf_col": float(row["nitf_col"]),
                "nitf_row": float(row["nitf_row"]),
            })
    return points


# ---------------------------------------------------------------------------
# Sub16 → NITF pixel conversion
# ---------------------------------------------------------------------------

def estimate_tile_xoff(
    rpc: RPCModel,
    gcps: List[Dict[str, Any]],
    sub16_w: int,
    full_w: int,
    nitf_w: int,
    nitf_h: int,
) -> float:
    """Estimate the full-res mosaic column offset of this NITF tile.

    Pre-filters to GCPs whose RPC-predicted position falls within the tile
    pixel bounds (only those belong to this tile). Then uses median offset
    for robustness.
    """
    sx = full_w / sub16_w
    # First pass: find GCPs whose RPC prediction falls inside this tile
    margin = nitf_w * 0.1  # 10% margin
    offsets = []
    for g in gcps:
        pred_col, pred_row = rpc.forward(
            np.array([g["lon"]]), np.array([g["lat"]]), np.array([g["h"]])
        )
        pc, pr = float(pred_col[0]), float(pred_row[0])
        # Only use GCPs that the RPC places within (or near) this tile
        if -margin <= pc <= nitf_w + margin and -margin <= pr <= nitf_h + margin:
            col_fullres = g["sub16_col"] * sx
            offsets.append(col_fullres - pc)

    if not offsets:
        # Fallback: use all GCPs, cluster by offset to find dominant group
        _warn("No GCPs fall within tile RPC bounds. Using clustering fallback.")
        all_offsets = []
        for g in gcps:
            pred_col, _ = rpc.forward(
                np.array([g["lon"]]), np.array([g["lat"]]), np.array([g["h"]])
            )
            all_offsets.append(g["sub16_col"] * sx - float(pred_col[0]))
        if not all_offsets:
            raise RuntimeError("No GCPs available to estimate tile offset")
        # Take the largest cluster near the median
        arr = np.array(all_offsets)
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        mask = np.abs(arr - med) < max(3 * mad * 1.4826, nitf_w * 0.5)
        offsets = arr[mask].tolist()
        if not offsets:
            offsets = all_offsets

    xoff = float(np.median(offsets))
    std = float(np.std(offsets))
    _ok(f"Estimated tile_xoff = {xoff:.0f}px (std = {std:.0f}px, n = {len(offsets)})")
    return xoff


def convert_dem2gcp_to_nitf_pixels(
    gcps: List[Dict[str, Any]],
    img_id: str,
    rpc: RPCModel,
    nitf_w: int,
    nitf_h: int,
    sub16_path: Path,
    fullres_path: Path,
) -> List[Dict[str, Any]]:
    """Convert dem2gcp GCPs (sub16 pixel coords) to NITF pixel coords.

    Filters to GCPs that fall within this NITF tile.
    """
    # Get dimensions for scale computation
    sub16_ds = gdal.Open(str(sub16_path), gdal.GA_ReadOnly)
    sub16_w = sub16_ds.RasterXSize
    sub16_h = sub16_ds.RasterYSize
    sub16_ds = None

    full_ds = gdal.Open(str(fullres_path), gdal.GA_ReadOnly)
    full_w = full_ds.RasterXSize
    full_h = full_ds.RasterYSize
    full_ds = None

    sx = full_w / sub16_w
    sy = full_h / sub16_h
    _ok(f"Scale factors: sx = {sx:.4f}, sy = {sy:.4f}")

    # Extract observations for this image
    img_gcps = []
    for g in gcps:
        for obs in g["observations"]:
            if img_id in obs["image"]:
                img_gcps.append({
                    "pid": g["pid"],
                    "lon": g["lon"],
                    "lat": g["lat"],
                    "h": g["h"],
                    "sub16_col": obs["col"],
                    "sub16_row": obs["row"],
                })
                break

    if not img_gcps:
        _warn(f"No GCPs found for image {img_id}")
        return []

    _ok(f"Found {len(img_gcps)} GCPs for {img_id}")

    # Estimate tile column offset
    tile_xoff = estimate_tile_xoff(rpc, img_gcps, sub16_w, full_w, nitf_w, nitf_h)

    # Convert and filter to tile extent
    result = []
    margin = 50  # pixels margin outside tile
    for g in img_gcps:
        nitf_col = g["sub16_col"] * sx - tile_xoff
        nitf_row = g["sub16_row"] * sy

        if (-margin <= nitf_col <= nitf_w + margin and
                -margin <= nitf_row <= nitf_h + margin):
            result.append({
                "pid": g["pid"],
                "lon": g["lon"],
                "lat": g["lat"],
                "h": g["h"],
                "nitf_col": nitf_col,
                "nitf_row": nitf_row,
            })

    _ok(f"GCPs within tile extent: {len(result)}/{len(img_gcps)}")
    return result


# ---------------------------------------------------------------------------
# Correction model fitting
# ---------------------------------------------------------------------------

def _design_matrix(col: np.ndarray, row: np.ndarray, order: int) -> np.ndarray:
    """Build design matrix for polynomial correction.

    Order 1 (affine, 6 params):     1, col, row
    Order 2 (2nd-degree, 12 params): + col², col·row, row²
    Order 3 (3rd-degree, 20 params): + col³, col²·row, col·row², row³
    """
    terms = [np.ones_like(col), col, row]
    if order >= 2:
        terms.extend([col ** 2, col * row, row ** 2])
    if order >= 3:
        terms.extend([col ** 3, col ** 2 * row, col * row ** 2, row ** 3])
    return np.column_stack(terms)


def fit_correction(
    pred_col: np.ndarray,
    pred_row: np.ndarray,
    actual_col: np.ndarray,
    actual_row: np.ndarray,
    order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit polynomial correction: actual = f(predicted).

    Returns (col_coeffs, row_coeffs) for the polynomial model.
    """
    # Normalize to [-1, 1] for numerical stability
    col_center = np.mean(pred_col)
    col_scale = max(np.std(pred_col), 1.0)
    row_center = np.mean(pred_row)
    row_scale = max(np.std(pred_row), 1.0)

    cn = (pred_col - col_center) / col_scale
    rn = (pred_row - row_center) / row_scale

    A = _design_matrix(cn, rn, order)

    # Least-squares fit for column and row corrections separately
    col_coeffs, col_res, _, _ = np.linalg.lstsq(A, actual_col, rcond=None)
    row_coeffs, row_res, _, _ = np.linalg.lstsq(A, actual_row, rcond=None)

    # Pack normalization info with coefficients
    return (
        np.concatenate([[col_center, col_scale, row_center, row_scale], col_coeffs]),
        np.concatenate([[col_center, col_scale, row_center, row_scale], row_coeffs]),
    )


def apply_correction(
    col: np.ndarray,
    row: np.ndarray,
    col_coeffs: np.ndarray,
    row_coeffs: np.ndarray,
    order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply polynomial correction to pixel coordinates."""
    col_center, col_scale = col_coeffs[0], col_coeffs[1]
    row_center, row_scale = col_coeffs[2], col_coeffs[3]
    cn = (col - col_center) / col_scale
    rn = (row - row_center) / row_scale

    A = _design_matrix(cn, rn, order)
    new_col = A @ col_coeffs[4:]

    # Row coefficients use same normalization
    cn2 = (col - row_coeffs[0]) / row_coeffs[1]
    rn2 = (row - row_coeffs[2]) / row_coeffs[3]
    A2 = _design_matrix(cn2, rn2, order)
    new_row = A2 @ row_coeffs[4:]

    return new_col, new_row


# ---------------------------------------------------------------------------
# RPC re-fitting from corrected ground→image samples
# ---------------------------------------------------------------------------

def refit_rpc(
    original_rpc: RPCModel,
    col_coeffs: np.ndarray,
    row_coeffs: np.ndarray,
    order: int,
    n_grid: int = 30,
    n_height: int = 5,
) -> RPCModel:
    """Re-fit RPC coefficients incorporating the polynomial correction.

    Samples the corrected forward model on a dense 3D grid and fits new
    RPC numerator/denominator coefficients via least-squares.
    """
    rpc = original_rpc

    # 3D sampling grid within RPC validity range
    lon_vals = np.linspace(
        rpc.long_off - rpc.long_scale, rpc.long_off + rpc.long_scale, n_grid
    )
    lat_vals = np.linspace(
        rpc.lat_off - rpc.lat_scale, rpc.lat_off + rpc.lat_scale, n_grid
    )
    h_vals = np.linspace(
        rpc.height_off - rpc.height_scale, rpc.height_off + rpc.height_scale, n_height
    )

    lon_3d, lat_3d, h_3d = np.meshgrid(lon_vals, lat_vals, h_vals, indexing="ij")
    lon_flat = lon_3d.ravel()
    lat_flat = lat_3d.ravel()
    h_flat = h_3d.ravel()

    # Original RPC prediction
    orig_samp, orig_line = rpc.forward(lon_flat, lat_flat, h_flat)

    # Apply polynomial correction
    corr_samp, corr_line = apply_correction(
        orig_samp, orig_line, col_coeffs, row_coeffs, order
    )

    # Normalize ground coordinates (same normalization as original)
    P = (lat_flat - rpc.lat_off) / rpc.lat_scale
    L = (lon_flat - rpc.long_off) / rpc.long_scale
    H = (h_flat - rpc.height_off) / rpc.height_scale

    # Target normalized image coordinates
    line_n = (corr_line - rpc.line_off) / rpc.line_scale
    samp_n = (corr_samp - rpc.samp_off) / rpc.samp_scale

    # Build the 20-term polynomial basis
    basis = np.column_stack([
        np.ones_like(P),
        L, P, H,
        L * P, L * H, P * H,
        L * L, P * P, H * H,
        P * L * H,
        L ** 3,
        L * P * P, L * H * H,
        L * L * P,
        P ** 3,
        P * H * H, L * L * H,
        P * P * H,
        H ** 3,
    ])

    # Refit numerators only — keep original denominators fixed.
    # This turns the nonlinear rational fit into a stable linear LS problem.
    # target_n = Num_new / Den_old  →  Num_new = target_n * Den_old
    line_den_vals = rpc._poly20(rpc.line_den, P, L, H)
    samp_den_vals = rpc._poly20(rpc.samp_den, P, L, H)

    line_rhs = line_n * line_den_vals  # target numerator values
    samp_rhs = samp_n * samp_den_vals

    new_line_num, _, _, _ = np.linalg.lstsq(basis, line_rhs, rcond=None)
    new_samp_num, _, _, _ = np.linalg.lstsq(basis, samp_rhs, rcond=None)

    # Build new RPC (denominators unchanged)
    new_rpc = RPCModel(rpc.to_dict())
    new_rpc.line_num = new_line_num
    new_rpc.samp_num = new_samp_num

    # Validate: RMS of refit residuals on the same grid
    check_samp, check_line = new_rpc.forward(lon_flat, lat_flat, h_flat)
    rms_samp = float(np.sqrt(np.mean((check_samp - corr_samp) ** 2)))
    rms_line = float(np.sqrt(np.mean((check_line - corr_line) ** 2)))
    _ok(f"RPC refit residual RMS: samp={rms_samp:.4f}px, line={rms_line:.4f}px "
        f"(on {len(lon_flat)} grid points)")

    return new_rpc




# ---------------------------------------------------------------------------
# Outlier filtering
# ---------------------------------------------------------------------------

def filter_outliers(
    gcps: List[Dict[str, Any]],
    pred_col: np.ndarray,
    pred_row: np.ndarray,
    sigma_factor: float = 3.0,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Remove GCPs whose predicted-vs-actual offset is > sigma_factor × MAD."""
    actual_col = np.array([g["nitf_col"] for g in gcps])
    actual_row = np.array([g["nitf_row"] for g in gcps])

    d_col = actual_col - pred_col
    d_row = actual_row - pred_row
    dist = np.sqrt(d_col ** 2 + d_row ** 2)

    median_dist = np.median(dist)
    mad = np.median(np.abs(dist - median_dist))
    threshold = median_dist + sigma_factor * max(mad * 1.4826, 10.0)

    mask = dist <= threshold
    n_removed = int(np.sum(~mask))
    if n_removed > 0:
        _warn(f"Removed {n_removed} outlier GCPs (threshold: {threshold:.1f}px, "
              f"median: {median_dist:.1f}px, MAD: {mad:.1f}px)")

    gcps_clean = [g for g, m in zip(gcps, mask) if m]
    return gcps_clean, pred_col[mask], pred_row[mask]


# ---------------------------------------------------------------------------
# Minimum GCPs per correction order
# ---------------------------------------------------------------------------

ORDER_NAMES = {1: "affine", 2: "2nd-order polynomial", 3: "3rd-order polynomial"}
# Each coordinate (col, row) is fitted independently
# Affine: 3 params each = 6 total → min 3 GCPs
# 2nd order: 6 params each = 12 total → min 6 GCPs
# 3rd order: 10 params each = 20 total → min 10 GCPs
MIN_GCPS = {1: 4, 2: 7, 3: 12}


# ---------------------------------------------------------------------------
# Main refinement pipeline
# ---------------------------------------------------------------------------

def run_rpc_refinement(
    nitf_path: Path,
    img_id: str,
    order: int,
    gcps: List[Dict[str, Any]],
    max_gcp: int,
    out_dir: Path,
) -> Optional[Path]:
    """Run RPC refinement for a single NITF tile."""

    _section(f"RPC refinement: {nitf_path.name}")
    _ok(f"Correction model: order {order} ({ORDER_NAMES[order]})")
    _ok(f"Input GCPs: {len(gcps)}")

    if len(gcps) < MIN_GCPS[order]:
        _err(f"Need at least {MIN_GCPS[order]} GCPs for order {order}, "
             f"have {len(gcps)}. Skipping.")
        return None

    # Subsample if needed (spatially uniform)
    if len(gcps) > max_gcp:
        step = max(1, len(gcps) // max_gcp)
        # Sort by pid (spatially distributed from dem2gcp grid)
        gcps_sorted = sorted(gcps, key=lambda g: g["pid"])
        gcps = gcps_sorted[::step][:max_gcp]
        _ok(f"Subsampled to {len(gcps)} GCPs")

    # ── Read RPC ──────────────────────────────────────────────────────────
    _step("Reading NITF RPC")
    rpc, nitf_w, nitf_h = read_rpc_from_nitf(nitf_path)
    _ok(f"NITF: {nitf_w}×{nitf_h}, SAMP_OFF={rpc.samp_off:.1f}, LINE_OFF={rpc.line_off:.1f}")

    # ── Evaluate current RPC at GCP ground positions ─────────────────────
    _step("Evaluating current RPC at GCP positions")
    lons = np.array([g["lon"] for g in gcps])
    lats = np.array([g["lat"] for g in gcps])
    heights = np.array([g["h"] for g in gcps])

    pred_col, pred_row = rpc.forward(lons, lats, heights)

    actual_col = np.array([g["nitf_col"] for g in gcps])
    actual_row = np.array([g["nitf_row"] for g in gcps])

    d_col = actual_col - pred_col
    d_row = actual_row - pred_row
    dist = np.sqrt(d_col ** 2 + d_row ** 2)

    _ok(f"Pre-refinement residuals ({len(gcps)} GCPs):")
    _ok(f"  ΔCol: mean={np.mean(d_col):+.1f}px, std={np.std(d_col):.1f}px")
    _ok(f"  ΔRow: mean={np.mean(d_row):+.1f}px, std={np.std(d_row):.1f}px")
    _ok(f"  Dist: mean={np.mean(dist):.1f}px, median={np.median(dist):.1f}px, "
        f"max={np.max(dist):.1f}px")

    # ── Outlier filter ────────────────────────────────────────────────────
    gcps, pred_col, pred_row = filter_outliers(gcps, pred_col, pred_row)
    actual_col = np.array([g["nitf_col"] for g in gcps])
    actual_row = np.array([g["nitf_row"] for g in gcps])
    lons = np.array([g["lon"] for g in gcps])
    lats = np.array([g["lat"] for g in gcps])
    heights = np.array([g["h"] for g in gcps])

    if len(gcps) < MIN_GCPS[order]:
        _err(f"After outlier removal only {len(gcps)} GCPs remain. "
             f"Need {MIN_GCPS[order]}. Skipping.")
        return None

    # ── Fit correction model ──────────────────────────────────────────────
    _step(f"Fitting {ORDER_NAMES[order]} correction ({len(gcps)} GCPs)")
    col_coeffs, row_coeffs = fit_correction(
        pred_col, pred_row, actual_col, actual_row, order
    )

    # Report fit residuals and do a second-pass outlier removal
    corr_col, corr_row = apply_correction(pred_col, pred_row, col_coeffs, row_coeffs, order)
    fit_d_col = actual_col - corr_col
    fit_d_row = actual_row - corr_row
    fit_dist = np.sqrt(fit_d_col ** 2 + fit_d_row ** 2)

    _ok(f"Post-fit residuals ({len(gcps)} GCPs):")
    _ok(f"  ΔCol: mean={np.mean(fit_d_col):+.2f}px, std={np.std(fit_d_col):.2f}px")
    _ok(f"  ΔRow: mean={np.mean(fit_d_row):+.2f}px, std={np.std(fit_d_row):.2f}px")
    _ok(f"  Dist: mean={np.mean(fit_dist):.2f}px, median={np.median(fit_dist):.2f}px, "
        f"max={np.max(fit_dist):.2f}px")

    # Second-pass: remove post-fit outliers and re-fit
    fit_median = np.median(fit_dist)
    fit_mad = np.median(np.abs(fit_dist - fit_median))
    fit_thresh = fit_median + 3.0 * max(fit_mad * 1.4826, 5.0)
    fit_mask = fit_dist <= fit_thresh
    n_removed_2 = int(np.sum(~fit_mask))
    if n_removed_2 > 0 and int(np.sum(fit_mask)) >= MIN_GCPS[order]:
        _warn(f"Second-pass: removed {n_removed_2} post-fit outliers (threshold: {fit_thresh:.1f}px)")
        gcps = [g for g, m in zip(gcps, fit_mask) if m]
        pred_col = pred_col[fit_mask]
        pred_row = pred_row[fit_mask]
        actual_col = actual_col[fit_mask]
        actual_row = actual_row[fit_mask]
        lons = np.array([g["lon"] for g in gcps])
        lats = np.array([g["lat"] for g in gcps])
        heights = np.array([g["h"] for g in gcps])

        # Re-fit with clean set
        col_coeffs, row_coeffs = fit_correction(
            pred_col, pred_row, actual_col, actual_row, order
        )
        corr_col, corr_row = apply_correction(pred_col, pred_row, col_coeffs, row_coeffs, order)
        fit_dist2 = np.sqrt((actual_col - corr_col) ** 2 + (actual_row - corr_row) ** 2)
        _ok(f"Re-fit residuals ({len(gcps)} GCPs): "
            f"mean={np.mean(fit_dist2):.2f}px, median={np.median(fit_dist2):.2f}px, "
            f"max={np.max(fit_dist2):.2f}px")

    # ── Re-fit RPC with correction absorbed ───────────────────────────────
    _step("Re-fitting RPC coefficients with correction absorbed")
    new_rpc = refit_rpc(rpc, col_coeffs, row_coeffs, order)

    # ── Validate: check new RPC against GCPs ──────────────────────────────
    _step("Validating refined RPC against GCPs")
    new_pred_col, new_pred_row = new_rpc.forward(lons, lats, heights)
    val_d_col = actual_col - new_pred_col
    val_d_row = actual_row - new_pred_row
    val_dist = np.sqrt(val_d_col ** 2 + val_d_row ** 2)

    _ok(f"Refined RPC residuals ({len(gcps)} GCPs):")
    _ok(f"  ΔCol: mean={np.mean(val_d_col):+.2f}px, std={np.std(val_d_col):.2f}px")
    _ok(f"  ΔRow: mean={np.mean(val_d_row):+.2f}px, std={np.std(val_d_row):.2f}px")
    _ok(f"  Dist: mean={np.mean(val_dist):.2f}px, median={np.median(val_dist):.2f}px, "
        f"max={np.max(val_dist):.2f}px")

    # ── Write refined NITF ────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_refined_ntf = out_dir / nitf_path.name.replace(".ntf", "__tmp_refined.ntf")
    write_refined_nitf(nitf_path, tmp_refined_ntf, new_rpc, nitf_w, nitf_h)
    replace_nitf_in_place(nitf_path, tmp_refined_ntf)
    _ok(f"Overwrote original NITF with refined RPC: {nitf_path.name}")

    # ── Save residuals CSV ────────────────────────────────────────────────
    csv_path = out_dir / nitf_path.name.replace(".ntf", "_rpc_residuals.csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pid", "lon", "lat", "h",
            "actual_col", "actual_row",
            "orig_pred_col", "orig_pred_row", "orig_dist",
            "refined_pred_col", "refined_pred_row", "refined_dist",
        ])
        for i, g in enumerate(gcps):
            writer.writerow([
                g["pid"],
                f"{g['lon']:.8f}", f"{g['lat']:.8f}", f"{g['h']:.3f}",
                f"{actual_col[i]:.2f}", f"{actual_row[i]:.2f}",
                f"{pred_col[i]:.2f}", f"{pred_row[i]:.2f}",
                f"{np.sqrt((actual_col[i]-pred_col[i])**2 + (actual_row[i]-pred_row[i])**2):.2f}",
                f"{new_pred_col[i]:.2f}", f"{new_pred_row[i]:.2f}", f"{val_dist[i]:.2f}",
            ])
    _ok(f"Residuals CSV: {csv_path.name}")

    return nitf_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Stage C2 — NITF RPC refinement with GCPs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Correction orders:\n"
            "  1  Affine (6 params): translation + rotation + scale\n"
            "  2  2nd-order polynomial (12 params): + oblique-view distortion\n"
            "  3  3rd-order polynomial (20 params): higher-order distortion\n"
        ),
    )
    ap.add_argument("--pair-dir", required=True, type=Path,
                    help="Path to results_ASP/<pair_name>")
    ap.add_argument("--nitf-dir", type=Path, default=None,
                    help="Path to results_NITF-RPC/<pair>/NITF_Images/<img>/ "
                         "(auto-discovered if --rpc-root is set)")
    ap.add_argument("--rpc-root", type=Path, default=None,
                    help="Root of NITF-RPC results (default: <repo>/results_kh_derivatives/results_NITF-RPC)")
    ap.add_argument("--mosaics-root", type=Path, default=DEFAULT_MOSAICS_ROOT,
                    help="Mosaics root containing <img_id>/<img_id>_mosaic*.tif (default: data/images/mosaics)")
    ap.add_argument("--img-id", required=True, action="append",
                    help="Image ID(s) to refine (can repeat: --img-id F027 --img-id A028)")
    ap.add_argument("--dem2gcp-file", type=Path, default=None,
                    help="ASP dem2gcp .gcp file (auto-discovered in pair_dir/dem2gcp/)")
    ap.add_argument("--gcp-csv", type=Path, default=None,
                    help="Manual GCP CSV: lon,lat,h,nitf_col,nitf_row")
    ap.add_argument("--order", type=int, default=1, choices=[1, 2, 3],
                    help="Correction order: 1=affine, 2=2nd-degree, 3=3rd-degree (default: 1)")
    ap.add_argument("--max-gcp", type=int, default=200,
                    help="Max GCPs to use after subsampling (default: 200)")
    args = ap.parse_args()

    pair_dir = args.pair_dir.resolve()
    mosaics_root = args.mosaics_root.resolve()

    # ── Discover GCPs ─────────────────────────────────────────────────────
    if args.gcp_csv:
        _step(f"Loading manual GCPs from {args.gcp_csv}")
        manual_gcps = parse_gcp_csv(args.gcp_csv)
        _ok(f"Loaded {len(manual_gcps)} manual GCPs")
        dem2gcp_points = None
    else:
        gcp_file = args.dem2gcp_file
        if gcp_file is None:
            gcp_file = pair_dir / "dem2gcp" / "dem2gcp.gcp"
        if not gcp_file.is_file():
            _warn(
                f"dem2gcp file not found: {gcp_file}\n"
                f"  This typically means dem2gcp stereo failed for this pair.\n"
                f"  Skipping RPC refinement — NITF RPCs will use the unrefined model."
            )
            sys.exit(0)
        _step(f"Parsing dem2gcp GCPs: {gcp_file}")
        dem2gcp_points = parse_dem2gcp_file(gcp_file)
        _ok(f"Parsed {len(dem2gcp_points)} GCPs")
        manual_gcps = None

    # ── Discover NITF root ────────────────────────────────────────────────
    if args.rpc_root:
        rpc_root = args.rpc_root.resolve()
    else:
        # Default: same-level as results_ASP
        rpc_root = pair_dir.parent.parent / "results_NITF-RPC"
    pair_name = pair_dir.name

    # ── Process each image ────────────────────────────────────────────────
    n_ok, n_fail = 0, 0
    for img_id in args.img_id:
        _section(f"Processing {img_id}")

        # Find NITF directory
        if args.nitf_dir:
            ntf_dir = args.nitf_dir.resolve()
        else:
            ntf_dir = rpc_root / pair_name / "NITF_Images" / img_id
            if not ntf_dir.is_dir():
                legacy_ntf_dir = rpc_root / pair_name / "tiles" / img_id
                if legacy_ntf_dir.is_dir():
                    ntf_dir = legacy_ntf_dir
                    _warn(f"Using legacy NITF directory layout for {img_id}: {ntf_dir}")

        if not ntf_dir.is_dir():
            _err(f"NITF directory not found: {ntf_dir}")
            n_fail += 1
            continue

        # Find all NITF tiles
        ntf_files = sorted(ntf_dir.glob(f"{img_id}*_rpc00b.ntf"))
        if not ntf_files:
            ntf_files = sorted(ntf_dir.glob("*_rpc00b.ntf"))
        if not ntf_files:
            _err(f"No *_rpc00b.ntf files in {ntf_dir}")
            n_fail += 1
            continue
        _ok(f"Found {len(ntf_files)} NITF tile(s)")

        # Output directory
        out_dir = ntf_dir  # refined files go alongside originals

        for ntf_path in ntf_files:
            # Cleanup stale legacy refined artifacts (previous C2 behavior)
            legacy_refined = ntf_path.with_name(ntf_path.name.replace(".ntf", "_refined.ntf"))
            legacy_refined_aux = legacy_refined.with_suffix(legacy_refined.suffix + ".aux.xml")
            for stale in [legacy_refined, legacy_refined_aux]:
                if stale.exists():
                    try:
                        stale.unlink()
                    except OSError as e:
                        _warn(f"Could not remove stale file {stale}: {e}")

            rpc, nitf_w, nitf_h = read_rpc_from_nitf(ntf_path)

            # ── Build GCP list for this tile ──────────────────────────────
            if manual_gcps is not None:
                tile_gcps = manual_gcps
            else:
                # Need sub16 and full-res mosaic paths
                mosaic_dir = mosaics_root / img_id
                sub16_path = mosaic_dir / f"{img_id}_mosaic_sub16.tif"
                fullres_path = mosaic_dir / f"{img_id}_mosaic.tif"

                if not sub16_path.is_file():
                    _err(f"Sub16 mosaic not found: {sub16_path}")
                    n_fail += 1
                    continue
                if not fullres_path.is_file():
                    _err(f"Full-res mosaic not found: {fullres_path}")
                    n_fail += 1
                    continue

                tile_gcps = convert_dem2gcp_to_nitf_pixels(
                    dem2gcp_points, img_id, rpc, nitf_w, nitf_h,
                    sub16_path, fullres_path,
                )

            if not tile_gcps:
                _warn(f"No GCPs for tile {ntf_path.name}. Skipping.")
                continue

            result = run_rpc_refinement(
                nitf_path=ntf_path,
                img_id=img_id,
                order=args.order,
                gcps=tile_gcps,
                max_gcp=args.max_gcp,
                out_dir=out_dir,
            )
            if result:
                n_ok += 1
            else:
                n_fail += 1

    # ── Summary ───────────────────────────────────────────────────────────
    _section("Stage C2 Complete")
    _ok(f"Done. ✅ refined={n_ok} ❌ failed={n_fail}")


if __name__ == "__main__":
    main()
