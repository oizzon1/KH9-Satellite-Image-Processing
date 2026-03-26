#!/usr/bin/env python3
"""
Ortho-Tiler — Mosaic & tile ortho images to a tiling scheme.

PhDc Panagiotis Fragkos | NTUA/SRSE-GE | Laboratory of Photogrammetry
"""
from __future__ import annotations

import os
import sys
import time
import tempfile
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# PyInstaller frozen-exe path fix (must run before any GDAL/PROJ import)
# ---------------------------------------------------------------------------
def _fix_pyinstaller_paths():
    if getattr(sys, "frozen", False):
        bundle = Path(sys._MEIPASS)
        os.environ.setdefault("PROJ_LIB", str(bundle / "pyproj" / "proj_dir" / "share" / "proj"))
        os.environ.setdefault("GDAL_DATA", str(bundle / "rasterio" / "gdal_data"))

_fix_pyinstaller_paths()

import fiona  # noqa: E402
import geopandas as gpd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.merge import merge  # noqa: E402
from rasterio.mask import mask as rio_mask  # noqa: E402
from rasterio.warp import calculate_default_transform, reproject, Resampling  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402
from pyproj import CRS as ProjCRS, Transformer  # noqa: E402
from shapely.geometry import box, mapping  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402
from shapely.ops import transform as shapely_transform  # noqa: E402

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QPushButton, QListWidget,
    QComboBox, QCheckBox, QFileDialog, QDialog, QProgressBar,
    QTextEdit, QMessageBox, QGroupBox, QSizePolicy, QAbstractItemView,
    QStyle, QStyleFactory, QRadioButton, QButtonGroup, QFrame,
    QScrollArea, QSplitter,
)

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════
PETROL_BG       = "#0D3B46"
PETROL_BG_DARK  = "#082A32"
PETROL_PANEL    = "#0E4653"
TEXT_MAIN       = "#E9F1F7"
TEXT_MUTED      = "#B8CAD4"
ACCENT          = "#2EC4B6"
MAGENTA_BTN     = "#C2185B"
MAGENTA_HOVER   = "#E91E63"
MAGENTA_PRESSED = "#880E4F"
MAGENTA_LIGHT   = "#F48FB1"

SIGNATURE = (
    "PhDc Panagiotis Fragkos\n"
    "NTUA/SRSE-GE\n"
    "Laboratory of Photogrammetry"
)

CRS_LIST = {
    "GGRS87 / TM87  (EPSG:2100)": 2100,
    "WGS84 lat/lon  (EPSG:4326)": 4326,
    "WGS84 UTM Zone 34N  (EPSG:32634)": 32634,
    "WGS84 UTM Zone 35N  (EPSG:32635)": 32635,
    "WGS84 UTM Zone 34S  (EPSG:32734)": 32734,
    "WGS84 UTM Zone 35S  (EPSG:32735)": 32735,
    "ETRS89 / LAEA  (EPSG:3035)": 3035,
}

# Target CRS includes auto-UTM option
CRS_OPTIONS = {
    **CRS_LIST,
    "WGS84 UTM  (auto zone)": "auto_utm",
}

# Assign CRS includes custom EPSG option
ASSIGN_CRS_OPTIONS = {
    **CRS_LIST,
    "Custom EPSG …": "custom",
}

# Format definitions: (driver, extension, extra_profile_kwargs)
TILE_FORMATS = {
    "GeoTIFF (.tif)":  ("GTiff", ".tif",  {"compress": "lzw", "tiled": True, "blockxsize": 256, "blockysize": 256}),
    "JPEG2000 (.jp2)": ("JP2OpenJPEG", ".jp2", {"quality": "25", "reversible": False}),
}

MOSAIC_FORMATS = {
    "GeoTIFF (.tif)":       ("GTiff", ".tif",  {"compress": "lzw", "tiled": True, "blockxsize": 256, "blockysize": 256}),
    "ERDAS Imagine (.img)": ("HFA",   ".img",  {"compressed": True}),
    "JPEG2000 (.jp2)":      ("JP2OpenJPEG", ".jp2", {"quality": "25", "reversible": False}),
}

TIPS = {
    "ortho": (
        "Add one or more ortho-rectified GeoTIFF images.\n"
        "They will be mosaicked where tiles overlap multiple images."
    ),
    "assign_crs": (
        "Use only if the files lack an embedded CRS.\n"
        "This does NOT reproject — it only tags the data\n"
        "with the chosen coordinate system.\n"
        "If a file already has a correct CRS, leave on 'Use embedded'."
    ),
    "scheme": (
        "Load a vector tiling scheme (Shapefile or GeoJSON).\n"
        "Each polygon feature defines one output tile.\n"
        "The scheme's attribute fields can be used for tile naming."
    ),
    "export": (
        "Optionally limit processing to tiles that intersect an\n"
        "Area of Interest. Leave empty to use the full ortho extent.\n\n"
        "• Tiles whole AOI: individual tiles to output folder.\n"
        "• Mosaiced tiles whole AOI: one merged raster per AOI.\n"
        "• Tiles per feature: subfolder per AOI feature.\n"
        "• Mosaiced tiles per feature: one merged raster per feature.\n\n"
        "Only features that intersect the images are processed."
    ),
    "naming": (
        "Choose how output tiles are named:\n"
        "• Auto: 5-digit X + 5-digit Y from the bottom-left corner\n"
        "• Field: use a value from the tiling scheme's attribute table\n"
        "Leading / trailing text is added to every tile name."
    ),
    "output": (
        "Output Location: base directory for all exports.\n"
        "Defaults to the directory of the loaded images.\n"
        "Output Folder Name: required — all results go inside\n"
        "this folder under the output location."
    ),
    "options": (
        "Target CRS: the coordinate system for the output tiles.\n"
        "'Auto UTM' picks the UTM zone from the ortho centroid.\n"
        "Histogram Matching: equalises brightness across images\n"
        "before mosaicking, using the largest image as reference."
    ),
}


def _make_section_title(text: str) -> QLabel:
    """Create a bold accent-coloured section title label."""
    lbl = QLabel(f"<b>{text}</b>")
    lbl.setStyleSheet(f"color: {ACCENT}; font-size: 12px; background: transparent; border: none;")
    return lbl


def _make_info_label(tip_key: str) -> QLabel:
    """Create a small circled-i label with a tooltip."""
    lbl = QLabel("  \u24d8")  # circled small letter i
    lbl.setFont(QFont("Segoe UI", 10))
    lbl.setStyleSheet(
        f"color: {ACCENT}; background: transparent; border: none;"
    )
    lbl.setToolTip(TIPS.get(tip_key, ""))
    lbl.setCursor(Qt.WhatsThisCursor)
    return lbl


APP_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PETROL_BG};
    color: {TEXT_MAIN};
}}
QGroupBox {{
    border: 1px solid {ACCENT};
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 14px;
    font-weight: bold;
    color: {ACCENT};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}
QLabel {{
    color: {TEXT_MAIN};
}}
QLineEdit {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 4px 6px;
}}
QListWidget {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 2px;
}}
QComboBox {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 4px 8px;
}}
QComboBox QAbstractItemView {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    selection-background-color: {MAGENTA_BTN};
}}
QComboBox::drop-down {{
    border: none;
}}
QCheckBox {{
    color: {TEXT_MAIN};
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {ACCENT};
    border-radius: 3px;
    background: {PETROL_BG_DARK};
}}
QCheckBox::indicator:checked {{
    background: {MAGENTA_BTN};
    border-color: {MAGENTA_BTN};
}}
QRadioButton {{
    color: {TEXT_MAIN};
    spacing: 6px;
}}
QRadioButton::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {ACCENT};
    border-radius: 7px;
    background: {PETROL_BG_DARK};
}}
QRadioButton::indicator:checked {{
    background: {MAGENTA_BTN};
    border-color: {MAGENTA_BTN};
}}
QPushButton {{
    background-color: {MAGENTA_BTN};
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 6px 16px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: {MAGENTA_HOVER};
}}
QPushButton:pressed {{
    background-color: {MAGENTA_PRESSED};
}}
QPushButton:disabled {{
    background-color: {PETROL_PANEL};
    color: {TEXT_MUTED};
}}
QProgressBar {{
    background-color: {PETROL_BG_DARK};
    border: 1px solid {ACCENT};
    border-radius: 4px;
    text-align: center;
    color: {TEXT_MAIN};
    height: 22px;
}}
QProgressBar::chunk {{
    background-color: {MAGENTA_BTN};
    border-radius: 3px;
}}
QTextEdit {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 11px;
}}
QToolTip {{
    background-color: {PETROL_BG_DARK};
    color: {TEXT_MAIN};
    border: 1px solid {ACCENT};
    padding: 6px;
    font-size: 12px;
}}
"""


# ═══════════════════════════════════════════════════════════════════════════
# Icon helper — find the Ortho-Tiler image in the app directory
# ═══════════════════════════════════════════════════════════════════════════
def _find_app_icon() -> Optional[str]:
    """Locate the Ortho-Tiler icon image next to the script / frozen exe."""
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).parent
    else:
        base = Path(__file__).resolve().parent

    for pattern in ("Ortho-Tiler*", "ortho_tiler*", "OrthoTiler*", "icon*"):
        for ext in (".ico", ".png", ".jpg", ".jpeg", ".bmp"):
            for f in base.glob(pattern + ext):
                return str(f)
    return None


def _to_pyproj(crs) -> ProjCRS:
    """Convert any CRS object (rasterio, pyproj, etc.) to pyproj CRS."""
    if isinstance(crs, ProjCRS):
        return crs
    # rasterio CRS → pyproj CRS via WKT
    return ProjCRS.from_user_input(crs)


def _crs_matches_epsg(crs, epsg: int) -> bool:
    """Check if a CRS matches a given EPSG code, tolerant of WKT-only CRS."""
    try:
        pcrs = _to_pyproj(crs)
        code = pcrs.to_epsg()
        if code is not None:
            return code == epsg
        # Fallback: compare to the target via CRS equality
        return pcrs == ProjCRS.from_epsg(epsg)
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════
# Tiling Worker (background thread)
# ═══════════════════════════════════════════════════════════════════════════
class TilingWorker(QThread):
    """Runs the mosaic + tile pipeline in a background thread."""

    progress = pyqtSignal(int, str)        # (percent, message)
    eta_update = pyqtSignal(float)          # seconds remaining
    log = pyqtSignal(str)                   # log line
    finished = pyqtSignal(bool, str)        # (success, message)

    def __init__(
        self,
        ortho_paths: list,
        tiling_scheme_path: str,
        output_dir: str,
        target_crs_key: str,
        histogram_match: bool,
        assign_crs_epsg: Optional[int] = None,
        assign_scheme_crs_epsg: Optional[int] = None,
        naming_mode: str = "auto",
        naming_field: Optional[str] = None,
        naming_prefix: str = "",
        naming_suffix: str = "",
        aoi_path: Optional[str] = None,
        assign_aoi_crs_epsg: Optional[int] = None,
        aoi_mode: str = "whole",
        aoi_feature_field: Optional[str] = None,
        output_folder_name: str = "",
        whole_mosaic_name: Optional[str] = None,
        tile_format: str = "GeoTIFF (.tif)",
        mosaic_format: str = "GeoTIFF (.tif)",
    ):
        super().__init__()
        self.ortho_paths = ortho_paths
        self.tiling_scheme_path = tiling_scheme_path
        self.output_dir = output_dir
        self.target_crs_key = target_crs_key
        self.histogram_match = histogram_match
        self.assign_crs_epsg = assign_crs_epsg
        self.assign_scheme_crs_epsg = assign_scheme_crs_epsg
        self.naming_mode = naming_mode          # "auto" or "field"
        self.naming_field = naming_field
        self.naming_prefix = naming_prefix
        self.naming_suffix = naming_suffix
        self.aoi_path = aoi_path
        self.assign_aoi_crs_epsg = assign_aoi_crs_epsg
        self.aoi_mode = aoi_mode                # "whole", "whole_mosaic", "per_feature", "per_feature_mosaic"
        self.aoi_feature_field = aoi_feature_field
        self.output_folder_name = output_folder_name
        self.whole_mosaic_name = whole_mosaic_name
        self.tile_format = tile_format
        self.mosaic_format = mosaic_format
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    # ------------------------------------------------------------------
    def run(self):
        try:
            self._run_pipeline()
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            self.log.emit(f"\n--- TRACEBACK ---\n{tb}")
            self.finished.emit(False, f"Error: {exc}")

    def _run_pipeline(self):
        self.log.emit("Loading ortho images …")
        ortho_info = self._load_orthos()
        if not ortho_info:
            self.finished.emit(False, "No valid ortho images found.")
            return

        self.log.emit(f"  Loaded {len(ortho_info)} ortho image(s).")

        self.log.emit("Loading tiling scheme …")
        tiles_gdf = gpd.read_file(self.tiling_scheme_path)
        self.log.emit(f"  {len(tiles_gdf)} tile feature(s) loaded.")

        # --- Determine target CRS ---
        target_epsg = self._resolve_target_crs(ortho_info)
        target_crs = ProjCRS.from_epsg(target_epsg)
        self.log.emit(f"  Target CRS: EPSG:{target_epsg}")

        # --- Assign / reproject tiling scheme ---
        if self.assign_scheme_crs_epsg is not None:
            self.log.emit(f"  ℹ️  Assigned EPSG:{self.assign_scheme_crs_epsg} to tiling scheme")
            tiles_gdf = tiles_gdf.set_crs(epsg=self.assign_scheme_crs_epsg, allow_override=True)
        if tiles_gdf.crs is None or not tiles_gdf.crs:
            self.log.emit(f"  ⚠️  Tiling scheme has no CRS — assuming EPSG:{target_epsg}")
            tiles_gdf = tiles_gdf.set_crs(epsg=target_epsg)
        if not _crs_matches_epsg(tiles_gdf.crs, target_epsg):
            tiles_gdf = tiles_gdf.to_crs(epsg=target_epsg)

        # --- Build ortho footprints in target CRS ---
        ortho_boxes = []
        for path, bounds, crs in ortho_info:
            b = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
            if not _crs_matches_epsg(crs, target_epsg):
                transformer = Transformer.from_crs(
                    _to_pyproj(crs), target_crs, always_xy=True
                )
                b = shapely_transform(transformer.transform, b)
            ortho_boxes.append(b)

        # --- Debug: log extents and test direct read ---
        self.log.emit("  Ortho extents (target CRS):")
        for i, ob in enumerate(ortho_boxes):
            self.log.emit(f"    [{i}] {Path(ortho_info[i][0]).name}: {ob.bounds}")
        self.log.emit(f"  Tiling scheme extent: {tiles_gdf.total_bounds}")

        # --- Load AOI if provided ---
        aoi_gdf = None
        if self.aoi_path:
            self.log.emit("Loading AOI …")
            aoi_gdf = gpd.read_file(self.aoi_path)
            if self.assign_aoi_crs_epsg is not None:
                self.log.emit(f"  Assigned EPSG:{self.assign_aoi_crs_epsg} to AOI")
                aoi_gdf = aoi_gdf.set_crs(epsg=self.assign_aoi_crs_epsg, allow_override=True)
            if aoi_gdf.crs is None or not aoi_gdf.crs:
                self.log.emit(f"  AOI has no CRS — assuming EPSG:{target_epsg}")
                aoi_gdf = aoi_gdf.set_crs(epsg=target_epsg)
            if not _crs_matches_epsg(aoi_gdf.crs, target_epsg):
                aoi_gdf = aoi_gdf.to_crs(epsg=target_epsg)
            self.log.emit(f"  AOI extent (after CRS): {aoi_gdf.total_bounds}")
            self.log.emit(f"  AOI features: {len(aoi_gdf)}")

        # --- Optional: histogram matching reference ---
        ref_array = None
        if self.histogram_match:
            self.log.emit("Computing histogram reference …")
            ref_idx = max(range(len(ortho_info)), key=lambda i: ortho_boxes[i].area)
            ref_array = self._read_sampled(ortho_info[ref_idx][0])
            self.log.emit(f"  Reference image: {Path(ortho_info[ref_idx][0]).name}")

        # --- Build region list (whole AOI / per feature / no AOI) ---
        # regions: list of (region_geom_or_None, feature_name_str, feat_idx_or_None)
        regions = []
        is_per_feature = self.aoi_mode in ("per_feature", "per_feature_mosaic")
        is_mosaic_mode = self.aoi_mode in ("whole_mosaic", "per_feature_mosaic")

        # Base output directory: output_dir / output_folder_name
        base_out = Path(self.output_dir) / self.output_folder_name
        base_out.mkdir(parents=True, exist_ok=True)

        if aoi_gdf is not None and is_per_feature:
            for feat_idx in range(len(aoi_gdf)):
                feat = aoi_gdf.iloc[feat_idx]
                feat_name = self._get_feature_name(aoi_gdf, feat_idx)
                regions.append((feat.geometry, feat_name, feat_idx))
        elif aoi_gdf is not None:
            regions.append((aoi_gdf.union_all(), "", None))
        else:
            regions.append((None, "", None))  # no AOI, export to base_out directly

        # Pre-filter per-feature regions: only keep features that intersect orthos
        if is_per_feature and aoi_gdf is not None:
            ortho_union = ortho_boxes[0]
            for ob in ortho_boxes[1:]:
                ortho_union = ortho_union.union(ob)
            filtered = []
            for region_geom, feat_name, feat_idx in regions:
                if region_geom is not None and region_geom.intersects(ortho_union):
                    filtered.append((region_geom, feat_name, feat_idx))
                elif region_geom is not None:
                    self.log.emit(f"  ℹ️  Feature '{feat_name}' does not intersect images — skipped.")
            regions = filtered

        # --- Process each region ---
        t0 = time.time()
        total_success = 0
        total_fail = 0
        grand_total = 0

        for region_geom, feat_name, feat_idx in regions:
            if self._cancelled:
                self.finished.emit(False, "Cancelled by user.")
                return

            # Filter tiles by region
            if region_geom is not None:
                region_tiles = tiles_gdf[tiles_gdf.intersects(region_geom)].copy()
                region_tiles = region_tiles.reset_index(drop=True)
                if region_tiles.empty:
                    self.log.emit(f"\n⚠️  {feat_name or 'AOI'}: no tiles intersect — skipped.")
                    continue
                label = feat_name or "AOI"
                self.log.emit(f"\n{'═' * 50}")
                self.log.emit(f"Region: {label}  ({len(region_tiles)} tiles)")
            else:
                region_tiles = tiles_gdf
                self.log.emit(f"\nProcessing {len(region_tiles)} tiles …")

            # Determine output directory based on mode
            if is_per_feature and not is_mosaic_mode:
                # Tiles per feature → base_out/{feature_name}/
                safe_name = self._safe_name(feat_name) if feat_name else f"feature_{feat_idx}"
                out_dir = base_out / safe_name
            else:
                # All other modes → base_out/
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
                self.log.emit(f"  ⚠️  No ortho images intersect tiles in {feat_name or 'extent'}.")
                continue

            # Process tiles
            total = len(tile_ortho_map)
            grand_total += total
            saved_output_dir = self.output_dir
            self.output_dir = str(out_dir)

            tile_paths_for_mosaic = []  # used only in mosaic mode
            exported_footprints = []   # (tile_name, geometry) for footprint SHP

            for step, (tile_idx, ortho_indices) in enumerate(tile_ortho_map.items()):
                if self._cancelled:
                    self.output_dir = saved_output_dir
                    self.finished.emit(False, "Cancelled by user.")
                    return

                tile_geom = region_tiles.geometry.iloc[tile_idx]
                tile_name = self._compute_tile_name(
                    tile_geom, target_crs, tile_idx, region_tiles,
                )
                elapsed = time.time() - t0
                done_so_far = total_success + total_fail + step
                total_estimated = grand_total  # approximate
                pct = int((done_so_far / max(total_estimated, 1)) * 100)
                self.progress.emit(min(pct, 99), f"{feat_name or 'Tile'} {step+1}/{total}")

                if done_so_far > 0:
                    eta = elapsed / done_so_far * max(total_estimated - done_so_far, 0)
                    self.eta_update.emit(eta)

                try:
                    has_data = self._mosaic_and_clip(
                        ortho_indices, ortho_info, tile_geom,
                        target_epsg, tile_name, ref_array,
                    )
                    if has_data:
                        total_success += 1
                        self.log.emit(f"  ✅ {tile_name}")
                        exported_footprints.append((tile_name, tile_geom))
                        if is_mosaic_mode:
                            tile_paths_for_mosaic.append(str(out_dir / tile_name))
                except Exception as exc:
                    total_fail += 1
                    self.log.emit(f"  ❌ {tile_name}: {exc}")

            # --- Mosaic mode: merge all tiles into a single raster ---
            if is_mosaic_mode and tile_paths_for_mosaic:
                self.log.emit(f"  Mosaicing {len(tile_paths_for_mosaic)} tiles …")
                try:
                    mosaic_name = self._build_mosaic_name(feat_name)
                    mosaic_out_path = base_out / mosaic_name
                    datasets = [rasterio.open(p) for p in tile_paths_for_mosaic]
                    try:
                        mosaic_arr, mosaic_tf = merge(datasets)
                        m_driver, _, m_kwargs = MOSAIC_FORMATS.get(
                            self.mosaic_format, ("GTiff", ".tif", {}))
                        mosaic_profile = datasets[0].profile.copy()
                        mosaic_profile.update(
                            driver=m_driver,
                            height=mosaic_arr.shape[1],
                            width=mosaic_arr.shape[2],
                            transform=mosaic_tf,
                            count=mosaic_arr.shape[0],
                            **m_kwargs,
                        )
                        # Auto BigTIFF for large GeoTIFFs
                        if m_driver == "GTiff" and mosaic_arr.nbytes > 3_500_000_000:
                            mosaic_profile["bigtiff"] = "YES"
                        # Remove GTiff-specific keys for non-GTiff drivers
                        if m_driver != "GTiff":
                            for k in ("compress", "tiled", "blockxsize", "blockysize", "bigtiff"):
                                mosaic_profile.pop(k, None)
                    finally:
                        for ds in datasets:
                            ds.close()
                    with rasterio.open(str(mosaic_out_path), "w", **mosaic_profile) as dst:
                        dst.write(mosaic_arr)
                    self.log.emit(f"  ✅ Mosaic: {mosaic_name}")
                    # Remove individual tiles after successful mosaic
                    for tp in tile_paths_for_mosaic:
                        try:
                            os.unlink(tp)
                        except Exception:
                            pass
                except Exception as exc:
                    self.log.emit(f"  ❌ Mosaic failed: {exc} — individual tiles kept.")

            # --- Export tile footprints shapefile (tile modes only) ---
            if not is_mosaic_mode and exported_footprints:
                try:
                    fp_gdf = gpd.GeoDataFrame(
                        {"tile_name": [n for n, _ in exported_footprints]},
                        geometry=[g for _, g in exported_footprints],
                        crs=f"EPSG:{target_epsg}",
                    )
                    fp_path = out_dir / "tiles_footprints.shp"
                    fp_gdf.to_file(str(fp_path), driver="ESRI Shapefile")
                    self.log.emit(f"  ✅ Footprints: tiles_footprints.shp ({len(fp_gdf)} features)")
                except Exception as exc:
                    self.log.emit(f"  ⚠️  Could not write footprints: {exc}")

            self.output_dir = saved_output_dir

        self.progress.emit(100, "Done")
        self.eta_update.emit(0)
        elapsed_total = time.time() - t0
        summary = f"Done. ✅ {total_success} tiles exported in {elapsed_total:.1f}s."
        if total_fail > 0:
            summary += f" ❌ {total_fail} failed."
        self.finished.emit(True, summary)

    # ------------------------------------------------------------------
    def _load_orthos(self):
        results = []
        for p in self.ortho_paths:
            try:
                with rasterio.open(p) as src:
                    crs = src.crs
                    if self.assign_crs_epsg is not None:
                        crs = ProjCRS.from_epsg(self.assign_crs_epsg)
                        self.log.emit(f"  ℹ️  Assigned EPSG:{self.assign_crs_epsg} → {Path(p).name}")
                    elif crs is None or not crs:
                        self.log.emit(f"  ⚠️  {Path(p).name} has no CRS — skipping (use Assign CRS option)")
                        continue
                    else:
                        crs = _to_pyproj(crs)
                    results.append((p, src.bounds, crs))
            except Exception as exc:
                self.log.emit(f"  ⚠️  Skipping {Path(p).name}: {exc}")
        return results

    def _resolve_target_crs(self, ortho_info):
        epsg = CRS_OPTIONS[self.target_crs_key]
        if epsg != "auto_utm":
            return epsg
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
        self.log.emit(f"  Auto-detected UTM zone {zone} → EPSG:{utm_epsg}")
        return utm_epsg

    # ------------------------------------------------------------------
    def _read_sampled(self, path, max_pixels=1_000_000):
        with rasterio.open(path) as src:
            data = src.read()
        total = data.shape[1] * data.shape[2]
        if total > max_pixels:
            idx = np.random.choice(total, max_pixels, replace=False)
            flat = data.reshape(data.shape[0], -1)[:, idx]
            return flat
        return data.reshape(data.shape[0], -1)

    def _histogram_match_array(self, source, reference):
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

    # ------------------------------------------------------------------
    def _mosaic_and_clip(self, ortho_indices, ortho_info, tile_geom,
                         target_epsg, tile_name, ref_array):
        """Mosaic intersecting orthos, clip to tile geometry, write output."""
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
                    # Reproject to temp file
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

            # --- Single ortho: clip directly from file ---
            if len(src_paths) == 1:
                with rasterio.open(src_paths[0]) as src_ds:
                    if self.histogram_match and ref_array is not None:
                        clipped, clipped_transform = rio_mask(
                            src_ds, geom_geojson, crop=True,
                        )
                        clipped = self._histogram_match_array(clipped, ref_array)
                    else:
                        clipped, clipped_transform = rio_mask(
                            src_ds, geom_geojson, crop=True,
                        )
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
                    if self.histogram_match and ref_array is not None:
                        matched_datasets = []
                        for ds in datasets:
                            data = ds.read()
                            data = self._histogram_match_array(data, ref_array)
                            tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                            tmp_files.append(tmp.name)
                            tmp.close()
                            profile = ds.profile.copy()
                            with rasterio.open(tmp.name, "w", **profile) as dst:
                                dst.write(data)
                            ds.close()
                            matched_datasets.append(rasterio.open(tmp.name))
                        datasets = matched_datasets

                    mosaic, mosaic_transform = merge(datasets)
                    sample_profile = datasets[0].profile.copy()
                finally:
                    for ds in datasets:
                        ds.close()

                from rasterio.io import MemoryFile
                mosaic_profile = sample_profile.copy()
                mosaic_profile.update(
                    driver="GTiff",
                    height=mosaic.shape[1],
                    width=mosaic.shape[2],
                    transform=mosaic_transform,
                    crs=target_crs,
                    count=mosaic.shape[0],
                )
                with MemoryFile() as memfile:
                    with memfile.open(**mosaic_profile) as mem_ds:
                        mem_ds.write(mosaic)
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

            # --- Skip empty tiles (all nodata / zeros) ---
            nodata_val = clip_profile.get("nodata", 0) or 0
            if np.all(clipped == nodata_val):
                return False  # empty tile

            # --- Write final tile in selected format ---
            driver, _, fmt_kwargs = TILE_FORMATS.get(self.tile_format, ("GTiff", ".tif", {}))
            clip_profile.update(driver=driver, **fmt_kwargs)
            # Auto BigTIFF for large GeoTIFFs
            if driver == "GTiff":
                nbytes = clipped.nbytes
                if nbytes > 3_500_000_000:
                    clip_profile["bigtiff"] = "YES"
            # Remove GTiff-specific keys for non-GTiff drivers
            if driver != "GTiff":
                for k in ("compress", "tiled", "blockxsize", "blockysize", "bigtiff"):
                    clip_profile.pop(k, None)

            out_path = Path(self.output_dir) / tile_name
            with rasterio.open(str(out_path), "w", **clip_profile) as dst:
                dst.write(clipped)
            return True  # tile has data

        finally:
            for tf in tmp_files:
                try:
                    os.unlink(tf)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    @staticmethod
    def _safe_name(val):
        return str(val).replace("/", "_").replace("\\", "_").replace(" ", "_").strip()

    def _get_feature_name(self, aoi_gdf, feat_idx):
        """Get the feature name from the selected field, or fall back to index."""
        if self.aoi_feature_field and self.aoi_feature_field in aoi_gdf.columns:
            name = self._safe_name(aoi_gdf.iloc[feat_idx][self.aoi_feature_field])
            if name:
                return name
        return f"feature_{feat_idx}"

    def _build_mosaic_name(self, feat_name):
        """Build mosaic output filename based on mode."""
        _, ext, _ = MOSAIC_FORMATS.get(self.mosaic_format, ("GTiff", ".tif", {}))
        if self.aoi_mode == "whole_mosaic":
            # Whole AOI mosaic: use user-given name
            base = self._safe_name(self.whole_mosaic_name) if self.whole_mosaic_name else "mosaic"
            return f"{base}{ext}"
        else:
            # Per-feature mosaic: {feature_name}_{leading}_mosaic
            parts = [self._safe_name(feat_name)] if feat_name else []
            if self.naming_prefix:
                parts.append(self._safe_name(self.naming_prefix.rstrip("_")))
            parts.append("mosaic")
            return "_".join(parts) + ext

    # ------------------------------------------------------------------
    def _compute_tile_name(self, geom, target_crs, tile_idx=None, tiles_gdf=None):
        prefix = self.naming_prefix
        suffix = self.naming_suffix
        _, ext, _ = TILE_FORMATS.get(self.tile_format, ("GTiff", ".tif", {}))

        if self.naming_mode == "field" and self.naming_field and tiles_gdf is not None:
            field_val = str(tiles_gdf.iloc[tile_idx][self.naming_field])
            base = f"{prefix}{field_val}{suffix}"
        else:
            # Auto: XY from bottom-left, 5 digits each
            # X: prepend 0, take first 5 chars; Y: first 5 digits
            minx, miny, _, _ = geom.bounds
            if target_crs.is_geographic:
                bl = f"{miny:.6f}_{minx:.6f}"
            else:
                x5 = ("0" + str(int(round(abs(minx)))))[:5]
                y5 = str(int(round(abs(miny))))[:5]
                bl = f"{x5}{y5}"
            base = f"{prefix}{bl}{suffix}"
        # Sanitise filename
        base = base.replace("/", "_").replace("\\", "_").replace(" ", "_")
        return f"{base}{ext}"


# ═══════════════════════════════════════════════════════════════════════════
# Progress Dialog
# ═══════════════════════════════════════════════════════════════════════════
class ProgressDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tiling Progress")
        self.setMinimumSize(600, 420)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self.lbl_status = QLabel("Initializing …")
        self.lbl_status.setFont(QFont("Segoe UI", 11, QFont.Bold))
        layout.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)

        self.lbl_eta = QLabel("ETA: calculating …")
        self.lbl_eta.setStyleSheet(f"color: {TEXT_MUTED};")
        layout.addWidget(self.lbl_eta)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setFixedWidth(120)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

    def update_progress(self, pct, msg):
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(msg)

    def update_eta(self, seconds):
        if seconds <= 0:
            self.lbl_eta.setText("ETA: —")
        else:
            m, s = divmod(int(seconds), 60)
            h, m = divmod(m, 60)
            if h > 0:
                self.lbl_eta.setText(f"ETA: ~{h}h {m:02d}m {s:02d}s")
            elif m > 0:
                self.lbl_eta.setText(f"ETA: ~{m}m {s:02d}s")
            else:
                self.lbl_eta.setText(f"ETA: ~{s}s")

    def append_log(self, text):
        self.log_view.append(text)
        self.log_view.verticalScrollBar().setValue(
            self.log_view.verticalScrollBar().maximum()
        )


# ═══════════════════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════════════════
class OrthoTilerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ortho-Tiler")
        self.setMinimumSize(940, 740)
        self.resize(1020, 820)

        # Set window icon
        icon_path = _find_app_icon()
        if icon_path:
            self.setWindowIcon(QIcon(icon_path))

        self._build_ui()
        self._worker = None

    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(10)

        # --- Scrollable content ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setContentsMargins(0, 0, 4, 0)
        scroll_layout.setSpacing(10)
        scroll.setWidget(scroll_widget)
        root.addWidget(scroll, stretch=1)

        # --- Icon + Title ---
        icon_path = _find_app_icon()
        if icon_path:
            lbl_icon = QLabel()
            pix = QPixmap(icon_path).scaled(
                64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation,
            )
            lbl_icon.setPixmap(pix)
            lbl_icon.setAlignment(Qt.AlignCenter)
            lbl_icon.setStyleSheet("border: none; background: transparent;")
            scroll_layout.addWidget(lbl_icon)

        title = QLabel("Ortho-Tiler")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title.setStyleSheet(f"color: {ACCENT};")
        title.setAlignment(Qt.AlignCenter)
        scroll_layout.addWidget(title)

        # --- Ortho Images ---
        grp_ortho = QGroupBox()
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Ortho Images"))
        _grp_title.addWidget(_make_info_label("ortho"))
        _grp_title.addStretch()
        gl = QVBoxLayout(grp_ortho)
        gl.addLayout(_grp_title)
        self.lst_orthos = QListWidget()
        self.lst_orthos.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.lst_orthos.setMinimumHeight(80)
        gl.addWidget(self.lst_orthos)
        btn_row = QHBoxLayout()
        self.btn_add_orthos = QPushButton("Browse …")
        self.btn_remove_orthos = QPushButton("Remove Selected")
        btn_row.addWidget(self.btn_add_orthos)
        btn_row.addWidget(self.btn_remove_orthos)
        btn_row.addStretch()
        gl.addLayout(btn_row)
        scroll_layout.addWidget(grp_ortho)

        # ═══════════════════════════════════════════════════════════════
        #  Two-column section
        #  LEFT:  Assign CRS → Tiling Scheme → Tile Naming
        #  RIGHT: Area of Interest → Output
        # ═══════════════════════════════════════════════════════════════
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # ──────────────── LEFT COLUMN ────────────────
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        # --- Assign CRS to input images ---
        grp_assign = QGroupBox()
        assign_layout = QVBoxLayout(grp_assign)
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Assign CRS to Input Images"))
        _grp_title.addWidget(_make_info_label("assign_crs"))
        _lbl_note = QLabel("Use only if CRS not defined")
        _lbl_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-style: italic;")
        _grp_title.addWidget(_lbl_note)
        _grp_title.addStretch()
        assign_layout.addLayout(_grp_title)

        self.rb_no_assign = QRadioButton("Use embedded CRS (default)")
        self.rb_assign_all = QRadioButton("Override / assign CRS:")
        self.rb_no_assign.setChecked(True)

        self.bg_assign = QButtonGroup(self)
        self.bg_assign.addButton(self.rb_no_assign, 0)
        self.bg_assign.addButton(self.rb_assign_all, 1)

        assign_layout.addWidget(self.rb_no_assign)
        self.lbl_ortho_crs = QLabel("  CRS: (no images loaded)")
        self.lbl_ortho_crs.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        assign_layout.addWidget(self.lbl_ortho_crs)

        assign_row = QHBoxLayout()
        assign_row.addWidget(self.rb_assign_all)
        self.cmb_assign_crs = QComboBox()
        self.cmb_assign_crs.addItems(list(ASSIGN_CRS_OPTIONS.keys()))
        self.cmb_assign_crs.setEnabled(False)
        assign_row.addWidget(self.cmb_assign_crs)
        self.edt_custom_epsg = QLineEdit()
        self.edt_custom_epsg.setPlaceholderText("EPSG code")
        self.edt_custom_epsg.setFixedWidth(100)
        self.edt_custom_epsg.setVisible(False)
        assign_row.addWidget(self.edt_custom_epsg)
        assign_row.addStretch()
        assign_layout.addLayout(assign_row)
        left_col.addWidget(grp_assign)

        self.rb_assign_all.toggled.connect(self._on_assign_toggled)
        self.cmb_assign_crs.currentTextChanged.connect(self._on_assign_crs_changed)

        # --- Tiling Scheme ---
        grp_scheme = QGroupBox()
        scheme_layout = QVBoxLayout(grp_scheme)
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Tiling Scheme"))
        _grp_title.addWidget(_make_info_label("scheme"))
        _grp_title.addStretch()
        scheme_layout.addLayout(_grp_title)

        scheme_file_row = QHBoxLayout()
        self.edt_scheme = QLineEdit()
        self.edt_scheme.setPlaceholderText(".shp / .json / .geojson …")
        self.edt_scheme.setReadOnly(True)
        scheme_file_row.addWidget(self.edt_scheme, stretch=1)
        self.btn_scheme = QPushButton("Browse …")
        scheme_file_row.addWidget(self.btn_scheme)
        scheme_layout.addLayout(scheme_file_row)

        self.rb_scheme_no_assign = QRadioButton("Use embedded CRS")
        self.rb_scheme_assign = QRadioButton("Assign CRS:")
        self.rb_scheme_no_assign.setChecked(True)
        self.bg_scheme_assign = QButtonGroup(self)
        self.bg_scheme_assign.addButton(self.rb_scheme_no_assign, 0)
        self.bg_scheme_assign.addButton(self.rb_scheme_assign, 1)

        scheme_crs_row = QHBoxLayout()
        scheme_crs_row.addWidget(self.rb_scheme_no_assign)
        scheme_crs_row.addWidget(self.rb_scheme_assign)
        self.cmb_scheme_crs = QComboBox()
        self.cmb_scheme_crs.addItems(list(ASSIGN_CRS_OPTIONS.keys()))
        self.cmb_scheme_crs.setEnabled(False)
        scheme_crs_row.addWidget(self.cmb_scheme_crs)
        self.edt_scheme_custom_epsg = QLineEdit()
        self.edt_scheme_custom_epsg.setPlaceholderText("EPSG")
        self.edt_scheme_custom_epsg.setFixedWidth(80)
        self.edt_scheme_custom_epsg.setVisible(False)
        scheme_crs_row.addWidget(self.edt_scheme_custom_epsg)
        scheme_layout.addLayout(scheme_crs_row)

        self.lbl_scheme_crs = QLabel("  CRS: (no file loaded)")
        self.lbl_scheme_crs.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        scheme_layout.addWidget(self.lbl_scheme_crs)
        left_col.addWidget(grp_scheme)

        self.rb_scheme_assign.toggled.connect(self._on_scheme_assign_toggled)
        self.cmb_scheme_crs.currentTextChanged.connect(self._on_scheme_crs_changed)

        # --- Tile Naming ---
        grp_naming = QGroupBox()
        naming_layout = QVBoxLayout(grp_naming)
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Tile Naming"))
        _grp_title.addWidget(_make_info_label("naming"))
        _grp_title.addStretch()
        naming_layout.addLayout(_grp_title)

        self.rb_name_auto = QRadioButton("Auto (bottom-left XY, 5 digits each)")
        self.rb_name_field = QRadioButton("From scheme field:")
        self.rb_name_auto.setChecked(True)
        self.bg_naming = QButtonGroup(self)
        self.bg_naming.addButton(self.rb_name_auto, 0)
        self.bg_naming.addButton(self.rb_name_field, 1)

        naming_layout.addWidget(self.rb_name_auto)

        field_row = QHBoxLayout()
        field_row.addWidget(self.rb_name_field)
        self.cmb_name_field = QComboBox()
        self.cmb_name_field.setMinimumWidth(140)
        self.cmb_name_field.setEnabled(False)
        self.cmb_name_field.setPlaceholderText("(load scheme first)")
        field_row.addWidget(self.cmb_name_field)
        field_row.addStretch()
        naming_layout.addLayout(field_row)

        fix_row = QHBoxLayout()
        fix_row.addWidget(QLabel("Leading:"))
        self.edt_name_prefix = QLineEdit()
        self.edt_name_prefix.setPlaceholderText("e.g. KH-9_")
        self.edt_name_prefix.setFixedWidth(120)
        fix_row.addWidget(self.edt_name_prefix)
        fix_row.addSpacing(10)
        fix_row.addWidget(QLabel("Trailing:"))
        self.edt_name_suffix = QLineEdit()
        self.edt_name_suffix.setPlaceholderText("e.g. _ortho")
        self.edt_name_suffix.setFixedWidth(120)
        fix_row.addWidget(self.edt_name_suffix)
        fix_row.addStretch()
        naming_layout.addLayout(fix_row)
        left_col.addWidget(grp_naming)

        self.rb_name_field.toggled.connect(
            lambda checked: self.cmb_name_field.setEnabled(checked))

        left_col.addStretch()

        # ──────────────── RIGHT COLUMN ────────────────
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # --- Area of Interest ---
        grp_aoi = QGroupBox()
        aoi_main_layout = QVBoxLayout(grp_aoi)
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Export Options"))
        _grp_title.addWidget(_make_info_label("export"))
        _grp_title.addStretch()
        aoi_main_layout.addLayout(_grp_title)

        aoi_file_row = QHBoxLayout()
        self.edt_aoi = QLineEdit()
        self.edt_aoi.setPlaceholderText("AOI file … (leave empty = full extent)")
        self.edt_aoi.setReadOnly(True)
        aoi_file_row.addWidget(self.edt_aoi, stretch=1)
        self.btn_aoi = QPushButton("Browse …")
        aoi_file_row.addWidget(self.btn_aoi)
        self.btn_aoi_clear = QPushButton("Clear")
        self.btn_aoi_clear.setFixedWidth(60)
        aoi_file_row.addWidget(self.btn_aoi_clear)
        aoi_main_layout.addLayout(aoi_file_row)

        # CRS row
        self.rb_aoi_no_assign = QRadioButton("Use embedded CRS")
        self.rb_aoi_assign = QRadioButton("Assign CRS:")
        self.rb_aoi_no_assign.setChecked(True)
        self.bg_aoi_assign = QButtonGroup(self)
        self.bg_aoi_assign.addButton(self.rb_aoi_no_assign, 0)
        self.bg_aoi_assign.addButton(self.rb_aoi_assign, 1)

        aoi_crs_row = QHBoxLayout()
        aoi_crs_row.addWidget(self.rb_aoi_no_assign)
        aoi_crs_row.addWidget(self.rb_aoi_assign)
        self.cmb_aoi_crs = QComboBox()
        self.cmb_aoi_crs.addItems(list(ASSIGN_CRS_OPTIONS.keys()))
        self.cmb_aoi_crs.setEnabled(False)
        aoi_crs_row.addWidget(self.cmb_aoi_crs)
        self.edt_aoi_custom_epsg = QLineEdit()
        self.edt_aoi_custom_epsg.setPlaceholderText("EPSG")
        self.edt_aoi_custom_epsg.setFixedWidth(80)
        self.edt_aoi_custom_epsg.setVisible(False)
        aoi_crs_row.addWidget(self.edt_aoi_custom_epsg)
        aoi_main_layout.addLayout(aoi_crs_row)

        self.lbl_aoi_crs = QLabel("  CRS: (no file loaded)")
        self.lbl_aoi_crs.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        aoi_main_layout.addWidget(self.lbl_aoi_crs)

        # Export mode combo
        export_mode_row = QHBoxLayout()
        export_mode_row.addWidget(QLabel("Export mode:"))
        self.cmb_aoi_export_mode = QComboBox()
        self.cmb_aoi_export_mode.addItems([
            "Tiles for whole AOI",
            "Mosaiced tiles for whole AOI",
            "Tiles per AOI feature (subregion)",
            "Mosaiced tiles per AOI feature (subregion)",
        ])
        self.cmb_aoi_export_mode.setCurrentIndex(0)
        export_mode_row.addWidget(self.cmb_aoi_export_mode, stretch=1)
        aoi_main_layout.addLayout(export_mode_row)

        # Feature name field (enabled only for per-feature modes)
        feat_field_row = QHBoxLayout()
        feat_field_row.addWidget(QLabel("Feature name field:"))
        self.cmb_aoi_feature_field = QComboBox()
        self.cmb_aoi_feature_field.setMinimumWidth(120)
        self.cmb_aoi_feature_field.setPlaceholderText("(load AOI first)")
        self.cmb_aoi_feature_field.setEnabled(False)
        feat_field_row.addWidget(self.cmb_aoi_feature_field, stretch=1)
        aoi_main_layout.addLayout(feat_field_row)

        right_col.addWidget(grp_aoi)

        self.btn_aoi.clicked.connect(self._browse_aoi)
        self.btn_aoi_clear.clicked.connect(self._clear_aoi)
        self.rb_aoi_assign.toggled.connect(self._on_aoi_assign_toggled)
        self.cmb_aoi_crs.currentTextChanged.connect(self._on_aoi_crs_changed)
        self.cmb_aoi_export_mode.currentIndexChanged.connect(self._on_aoi_export_mode_changed)

        # --- Output & Options ---
        grp_out_opts = QGroupBox()
        oo_layout = QVBoxLayout(grp_out_opts)
        _grp_title = QHBoxLayout()
        _grp_title.addWidget(_make_section_title("Output"))
        _grp_title.addWidget(_make_info_label("output"))
        _grp_title.addStretch()
        oo_layout.addLayout(_grp_title)

        out_loc_row = QHBoxLayout()
        out_loc_row.addWidget(QLabel("Output Location:"))
        self.edt_output = QLineEdit()
        self.edt_output.setPlaceholderText("(defaults to images directory)")
        self.edt_output.setReadOnly(True)
        out_loc_row.addWidget(self.edt_output, stretch=1)
        self.btn_output = QPushButton("Browse …")
        out_loc_row.addWidget(self.btn_output)
        oo_layout.addLayout(out_loc_row)

        out_name_row = QHBoxLayout()
        out_name_row.addWidget(QLabel("Output Folder Name:"))
        self.edt_output_folder_name = QLineEdit()
        self.edt_output_folder_name.setPlaceholderText("(required)")
        out_name_row.addWidget(self.edt_output_folder_name, stretch=1)
        oo_layout.addLayout(out_name_row)

        # Whole AOI mosaic name (enabled only for whole_mosaic mode)
        mosaic_name_row = QHBoxLayout()
        self.lbl_mosaic_name = QLabel("Mosaic name:")
        mosaic_name_row.addWidget(self.lbl_mosaic_name)
        self.edt_whole_mosaic_name = QLineEdit()
        self.edt_whole_mosaic_name.setPlaceholderText("e.g. AOI_mosaic")
        mosaic_name_row.addWidget(self.edt_whole_mosaic_name, stretch=1)
        oo_layout.addLayout(mosaic_name_row)
        self.lbl_mosaic_name.setEnabled(False)
        self.edt_whole_mosaic_name.setEnabled(False)

        crs_row = QHBoxLayout()
        lbl_crs = QLabel("Target CRS:")
        lbl_crs.setFont(QFont("Segoe UI", 10, QFont.Bold))
        crs_row.addWidget(lbl_crs)
        self.cmb_crs = QComboBox()
        self.cmb_crs.addItems(list(CRS_OPTIONS.keys()))
        crs_row.addWidget(self.cmb_crs)
        oo_layout.addLayout(crs_row)

        # Export format rows
        tile_fmt_row = QHBoxLayout()
        self.lbl_tile_fmt = QLabel("Tile format:")
        tile_fmt_row.addWidget(self.lbl_tile_fmt)
        self.cmb_tile_format = QComboBox()
        self.cmb_tile_format.addItems(["GeoTIFF (.tif)", "JPEG2000 (.jp2)"])
        tile_fmt_row.addWidget(self.cmb_tile_format)
        tile_fmt_row.addStretch()
        oo_layout.addLayout(tile_fmt_row)

        mosaic_fmt_row = QHBoxLayout()
        self.lbl_mosaic_fmt = QLabel("Mosaic format:")
        mosaic_fmt_row.addWidget(self.lbl_mosaic_fmt)
        self.cmb_mosaic_format = QComboBox()
        self.cmb_mosaic_format.addItems([
            "GeoTIFF (.tif)", "ERDAS Imagine (.img)",
            "JPEG2000 (.jp2)",
        ])
        mosaic_fmt_row.addWidget(self.cmb_mosaic_format)
        mosaic_fmt_row.addStretch()
        oo_layout.addLayout(mosaic_fmt_row)
        # Initially disable mosaic format (enabled when mosaic export mode selected)
        self.lbl_mosaic_fmt.setEnabled(False)
        self.cmb_mosaic_format.setEnabled(False)

        self.chk_histogram = QCheckBox("Histogram Matching (Optional)")
        self.chk_histogram.setFont(QFont("Segoe UI", 10))
        oo_layout.addWidget(self.chk_histogram)

        right_col.addWidget(grp_out_opts)

        right_col.addStretch()

        # ---- Assemble columns ----
        cols.addLayout(left_col, stretch=1)
        cols.addLayout(right_col, stretch=1)
        scroll_layout.addLayout(cols)

        # --- Run button (outside scroll, centered under right column) ---
        self.btn_run = QPushButton("▶  RUN TILING")
        self.btn_run.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.btn_run.setFixedWidth(220)
        self.btn_run.setMinimumHeight(38)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch()
        root.addLayout(btn_row)

        # --- Signature ---
        sig = QLabel(SIGNATURE)
        sig.setFont(QFont("Segoe UI", 8))
        sig.setStyleSheet(f"color: {TEXT_MUTED};")
        sig.setAlignment(Qt.AlignRight | Qt.AlignBottom)
        root.addWidget(sig)

        # --- Signals ---
        self.btn_add_orthos.clicked.connect(self._browse_orthos)
        self.btn_remove_orthos.clicked.connect(self._remove_orthos)
        self.btn_scheme.clicked.connect(self._browse_scheme)
        self.btn_output.clicked.connect(self._browse_output)
        self.btn_run.clicked.connect(self._on_run)

    # ------------------------------------------------------------------
    def _on_assign_toggled(self, checked):
        self.cmb_assign_crs.setEnabled(checked)
        if checked:
            self._on_assign_crs_changed(self.cmb_assign_crs.currentText())
        else:
            self.edt_custom_epsg.setVisible(False)

    def _on_assign_crs_changed(self, text):
        self.edt_custom_epsg.setVisible(text == "Custom EPSG …")

    def _on_scheme_assign_toggled(self, checked):
        self.cmb_scheme_crs.setEnabled(checked)
        if checked:
            self._on_scheme_crs_changed(self.cmb_scheme_crs.currentText())
        else:
            self.edt_scheme_custom_epsg.setVisible(False)

    def _on_scheme_crs_changed(self, text):
        self.edt_scheme_custom_epsg.setVisible(text == "Custom EPSG …")

    def _on_aoi_export_mode_changed(self, index):
        """Enable feature name field only for per-feature modes (indices 2, 3).
        Enable whole mosaic name field only for whole_mosaic mode (index 1).
        Disable 'From scheme field' naming when mosaic mode is selected (indices 1, 3)."""
        self.cmb_aoi_feature_field.setEnabled(index >= 2)
        self.edt_whole_mosaic_name.setEnabled(index == 1)
        self.lbl_mosaic_name.setEnabled(index == 1)
        # Scheme-field naming only applies to tile modes (0, 2), not mosaic (1, 3)
        is_tile_mode = index in (0, 2)
        is_mosaic_mode = index in (1, 3)
        self.rb_name_field.setEnabled(is_tile_mode)
        self.cmb_name_field.setEnabled(is_tile_mode and self.rb_name_field.isChecked())
        if not is_tile_mode:
            self.rb_name_auto.setChecked(True)
        # Format combos
        self.lbl_tile_fmt.setEnabled(is_tile_mode)
        self.cmb_tile_format.setEnabled(is_tile_mode)
        self.lbl_mosaic_fmt.setEnabled(is_mosaic_mode)
        self.cmb_mosaic_format.setEnabled(is_mosaic_mode)

    def _on_aoi_assign_toggled(self, checked):
        self.cmb_aoi_crs.setEnabled(checked)
        if checked:
            self._on_aoi_crs_changed(self.cmb_aoi_crs.currentText())
        else:
            self.edt_aoi_custom_epsg.setVisible(False)

    def _on_aoi_crs_changed(self, text):
        self.edt_aoi_custom_epsg.setVisible(text == "Custom EPSG …")

    # ------------------------------------------------------------------
    def _browse_orthos(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Ortho Images", "",
            "GeoTIFF files (*.tif *.tiff);;All files (*)",
        )
        if files:
            for f in files:
                if not self._list_contains(f):
                    self.lst_orthos.addItem(f)
            self._update_ortho_crs_label()

    def _list_contains(self, path):
        for i in range(self.lst_orthos.count()):
            if self.lst_orthos.item(i).text() == path:
                return True
        return False

    def _remove_orthos(self):
        for item in self.lst_orthos.selectedItems():
            self.lst_orthos.takeItem(self.lst_orthos.row(item))
        self._update_ortho_crs_label()

    def _browse_scheme(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Tiling Scheme", "",
            "Vector files (*.shp *.json *.geojson);;All files (*)",
        )
        if path:
            self.edt_scheme.setText(path)
            self._populate_scheme_fields(path)
            self._update_vector_crs_label(path, self.lbl_scheme_crs)

    def _populate_scheme_fields(self, path):
        """Read attribute fields from the tiling scheme and populate the naming combo."""
        self.cmb_name_field.clear()
        try:
            gdf = gpd.read_file(path, rows=0)  # read schema only
            cols = [c for c in gdf.columns if c != "geometry"]
            if cols:
                self.cmb_name_field.addItems(cols)
            else:
                self.cmb_name_field.setPlaceholderText("(no attribute fields)")
        except Exception:
            self.cmb_name_field.setPlaceholderText("(could not read fields)")

    def _browse_aoi(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Area of Interest", "",
            "Vector files (*.shp *.json *.geojson);;All files (*)",
        )
        if path:
            self.edt_aoi.setText(path)
            self._update_vector_crs_label(path, self.lbl_aoi_crs)
            self._populate_aoi_fields(path)

    def _populate_aoi_fields(self, path):
        """Read fields from AOI and populate the feature name combo."""
        self.cmb_aoi_feature_field.clear()
        try:
            gdf = gpd.read_file(path, rows=0)
            cols = [c for c in gdf.columns if c != "geometry"]
            if cols:
                self.cmb_aoi_feature_field.addItems(cols)
            else:
                self.cmb_aoi_feature_field.setPlaceholderText("(no fields)")
        except Exception:
            self.cmb_aoi_feature_field.setPlaceholderText("(could not read)")

    def _clear_aoi(self):
        self.edt_aoi.clear()
        self.lbl_aoi_crs.setText("  CRS: (no file loaded)")
        self.cmb_aoi_feature_field.clear()

    # --- CRS detection helpers ---
    def _update_ortho_crs_label(self):
        """Read CRS from loaded ortho images and display it."""
        if self.lst_orthos.count() == 0:
            self.lbl_ortho_crs.setText("  CRS: (no images loaded)")
            return
        crs_set = set()
        for i in range(self.lst_orthos.count()):
            path = self.lst_orthos.item(i).text()
            try:
                with rasterio.open(path) as ds:
                    if ds.crs:
                        epsg = ds.crs.to_epsg()
                        crs_set.add(f"EPSG:{epsg}" if epsg else str(ds.crs))
                    else:
                        crs_set.add("None")
            except Exception:
                crs_set.add("unreadable")
        self.lbl_ortho_crs.setText(f"  CRS: {', '.join(sorted(crs_set))}")

    @staticmethod
    def _update_vector_crs_label(path, label):
        """Read CRS from a vector file and display it on the given label."""
        try:
            gdf = gpd.read_file(path, rows=0)
            if gdf.crs:
                epsg = gdf.crs.to_epsg()
                crs_text = f"EPSG:{epsg}" if epsg else str(gdf.crs)
            else:
                crs_text = "None (no embedded CRS)"
            label.setText(f"  CRS: {crs_text}")
        except Exception:
            label.setText("  CRS: (could not read file)")

    def _browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self.edt_output.setText(d)

    # ------------------------------------------------------------------
    def _get_assign_crs_epsg(self):
        """Return the EPSG code to assign to orthos, or None."""
        if self.rb_no_assign.isChecked():
            return None
        key = self.cmb_assign_crs.currentText()
        val = ASSIGN_CRS_OPTIONS[key]
        if val == "custom":
            txt = self.edt_custom_epsg.text().strip()
            if not txt:
                return None
            try:
                return int(txt)
            except ValueError:
                return None
        return val

    def _get_assign_scheme_crs_epsg(self):
        """Return the EPSG code to assign to tiling scheme, or None."""
        if self.rb_scheme_no_assign.isChecked():
            return None
        key = self.cmb_scheme_crs.currentText()
        val = ASSIGN_CRS_OPTIONS[key]
        if val == "custom":
            txt = self.edt_scheme_custom_epsg.text().strip()
            if not txt:
                return None
            try:
                return int(txt)
            except ValueError:
                return None
        return val

    def _get_assign_aoi_crs_epsg(self):
        """Return the EPSG code to assign to AOI, or None."""
        if self.rb_aoi_no_assign.isChecked():
            return None
        key = self.cmb_aoi_crs.currentText()
        val = ASSIGN_CRS_OPTIONS[key]
        if val == "custom":
            txt = self.edt_aoi_custom_epsg.text().strip()
            if not txt:
                return None
            try:
                return int(txt)
            except ValueError:
                return None
        return val

    # ------------------------------------------------------------------
    def _on_run(self):
        ortho_paths = [
            self.lst_orthos.item(i).text()
            for i in range(self.lst_orthos.count())
        ]
        if not ortho_paths:
            QMessageBox.warning(self, "Input Missing", "Please add ortho images.")
            return
        scheme = self.edt_scheme.text().strip()
        if not scheme:
            QMessageBox.warning(self, "Input Missing", "Please select a tiling scheme.")
            return

        # Output folder name is mandatory
        output_folder_name = self.edt_output_folder_name.text().strip()
        if not output_folder_name:
            QMessageBox.warning(self, "Input Missing", "Please enter an Output Folder Name.")
            return

        # Output location: user-selected or default to images directory
        out_dir = self.edt_output.text().strip()
        if not out_dir:
            out_dir = str(Path(ortho_paths[0]).parent)

        # Validate whole mosaic name if needed
        aoi_mode_idx = self.cmb_aoi_export_mode.currentIndex()
        if aoi_mode_idx == 1 and not self.edt_whole_mosaic_name.text().strip():
            QMessageBox.warning(self, "Input Missing", "Please enter a Mosaic name for whole AOI mosaic output.")
            return

        # Validate custom EPSG for orthos
        assign_epsg = self._get_assign_crs_epsg()
        if self.rb_assign_all.isChecked() and assign_epsg is None:
            key = self.cmb_assign_crs.currentText()
            if ASSIGN_CRS_OPTIONS[key] == "custom":
                QMessageBox.warning(self, "Input Missing", "Please enter a valid EPSG code for ortho images.")
                return

        # Validate custom EPSG for tiling scheme
        assign_scheme_epsg = self._get_assign_scheme_crs_epsg()
        if self.rb_scheme_assign.isChecked() and assign_scheme_epsg is None:
            key = self.cmb_scheme_crs.currentText()
            if ASSIGN_CRS_OPTIONS[key] == "custom":
                QMessageBox.warning(self, "Input Missing", "Please enter a valid EPSG code for tiling scheme.")
                return

        # Validate custom EPSG for AOI
        assign_aoi_epsg = self._get_assign_aoi_crs_epsg()
        if self.rb_aoi_assign.isChecked() and assign_aoi_epsg is None:
            key = self.cmb_aoi_crs.currentText()
            if ASSIGN_CRS_OPTIONS[key] == "custom":
                QMessageBox.warning(self, "Input Missing", "Please enter a valid EPSG code for AOI.")
                return

        Path(out_dir).mkdir(parents=True, exist_ok=True)

        self._progress_dlg = ProgressDialog(self)

        # Naming options
        if self.rb_name_field.isChecked() and self.cmb_name_field.currentText():
            naming_mode = "field"
            naming_field = self.cmb_name_field.currentText()
        else:
            naming_mode = "auto"
            naming_field = None

        self._worker = TilingWorker(
            ortho_paths=ortho_paths,
            tiling_scheme_path=scheme,
            output_dir=out_dir,
            target_crs_key=self.cmb_crs.currentText(),
            histogram_match=self.chk_histogram.isChecked(),
            assign_crs_epsg=assign_epsg,
            assign_scheme_crs_epsg=assign_scheme_epsg,
            naming_mode=naming_mode,
            naming_field=naming_field,
            naming_prefix=self.edt_name_prefix.text(),
            naming_suffix=self.edt_name_suffix.text(),
            aoi_path=self.edt_aoi.text().strip() or None,
            assign_aoi_crs_epsg=assign_aoi_epsg,
            aoi_mode=["whole", "whole_mosaic", "per_feature", "per_feature_mosaic"][aoi_mode_idx],
            aoi_feature_field=self.cmb_aoi_feature_field.currentText() or None,
            output_folder_name=output_folder_name,
            whole_mosaic_name=self.edt_whole_mosaic_name.text().strip() or None,
            tile_format=self.cmb_tile_format.currentText(),
            mosaic_format=self.cmb_mosaic_format.currentText(),
        )
        self._worker.progress.connect(self._progress_dlg.update_progress)
        self._worker.eta_update.connect(self._progress_dlg.update_eta)
        self._worker.log.connect(self._progress_dlg.append_log)
        self._worker.finished.connect(self._on_finished)
        self._progress_dlg.btn_cancel.clicked.connect(self._on_cancel)

        self.btn_run.setEnabled(False)
        self._worker.start()
        self._progress_dlg.show()

    def _on_cancel(self):
        if self._worker:
            self._worker.cancel()
            self._progress_dlg.append_log("Cancelling …")

    def _on_finished(self, success, message):
        self.btn_run.setEnabled(True)
        self._progress_dlg.update_progress(100 if success else 0, message)
        self._progress_dlg.btn_cancel.setEnabled(False)
        if success:
            self._progress_dlg.append_log(f"\n{message}")
        else:
            self._progress_dlg.append_log(f"\n❌ {message}")


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)

    available = QStyleFactory.keys()
    if "Plastique" in available:
        app.setStyle("Plastique")
    else:
        app.setStyle("Fusion")

    app.setStyleSheet(APP_STYLESHEET)

    icon_path = _find_app_icon()
    if icon_path:
        app.setWindowIcon(QIcon(icon_path))

    window = OrthoTilerApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
