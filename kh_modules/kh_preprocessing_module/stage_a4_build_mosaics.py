#!/usr/bin/env python3
"""
Build KH per-strip mosaics from cropped subsets, plus sub16 product and footprint artifacts.

Outputs (per image ID) under:
  data/images/mosaics/<IMG_NAME>/

- <IMG_NAME>_mosaic.tif
- <IMG_NAME>_mosaic_sub16.tif
- <IMG_NAME>_corner_coords_wgs84.txt
- footprint/<IMG_NAME>_footprint.shp (+ sidecars)
- <IMG_NAME>_mosaic_quicklook.png
- <IMG_NAME>_mosaic_log.txt

Notes:
- Uses ASP `image_mosaic` directly (does not call declass_preproc.sh).
- Corner lon/lat are derived from metadata TXT (same key logic as metadata-footprint script).

Example usage:
      python3 /home/developer/KH_Sat_Imgery_Processing/kh_modules/kh_preprocessing_module/stage_a4_build_mosaics.py \
      --one-image D3C1213-200366A049
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from osgeo import gdal, ogr, osr

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

gdal.UseExceptions()
ogr.UseExceptions()

CAM_RE = re.compile(r"([AF])(\d{3})$", re.IGNORECASE)
DEFAULT_MAGICK_TMP = (Path(__file__).resolve().parents[1] / "tmp_magick").resolve()

REQUIRED_KEYS = {
    "entity id": "entity_id",
    "nw corner lat dec": "nw_lat",
    "nw corner long dec": "nw_lon",
    "ne corner lat dec": "ne_lat",
    "ne corner long dec": "ne_lon",
    "se corner lat dec": "se_lat",
    "se corner long dec": "se_lon",
    "sw corner lat dec": "sw_lat",
    "sw corner long dec": "sw_lon",
}

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def visible_len(s: str) -> int:
    ansi = re.compile(r"\[[0-9;]*m")
    return len(ansi.sub("", s))

def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build KH mosaics from cropped subsets, plus sub16, corners, footprint, quicklook."
    )
    p.add_argument("--python-bin", default=sys.executable, help=argparse.SUPPRESS)
    p.add_argument(
        "--input-root",
        default="/home/developer/KH_Sat_Imgery_Processing/data/images/cropped_rotated",
        help="Root directory containing per-image cropped subset folders",
    )
    p.add_argument(
        "--metadata-dir",
        default="/home/developer/KH_Sat_Imgery_Processing/data/metadata",
        help="Directory containing metadata TXT files",
    )
    p.add_argument(
        "--output-root",
        default="/home/developer/KH_Sat_Imgery_Processing/data/images/mosaics",
        help="Output root for per-image mosaic products",
    )
    p.add_argument(
        "--one-image",
        default=None,
        help="Process one image only (image ID or directory path)",
    )
    p.add_argument(
        "--only-images",
        nargs="+",
        default=None,
        help="Process only these image IDs (e.g. D3C...F048 D3C...A049)",
    )
    p.add_argument(
        "--overlap-width",
        type=int,
        default=3000,
        help="image_mosaic --overlap-width (default: 3000)",
    )
    p.add_argument(
        "--sub-factor",
        type=int,
        default=16,
        help="Downsample factor for sub product (default: 16)",
    )
    p.add_argument(
        "--quicklook-width",
        type=int,
        default=2000,
        help="Quicklook PNG width in pixels (default: 2000)",
    )
    p.add_argument(
        "--no-reverse-a-order",
        action="store_true",
        help="Do not reverse subset order for A-camera mosaics (default is reversed order for A)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without writing outputs",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip image folders that already have complete outputs (default: on)",
    )
    p.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Force rebuild for all images",
    )
    p.add_argument("--magick-bin", default="magick", help="ImageMagick binary (magick or convert)")
    p.add_argument(
        "--magick-tmp-dir",
        default=str(DEFAULT_MAGICK_TMP),
        help="ImageMagick temporary spill directory",
    )
    p.add_argument("--magick-memory-limit", default="8GiB", help="MAGICK_MEMORY_LIMIT")
    p.add_argument("--magick-map-limit", default="16GiB", help="MAGICK_MAP_LIMIT")
    p.add_argument("--magick-area-limit", default="48GiB", help="MAGICK_AREA_LIMIT")
    p.add_argument("--magick-disk-limit", default="120GiB", help="MAGICK_DISK_LIMIT")
    p.add_argument("--magick-thread-limit", type=int, default=1, help="MAGICK_THREAD_LIMIT")
    p.add_argument(
        "--cleanup-magick-tmp",
        action="store_true",
        default=True,
        help="Clear magick temp files when each image completes (default: on)",
    )
    p.add_argument(
        "--no-cleanup-magick-tmp",
        action="store_false",
        dest="cleanup_magick_tmp",
        help="Do not clear magick temp files between images",
    )
    p.add_argument(
        "--export-footprint-refinement-only",
        action="store_true",
        help="Only export georeferenced sub16 copies + .tfw in for_footprint_refinement folders, without re-running mosaicking",
    )
    args = p.parse_args(argv)
    if args.one_image and args.only_images:
        p.error("Use only one of --one-image or --only-images.")
    return args

def run_cmd(cmd: Sequence[str], dry_run: bool) -> None:
    if dry_run:
        return
    subprocess.run(list(cmd), check=True)


def resolve_magick(bin_hint: str, *, allow_missing: bool = False) -> str:
    path = shutil.which(bin_hint)
    if path:
        return path
    if bin_hint == "magick":
        convert_path = shutil.which("convert")
        if convert_path:
            return convert_path
    if allow_missing:
        return bin_hint
    raise RuntimeError(f"ImageMagick executable not found in PATH: {bin_hint}")


def configure_magick_env(
    *,
    tmp_dir: Path,
    memory_limit: str,
    map_limit: str,
    area_limit: str,
    disk_limit: str,
    thread_limit: int,
    dry_run: bool,
) -> None:
    if not dry_run:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MAGICK_TEMPORARY_PATH"] = str(tmp_dir)
    os.environ["MAGICK_MEMORY_LIMIT"] = memory_limit
    os.environ["MAGICK_MAP_LIMIT"] = map_limit
    os.environ["MAGICK_AREA_LIMIT"] = area_limit
    os.environ["MAGICK_DISK_LIMIT"] = disk_limit
    os.environ["MAGICK_THREAD_LIMIT"] = str(max(1, int(thread_limit)))

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")


def clear_magick_tmp(tmp_dir: Path, dry_run: bool) -> None:
    if dry_run or (not tmp_dir.exists()):
        return
    for p in tmp_dir.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except FileNotFoundError:
                pass

def get_camera_from_image_id(image_id: str) -> str:
    m = CAM_RE.search(image_id)
    if not m:
        raise RuntimeError(f"Cannot infer camera type from image ID: {image_id}")
    return m.group(1).upper()

def rotate_180_in_place(path: Path, magick_bin: str, dry_run: bool) -> None:
    tmp = path.with_suffix(path.suffix + ".rot_tmp")
    cmd = [magick_bin, str(path), "-rotate", "180", "+repage", str(tmp)]
    run_cmd(cmd, dry_run=dry_run)
    if not dry_run:
        tmp.replace(path)

def parse_metadata_txt(path: Path) -> Dict[str, str]:
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    kv: Dict[str, str] = {}
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            continue
        if "\t" in line:
            key, val = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            key, val = parts
        kv[key.strip().lower()] = val.strip()
    return kv

def extract_required(parsed: Dict[str, str], src: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    missing: List[str] = []
    for in_key, out_key in REQUIRED_KEYS.items():
        if in_key not in parsed:
            missing.append(in_key)
        else:
            out[out_key] = parsed[in_key]
    if missing:
        raise ValueError(f"{src.name}: missing keys: {', '.join(missing)}")
    return out

def to_float(value: str, key: str, src: Path) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{src.name}: invalid float for {key}: {value!r}") from exc

def metadata_corners_lonlat(metadata_txt: Path) -> Tuple[str, List[Tuple[float, float]]]:
    parsed = parse_metadata_txt(metadata_txt)
    req = extract_required(parsed, metadata_txt)
    image_id = req["entity_id"].strip()
    corners = [
        (to_float(req["nw_lon"], "nw_lon", metadata_txt), to_float(req["nw_lat"], "nw_lat", metadata_txt)),
        (to_float(req["ne_lon"], "ne_lon", metadata_txt), to_float(req["ne_lat"], "ne_lat", metadata_txt)),
        (to_float(req["se_lon"], "se_lon", metadata_txt), to_float(req["se_lat"], "se_lat", metadata_txt)),
        (to_float(req["sw_lon"], "sw_lon", metadata_txt), to_float(req["sw_lat"], "sw_lat", metadata_txt)),
    ]
    return image_id, corners

def subset_letter(path: Path) -> str:
    name = path.stem.lower()
    parts = name.split("_")
    return parts[-1] if parts else ""

def collect_subset_tifs(image_dir: Path, image_id: str, reverse_a_order: bool) -> List[Path]:
    candidates = [p for p in image_dir.glob("*_cr_*.tif") if p.is_file()]
    ordered = sorted(candidates, key=lambda p: subset_letter(p))
    camera = get_camera_from_image_id(image_id)
    if reverse_a_order and camera == "A":
        ordered = list(reversed(ordered))
    return ordered

def write_corner_txt(path: Path, image_id: str, corners: List[Tuple[float, float]], dry_run: bool) -> None:
    if dry_run:
        return
    labels = ["UL", "UR", "LR", "LL"]
    with path.open("w", encoding="utf-8") as f:
        f.write(f"image_id: {image_id}\n")
        f.write("crs: EPSG:4326\n")
        f.write("order: UL UR LR LL\n")
        f.write("label\tlon\tlat\n")
        for lbl, (lon, lat) in zip(labels, corners):
            f.write(f"{lbl}\t{lon:.10f}\t{lat:.10f}\n")

def write_footprint_shp(shp_path: Path, image_id: str, corners: List[Tuple[float, float]], dry_run: bool) -> None:
    if dry_run:
        return
    shp_path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if shp_path.exists():
        drv.DeleteDataSource(str(shp_path))
    ds = drv.CreateDataSource(str(shp_path))
    if ds is None:
        raise RuntimeError(f"Failed creating shapefile datasource: {shp_path}")

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)

    layer = ds.CreateLayer("footprint", srs, ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("image_id", ogr.OFTString))

    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in corners:
        ring.AddPoint(lon, lat)
    ring.AddPoint(corners[0][0], corners[0][1])

    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)

    feat = ogr.Feature(layer.GetLayerDefn())
    feat.SetField("image_id", image_id)
    feat.SetGeometry(poly)
    layer.CreateFeature(feat)
    feat = None
    ds = None

def build_subsampled(input_tif: Path, output_tif: Path, sub_factor: int, dry_run: bool) -> None:
    if dry_run:
        return
    out_pct = 100.0 / float(sub_factor)
    out_pct_str = f"{out_pct:.10g}%"

    # Match CLI behavior:
    # gdal_translate -outsize 6.25% 6.25% -r average
    # while preserving project GeoTIFF creation options.
    opts = gdal.TranslateOptions(
        options=[
            "-of", "GTiff",
            "-outsize", out_pct_str, out_pct_str,
            "-r", "average",
            "-co", "TILED=YES",
            "-co", "COMPRESS=LZW",
            "-co", "BIGTIFF=YES",
        ]
    )
    out_ds = gdal.Translate(str(output_tif), str(input_tif), options=opts)
    if out_ds is None:
        raise RuntimeError(f"gdal.Translate failed for sub mosaic: {output_tif}")
    out_ds = None

def build_quicklook_png(input_tif: Path, output_png: Path, quicklook_width: int, dry_run: bool) -> None:
    if dry_run:
        return
    ds = gdal.Open(str(input_tif), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Failed to open mosaic for quicklook: {input_tif}")
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None

    out_w = max(1, min(quicklook_width, w))
    out_h = max(1, round(h * (out_w / w)))
    opts = gdal.TranslateOptions(format="PNG", width=out_w, height=out_h)
    out_ds = gdal.Translate(str(output_png), str(input_tif), options=opts)
    if out_ds is None:
        raise RuntimeError(f"gdal.Translate failed for quicklook: {output_png}")
    out_ds = None

def rotate_corners_180(corners: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    # Input/Output order: UL, UR, LR, LL
    # 180° image rotation remaps corners as:
    # new UL=old LR, new UR=old LL, new LR=old UL, new LL=old UR
    return [corners[2], corners[3], corners[0], corners[1]]

def write_world_file_from_corners(
    tfw_path: Path,
    corners: List[Tuple[float, float]],
    width: int,
    height: int,
    dry_run: bool,
) -> None:
    """
    Build a world file from four corner coordinates in UL, UR, LR, LL order.
    Supports skew terms (B, D).
    """
    if dry_run:
        return
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid raster dimensions for world file: {width}x{height}")

    ulx, uly = corners[0]
    urx, ury = corners[1]
    llx, lly = corners[3]

    # Affine terms from edge vectors
    a = (urx - ulx) / width
    d = (ury - uly) / width
    b = (llx - ulx) / height
    e = (lly - uly) / height

    # World file uses center of upper-left pixel
    c = ulx + 0.5 * a + 0.5 * b
    f = uly + 0.5 * d + 0.5 * e

    with tfw_path.open("w", encoding="utf-8") as fp:
        fp.write(f"{a:.15f}\n")
        fp.write(f"{d:.15f}\n")
        fp.write(f"{b:.15f}\n")
        fp.write(f"{e:.15f}\n")
        fp.write(f"{c:.15f}\n")
        fp.write(f"{f:.15f}\n")

def export_for_footprint_refinement(
    image_id: str,
    metadata_dir: Path,
    output_root: Path,
    dry_run: bool,
) -> Tuple[bool, str]:
    """
    Export a georeferenced copy of the sub16 mosaic with a .tfw sidecar under:
      data/images/mosaics/<IMG>/for_footprint_refinement/
    """
    out_dir = output_root / image_id
    src_sub16 = out_dir / f"{image_id}_mosaic_sub16.tif"
    if not src_sub16.is_file():
        return False, f"missing sub16 mosaic: {src_sub16}"

    metadata_txt = metadata_dir / f"{image_id}.txt"
    if not metadata_txt.is_file():
        return False, f"missing metadata file: {metadata_txt}"

    metadata_image_id, corners = metadata_corners_lonlat(metadata_txt)
    if metadata_image_id != image_id:
        # non-fatal mismatch; continue with folder image_id
        pass

    ds = gdal.Open(str(src_sub16), gdal.GA_ReadOnly)
    if ds is None:
        return False, f"cannot open sub16 mosaic: {src_sub16}"
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None

    ref_dir = out_dir / "for_footprint_refinement"
    dst_tif = ref_dir / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif"
    dst_tfw = dst_tif.with_suffix(".tfw")

    if not dry_run:
        ref_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_sub16, dst_tif)
    write_world_file_from_corners(dst_tfw, corners=corners, width=w, height=h, dry_run=dry_run)

    return True, f"exported: {dst_tif} + {dst_tfw}"

def verify_raster(path: Path) -> Tuple[bool, str, int, int]:
    if not path.is_file():
        return False, f"missing file: {path}", 0, 0
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return False, f"cannot open raster: {path}", 0, 0
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None
    if w <= 0 or h <= 0:
        return False, f"invalid raster size: {w}x{h}", w, h
    return True, "ok", w, h

def verify_corner_txt(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "missing file"
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    labels = {"UL", "UR", "LR", "LL"}
    found = 0
    for ln in lines:
        if "\t" in ln:
            label = ln.split("\t", 1)[0].strip()
            if label in labels:
                found += 1
    if found != 4:
        return False, f"expected 4 corner rows, found {found}"
    return True, "ok"

def verify_shp(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "missing .shp"
    ds = ogr.Open(str(path))
    if ds is None:
        return False, "cannot open shapefile"
    lyr = ds.GetLayer(0)
    if lyr is None:
        return False, "missing layer"
    feat = lyr.GetNextFeature()
    if feat is None:
        return False, "missing feature"
    geom = feat.GetGeometryRef()
    if geom is None:
        return False, "missing geometry"
    if not geom.IsValid():
        return False, "invalid geometry"
    return True, "ok"

def write_log(log_path: Path, lines: Sequence[str], dry_run: bool) -> None:
    if dry_run:
        return
    with log_path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line.rstrip("\n") + "\n")


def expected_outputs(out_dir: Path, image_id: str) -> Dict[str, Path]:
    footprint_dir = out_dir / "footprint"
    return {
        "mosaic_tif": out_dir / f"{image_id}_mosaic.tif",
        "mosaic_sub16_tif": out_dir / f"{image_id}_mosaic_sub16.tif",
        "corner_txt": out_dir / f"{image_id}_corner_coords_wgs84.txt",
        "quicklook_png": out_dir / f"{image_id}_mosaic_quicklook.png",
        "footprint_shp": footprint_dir / f"{image_id}_footprint.shp",
        "mosaic_tfw": out_dir / f"{image_id}_mosaic.tfw",
        "mosaic_sub16_tfw": out_dir / f"{image_id}_mosaic_sub16.tfw",
        "mosaic_log": out_dir / f"{image_id}_mosaic_log.txt",
        "refine_tif": out_dir
        / "for_footprint_refinement"
        / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif",
        "refine_tfw": out_dir
        / "for_footprint_refinement"
        / f"{image_id}_mosaic_sub16_for_footprint_refinement.tfw",
        "stamp": out_dir / ".mosaic_success.stamp",
    }


def image_outputs_complete(out_dir: Path, image_id: str, dry_run: bool) -> bool:
    p = expected_outputs(out_dir, image_id)
    if not p["mosaic_tif"].is_file() or not p["mosaic_sub16_tif"].is_file():
        return False
    if not p["corner_txt"].is_file() or not p["quicklook_png"].is_file():
        return False
    if not p["footprint_shp"].is_file():
        return False
    if dry_run:
        return True
    ok_mosaic, _, _, _ = verify_raster(p["mosaic_tif"])
    ok_sub, _, _, _ = verify_raster(p["mosaic_sub16_tif"])
    ok_png, _, _, _ = verify_raster(p["quicklook_png"])
    ok_txt, _ = verify_corner_txt(p["corner_txt"])
    ok_shp, _ = verify_shp(p["footprint_shp"])
    return ok_mosaic and ok_sub and ok_png and ok_txt and ok_shp


def cleanup_incomplete_outputs(out_dir: Path, image_id: str, dry_run: bool) -> None:
    if dry_run or (not out_dir.is_dir()):
        return
    p = expected_outputs(out_dir, image_id)
    to_remove_files = [
        p["mosaic_tif"],
        p["mosaic_sub16_tif"],
        p["corner_txt"],
        p["quicklook_png"],
        p["mosaic_tfw"],
        p["mosaic_sub16_tfw"],
        p["mosaic_log"],
        p["refine_tif"],
        p["refine_tfw"],
        p["stamp"],
    ]
    for f in to_remove_files:
        if f.is_file():
            f.unlink()
    fp_base = p["footprint_shp"].with_suffix("")
    for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
        shp_side = fp_base.with_suffix(ext)
        if shp_side.is_file():
            shp_side.unlink()

def process_one(
    image_id: str,
    input_root: Path,
    metadata_dir: Path,
    output_root: Path,
    overlap_width: int,
    sub_factor: int,
    quicklook_width: int,
    reverse_a_order: bool,
    magick_bin: str,
    resume: bool,
    dry_run: bool,
) -> Tuple[bool, str]:
    t0 = time.perf_counter()
    img_input_dir = input_root / image_id
    if not img_input_dir.is_dir():
        return False, f"missing input image dir: {img_input_dir}"

    subsets = collect_subset_tifs(img_input_dir, image_id=image_id, reverse_a_order=reverse_a_order)
    if len(subsets) < 2:
        return False, f"need at least 2 subset files *_cr_*.tif, found {len(subsets)} in {img_input_dir}"

    metadata_txt = metadata_dir / f"{image_id}.txt"
    if not metadata_txt.is_file():
        return False, f"missing metadata file: {metadata_txt}"

    out_dir = output_root / image_id
    stamp = expected_outputs(out_dir, image_id)["stamp"]

    if resume and image_outputs_complete(out_dir, image_id, dry_run=dry_run):
        if (not dry_run) and (not stamp.exists()):
            stamp.write_text(f"success_at={now()}\n", encoding="utf-8")
        return True, "already complete (resume)"

    # In resume mode, incomplete images are rebuilt cleanly to avoid
    # inconsistent partial state (e.g., double-rotation risk on A camera mosaics).
    if resume and out_dir.exists():
        cleanup_incomplete_outputs(out_dir, image_id, dry_run=dry_run)

    footprint_dir = out_dir / "footprint"
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        footprint_dir.mkdir(parents=True, exist_ok=True)

    mosaic_tif = out_dir / f"{image_id}_mosaic.tif"
    mosaic_sub_tif = out_dir / f"{image_id}_mosaic_sub16.tif"
    mosaic_tfw = out_dir / f"{image_id}_mosaic.tfw"
    mosaic_sub_tfw = out_dir / f"{image_id}_mosaic_sub16.tfw"
    corner_txt = out_dir / f"{image_id}_corner_coords_wgs84.txt"
    quicklook_png = out_dir / f"{image_id}_mosaic_quicklook.png"
    shp_path = footprint_dir / f"{image_id}_footprint.shp"
    log_path = out_dir / f"{image_id}_mosaic_log.txt"

    log_lines: List[str] = []
    log_lines.append(f"timestamp: {now()}")
    log_lines.append(f"image_id: {image_id}")
    log_lines.append(f"input_dir: {img_input_dir}")
    log_lines.append(f"metadata_txt: {metadata_txt}")
    log_lines.append(f"output_dir: {out_dir}")
    log_lines.append(f"subset_count: {len(subsets)}")
    log_lines.append(f"reverse_a_order: {reverse_a_order}")
    log_lines.append("subset_files:")
    for s in subsets:
        log_lines.append(f"  - {s}")

    if not dry_run and mosaic_tif.exists():
        mosaic_tif.unlink()
    cmd = ["image_mosaic", *[str(s) for s in subsets], "--ot", "Byte", "--overlap-width", str(overlap_width), "-o", str(mosaic_tif)]
    log_lines.append("command_image_mosaic: " + " ".join(cmd))
    run_cmd(cmd, dry_run=dry_run)

    build_subsampled(mosaic_tif, mosaic_sub_tif, sub_factor=sub_factor, dry_run=dry_run)

    metadata_image_id, corners = metadata_corners_lonlat(metadata_txt)
    if metadata_image_id != image_id:
        log_lines.append(f"warning: metadata entity_id '{metadata_image_id}' differs from folder image_id '{image_id}'")
    write_corner_txt(corner_txt, image_id=image_id, corners=corners, dry_run=dry_run)
    write_footprint_shp(shp_path, image_id=image_id, corners=corners, dry_run=dry_run)

    build_quicklook_png(mosaic_tif, quicklook_png, quicklook_width=quicklook_width, dry_run=dry_run)

    camera = get_camera_from_image_id(image_id)
    # Default workflow: A-subsets are already post-rotated in crop_rotate.py.
    # Keep A mosaics unrotated here and rely on reverse_a_order for stitch order.
    post_rotate_180 = False
    log_lines.append(f"camera: {camera}")
    log_lines.append(f"post_rotate_180: {post_rotate_180}")
    if post_rotate_180:
        rotate_180_in_place(mosaic_tif, magick_bin=magick_bin, dry_run=dry_run)
        rotate_180_in_place(mosaic_sub_tif, magick_bin=magick_bin, dry_run=dry_run)
        rotate_180_in_place(quicklook_png, magick_bin=magick_bin, dry_run=dry_run)

    # Write world files for final mosaic products.
    final_corners = rotate_corners_180(corners) if post_rotate_180 else corners
    if not dry_run:
        ok_full, msg_full, full_w, full_h = verify_raster(mosaic_tif)
        if not ok_full:
            raise RuntimeError(f"Cannot write mosaic .tfw ({mosaic_tif}): {msg_full}")
        ok_subsz, msg_subsz, sub_w, sub_h = verify_raster(mosaic_sub_tif)
        if not ok_subsz:
            raise RuntimeError(f"Cannot write sub16 .tfw ({mosaic_sub_tif}): {msg_subsz}")

        write_world_file_from_corners(
            mosaic_tfw,
            corners=final_corners,
            width=full_w,
            height=full_h,
            dry_run=dry_run,
        )
        write_world_file_from_corners(
            mosaic_sub_tfw,
            corners=final_corners,
            width=sub_w,
            height=sub_h,
            dry_run=dry_run,
        )
    log_lines.append(f"mosaic_tfw: {mosaic_tfw}")
    log_lines.append(f"mosaic_sub16_tfw: {mosaic_sub_tfw}")

    ok_refine, msg_refine = export_for_footprint_refinement(
        image_id=image_id,
        metadata_dir=metadata_dir,
        output_root=output_root,
        dry_run=dry_run,
    )
    log_lines.append(f"export_for_footprint_refinement: {'OK' if ok_refine else 'FAIL'} ({msg_refine})")

    checks_ok = True
    checks_ok = checks_ok and ok_refine

    ok_mosaic, msg_mosaic, mw, mh = verify_raster(mosaic_tif) if not dry_run else (True, "dry-run", 0, 0)
    log_lines.append(f"check_mosaic_exists_openable: {'OK' if ok_mosaic else 'FAIL'} ({msg_mosaic})")
    if ok_mosaic:
        log_lines.append(f"mosaic_size: {mw}x{mh}")
    checks_ok = checks_ok and ok_mosaic

    ok_sub, msg_sub, sw, sh = verify_raster(mosaic_sub_tif) if not dry_run else (True, "dry-run", 0, 0)
    log_lines.append(f"check_sub16_exists_openable: {'OK' if ok_sub else 'FAIL'} ({msg_sub})")
    if ok_sub:
        log_lines.append(f"mosaic_sub16_size: {sw}x{sh}")
    checks_ok = checks_ok and ok_sub

    ok_mosaic_tfw = (mosaic_tfw.is_file() if not dry_run else True)
    log_lines.append(f"check_mosaic_tfw_exists: {'OK' if ok_mosaic_tfw else 'FAIL'}")
    checks_ok = checks_ok and ok_mosaic_tfw

    ok_sub_tfw = (mosaic_sub_tfw.is_file() if not dry_run else True)
    log_lines.append(f"check_sub16_tfw_exists: {'OK' if ok_sub_tfw else 'FAIL'}")
    checks_ok = checks_ok and ok_sub_tfw

    if not dry_run and ok_mosaic and ok_sub:
        dim_ok = sw <= mw and sh <= mh and sw > 0 and sh > 0
        log_lines.append(f"check_sub16_smaller_than_full: {'OK' if dim_ok else 'FAIL'}")
        checks_ok = checks_ok and dim_ok

    ok_txt, msg_txt = verify_corner_txt(corner_txt) if not dry_run else (True, "dry-run")
    log_lines.append(f"check_corner_txt: {'OK' if ok_txt else 'FAIL'} ({msg_txt})")
    checks_ok = checks_ok and ok_txt

    ok_shp, msg_shp = verify_shp(shp_path) if not dry_run else (True, "dry-run")
    log_lines.append(f"check_footprint_shp: {'OK' if ok_shp else 'FAIL'} ({msg_shp})")
    checks_ok = checks_ok and ok_shp

    ok_png, msg_png, qw, qh = verify_raster(quicklook_png) if not dry_run else (True, "dry-run", 0, 0)
    log_lines.append(f"check_quicklook_png: {'OK' if ok_png else 'FAIL'} ({msg_png})")
    if ok_png:
        log_lines.append(f"quicklook_size: {qw}x{qh}")
    checks_ok = checks_ok and ok_png

    elapsed = time.perf_counter() - t0
    log_lines.append(f"elapsed_sec: {elapsed:.3f}")
    log_lines.append(f"status: {'SUCCESS' if checks_ok else 'FAILED_CHECKS'}")
    write_log(log_path, log_lines, dry_run=dry_run)
    if not dry_run:
        if checks_ok:
            stamp.write_text(f"success_at={now()}\n", encoding="utf-8")
        elif stamp.exists():
            stamp.unlink()
    return checks_ok, ("ok" if checks_ok else "verification failed")

def discover_image_ids(input_root: Path) -> List[str]:
    return sorted([p.name for p in input_root.iterdir() if p.is_dir()])

def resolve_one_image_id(one_image: str, input_root: Path) -> str:
    p = Path(one_image)

    if p.is_absolute() and p.is_dir():
        return p.name
    if p.is_dir():
        return p.resolve().name

    candidate = input_root / one_image
    if candidate.is_dir():
        return candidate.name

    matches = [d for d in input_root.iterdir() if d.is_dir() and d.name == one_image]
    if len(matches) == 1:
        return matches[0].name
    if len(matches) == 0:
        raise RuntimeError(f"--one-image not found as image ID or directory path: {one_image}")
    raise RuntimeError(f"--one-image is ambiguous: {one_image}")

def main(argv: list[str]) -> int:
    args = parse_args(argv)

    input_root = Path(args.input_root)
    metadata_dir = Path(args.metadata_dir)
    output_root = Path(args.output_root)
    magick_tmp_dir = Path(args.magick_tmp_dir).resolve()
    magick_bin = args.magick_bin
    if not args.export_footprint_refinement_only:
        magick_bin = resolve_magick(args.magick_bin, allow_missing=args.dry_run)
        configure_magick_env(
            tmp_dir=magick_tmp_dir,
            memory_limit=args.magick_memory_limit,
            map_limit=args.magick_map_limit,
            area_limit=args.magick_area_limit,
            disk_limit=args.magick_disk_limit,
            thread_limit=args.magick_thread_limit,
            dry_run=args.dry_run,
        )

    if not input_root.is_dir():
        print(f"ERROR: input root does not exist: {input_root}", file=sys.stderr)
        return 1
    if not metadata_dir.is_dir():
        print(f"ERROR: metadata dir does not exist: {metadata_dir}", file=sys.stderr)
        return 1
    if args.sub_factor <= 0:
        print("ERROR: --sub-factor must be > 0", file=sys.stderr)
        return 1

    if shutil.which("image_mosaic") is None and not args.dry_run:
        print("ERROR: required command not found on PATH: image_mosaic", file=sys.stderr)
        return 1

    if args.export_footprint_refinement_only:
        if not output_root.is_dir():
            print(f"ERROR: output root does not exist: {output_root}", file=sys.stderr)
            return 1
        if args.one_image:
            image_ids = [resolve_one_image_id(args.one_image, output_root)]
        elif args.only_images:
            image_ids = []
            seen: set[str] = set()
            for raw in args.only_images:
                iid = raw.strip()
                if (not iid) or (iid in seen):
                    continue
                seen.add(iid)
                image_ids.append(resolve_one_image_id(iid, output_root))
        else:
            image_ids = discover_image_ids(output_root)

        if not image_ids:
            print("No mosaic folders found to export.")
            return 0

        success: List[str] = []
        failed: List[Tuple[str, str]] = []
        for image_id in image_ids:
            try:
                ok, msg = export_for_footprint_refinement(
                    image_id=image_id,
                    metadata_dir=metadata_dir,
                    output_root=output_root,
                    dry_run=args.dry_run,
                )
                if ok:
                    success.append(image_id)
                    print(f"[{now()}] OK {image_id} ({msg})")
                else:
                    failed.append((image_id, msg))
                    print(f"[{now()}] FAIL {image_id}: {msg}")
            except Exception as exc:  # noqa: BLE001
                failed.append((image_id, str(exc)))
                print(f"[{now()}] FAIL {image_id}: {exc}")

        print("")
        print("=== Footprint refinement export summary ===")
        print(f"Success: {len(success)}")
        for img in success:
            print(f"  - {img}")
        print(f"Failed: {len(failed)}")
        for img, reason in failed:
            print(f"  - {img}: {reason}")
        return 0 if not failed else 2

    if args.one_image:
        image_ids = [resolve_one_image_id(args.one_image, input_root)]
    elif args.only_images:
        image_ids = []
        seen: set[str] = set()
        for raw in args.only_images:
            iid = raw.strip()
            if (not iid) or (iid in seen):
                continue
            seen.add(iid)
            image_ids.append(resolve_one_image_id(iid, input_root))
    else:
        image_ids = discover_image_ids(input_root)

    if not image_ids:
        print("No image folders found to process.")
        return 0

    total_subsets = 0
    for img_id in image_ids:
        img_dir = input_root / img_id
        if img_dir.is_dir():
            total_subsets += len(
                collect_subset_tifs(
                    img_dir,
                    image_id=img_id,
                    reverse_a_order=(not args.no_reverse_a_order),
                )
            )

    title = "\033[1;33mKH9 Mosaicking\033[0m"
    pad = 4
    width = visible_len(title) + pad * 2
    print()
    print("=" * width)
    print(title.center(width))
    print("=" * width)
    print()
    print("\033[1;33m" + f"Num of KH9 images = {len(image_ids)}" + "\033[0m")
    print("\033[1;33m" + f"Num of subsets = {total_subsets}" + "\033[0m"+ "\n")
    print()
    print("\033[1;33m" + f"""⚠️  A-camera workflow: subsets are already 180° corrected in crop_rotate.py.
           Mosaics are stitched with reversed A-order (_j → _a) and are NOT post-rotated here.""" + "\033[0m")

    success: List[str] = []
    failed: List[Tuple[str, str]] = []
    t0 = time.time()

    progress_ctx = None
    if tqdm is not None:
        progress_ctx = tqdm(total=len(image_ids), desc="Progress", unit="image", dynamic_ncols=True)

    for image_id in image_ids:
        if progress_ctx is not None:
            progress_ctx.set_description(f"Progress (Current: {image_id})")
        else:
            print(f"[{now()}] PROCESS {image_id}")

        step_t0 = time.time()
        try:
            ok, reason = process_one(
                image_id=image_id,
                input_root=input_root,
                metadata_dir=metadata_dir,
                output_root=output_root,
                overlap_width=args.overlap_width,
                sub_factor=args.sub_factor,
                quicklook_width=args.quicklook_width,
                reverse_a_order=(not args.no_reverse_a_order),
                magick_bin=magick_bin,
                resume=args.resume,
                dry_run=args.dry_run,
            )
            elapsed = time.time() - step_t0
            if ok:
                success.append(image_id)
                if progress_ctx is None:
                    print(f"[{now()}] OK {image_id} ({elapsed:.2f}s)")
            else:
                failed.append((image_id, reason))
                if progress_ctx is None:
                    print(f"[{now()}] FAIL {image_id}: {reason} ({elapsed:.2f}s)")
        except Exception as exc:  # noqa: BLE001
            elapsed = time.time() - step_t0
            failed.append((image_id, str(exc)))
            if progress_ctx is None:
                print(f"[{now()}] FAIL {image_id}: {exc} ({elapsed:.2f}s)")
        finally:
            if args.cleanup_magick_tmp:
                clear_magick_tmp(magick_tmp_dir, dry_run=args.dry_run)

        if progress_ctx is not None:
            progress_ctx.update(1)
            progress_ctx.set_postfix_str(f"current={image_id}, ok={len(success)}, fail={len(failed)}")

    if progress_ctx is not None:
        progress_ctx.close()

    total = time.time() - t0
    print("=" * width)
    print("\033[1;33m" + f"✅  Done! Total time: {total:.2f}s" + "\033[0m")
    print("\033[1;33m" + f"⏱️  Total time: {total:.2f}s" + "\033[0m")
    print("=" * width)

    print("")
    print("=== Summary ===")
    print(f"Success: {len(success)}")
    for img in success:
        print(f"  - {img}")
    print(f"Failed: {len(failed)}")
    for img, reason in failed:
        print(f"  - {img}: {reason}")

    return 0 if not failed else 2

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
