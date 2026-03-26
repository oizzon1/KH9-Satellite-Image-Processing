#!/usr/bin/env python3
"""
Build pair DEM by unioning pair footprints, buffering, and cropping source DEM.

Two input modes are supported:

MODE A – tile refined footprint SHPs (primary workflow):
    python build_dem_pair.py \\
        --tile-shp-1 data/images/mosaic_tiles/D3C1213-200366F048_tiles/georef_tiles/refined_footprints/D3C1213-200366F048_tile_2_refined_foot.shp \\
        --tile-shp-2 data/images/mosaic_tiles/D3C1213-200366A049_tiles/georef_tiles/refined_footprints/D3C1213-200366A049_tile_2_refined_foot.shp \\
        --dem data/dem/GR_EUDEM_WGS84.tif

    Pair name is auto-derived from SHP stems by stripping the '_refined_foot' suffix:
        D3C1213-200366F048_tile_2_refined_foot.shp  →  D3C1213-200366F048_tile_2
        D3C1213-200366A049_tile_2_refined_foot.shp  →  D3C1213-200366A049_tile_2
        pair name  →  D3C1213-200366F048_tile_2_D3C1213-200366A049_tile_2

    Corner coords are NOT written — they already exist in refined_footprints/
    from build_cam_init_inputs.py.

MODE B – mosaic dirs:
    python build_dem_pair.py \\
        --mosaic-dir-1 data/images/mosaics/D3C1213-200366F048 \\
        --mosaic-dir-2 data/images/mosaics/D3C1213-200366A049 \\
        --dem data/dem/GR_EUDEM_WGS84.tif

    - Image ID   = mosaic directory name
    - Footprint  = <mosaic_dir>/footprint/<image_id>_footprint.shp
    - Corners    = <mosaic_dir>/<image_id>_corner_coords_wgs84.txt
    - Pair name  = auto-derived from image IDs
    - Corner lon/lat string (cam_gen format) is printed and saved to the pair DEM dir

Corner coords file format for MODE B (tab-separated, header line + 4 rows):
    image_id: ...
    crs: EPSG:4326
    order: UL UR LR LL
    label\\tlon\\tlat
    UL\\t<lon>\\t<lat>
    UR\\t<lon>\\t<lat>
    LR\\t<lon>\\t<lat>
    LL\\t<lon>\\t<lat>

Output (both modes):
    data/dem/<pair_name>/<pair_name>_dem.tif
    data/dem/<pair_name>/pair_union_buffer.geojson
    data/aux_files/corners/<pair_name>/<image_id>_cam_gen_corners.txt  (MODE B only)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

from osgeo import gdal, ogr

gdal.UseExceptions()
ogr.UseExceptions()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log_info(message: str) -> None:
    print(f"[build_dem_pair] {message}")


def derive_pair_name_from_ids(img1_id: str, img2_id: str) -> str:
    """
    Derive pair name from two mosaic image IDs.
    E.g. D3C1213-200366F048 + D3C1213-200366A049 -> pair_D3C1213-200366_F048_A049
    """
    def split_id(image_id: str) -> tuple[str, str]:
        """Return (scene_prefix, cam_frame_suffix) by finding the last alpha-run."""
        for i in range(len(image_id) - 1, -1, -1):
            if not image_id[i].isdigit():
                suffix = image_id[i:]  # e.g. F048 or A049
                prefix = image_id[:i]   # e.g. D3C1213-200366
                return prefix, suffix
        return image_id, ""

    p1, s1 = split_id(img1_id)
    p2, s2 = split_id(img2_id)
    if p1 != p2:
        raise ValueError(
            f"Images do not share the same scene prefix: {img1_id!r} vs {img2_id!r}"
        )
    return f"pair_{p1}_{s1}_{s2}"


def derive_pair_name_from_tile_shps(shp1: Path, shp2: Path) -> tuple[str, str, str]:
    """
    Derive tile stems and pair name from two refined footprint SHP paths.

    Strips '_refined_foot' suffix from the SHP stem if present:
        D3C1213-200366F048_tile_2_refined_foot.shp  →  D3C1213-200366F048_tile_2

    Pair name = '{stem1}_{stem2}'.
    Returns (stem1, stem2, pair_name).
    """
    def strip_suffix(stem: str) -> str:
        if stem.endswith("_refined_foot"):
            return stem[: -len("_refined_foot")]
        return stem

    stem1 = strip_suffix(shp1.stem)
    stem2 = strip_suffix(shp2.stem)
    return stem1, stem2, f"{stem1}_{stem2}"


def read_geom(shp_path: Path) -> ogr.Geometry:
    ds = ogr.Open(str(shp_path))
    if ds is None:
        raise RuntimeError(f"Cannot open shapefile: {shp_path}")
    lyr = ds.GetLayer(0)
    feat = lyr.GetNextFeature()
    if feat is None:
        raise RuntimeError(f"No feature found in shapefile: {shp_path}")
    geom = feat.GetGeometryRef()
    if geom is None:
        raise RuntimeError(f"No geometry in shapefile: {shp_path}")
    out = geom.Clone()
    feat = None
    ds = None
    return out


def parse_corner_coords(txt_path: Path) -> str:
    """
    Parse <image_id>_corner_coords_wgs84.txt (MODE B tab-separated format).
    Returns cam_gen-ready string: 'lon_UL lat_UL lon_UR lat_UR lon_LR lat_LR lon_LL lat_LL'
    """
    order = ["UL", "UR", "LR", "LL"]
    coords: dict[str, tuple[float, float]] = {}

    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and parts[0] in order:
                label = parts[0]
                lon = float(parts[1])
                lat = float(parts[2])
                coords[label] = (lon, lat)

    missing = [k for k in order if k not in coords]
    if missing:
        raise ValueError(f"Corner coords file missing entries: {missing} in {txt_path}")

    tokens = []
    for label in order:
        lon, lat = coords[label]
        tokens.extend([str(lon), str(lat)])
    return " ".join(tokens)


def find_footprint_shp(mosaic_dir: Path, image_id: str) -> Path:
    """
    Find footprint shapefile in <mosaic_dir>/footprint/<image_id>_footprint.shp
    """
    candidate = mosaic_dir / "footprint" / f"{image_id}_footprint.shp"
    if candidate.is_file():
        return candidate
    # Fallback: any .shp inside footprint subdir
    fp_dir = mosaic_dir / "footprint"
    if fp_dir.is_dir():
        shps = list(fp_dir.glob("*.shp"))
        if len(shps) == 1:
            return shps[0]
    raise FileNotFoundError(
        f"Footprint shapefile not found for {image_id} in {mosaic_dir}/footprint/"
    )


def find_corner_coords_file(mosaic_dir: Path, image_id: str) -> Path:
    """Find *_corner_coords_wgs84.txt in mosaic_dir (MODE B)."""
    candidate = mosaic_dir / f"{image_id}_corner_coords_wgs84.txt"
    if candidate.is_file():
        return candidate
    matches = list(mosaic_dir.glob("*_corner_coords_wgs84.txt"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Corner coords file not found for {image_id} in {mosaic_dir}"
    )


def check_dem_size(dem_path: Path, limit: int = 79999) -> tuple[int, int, bool]:
    ds = gdal.Open(str(dem_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open DEM: {dem_path}")
    w = ds.RasterXSize
    h = ds.RasterYSize
    ds = None
    ok = w <= limit and h <= limit
    return w, h, ok


def remove_other_pair_dirs(dem_root: Path, keep_pair_name: str) -> None:
    if not dem_root.is_dir():
        return
    for p in dem_root.iterdir():
        if not p.is_dir():
            continue
        if p.name == keep_pair_name:
            continue
        shutil.rmtree(p)
        print(f"[cleanup] removed_old_pair_dem_dir={p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Build pair DEM from pair footprint union.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # MODE A: tile refined footprint SHPs
    parser.add_argument(
        "--tile-shp-1",
        default=None,
        metavar="SHP",
        help=(
            "Refined footprint SHP for tile 1 (MODE A). "
            "E.g. .../refined_footprints/D3C1213-200366F048_tile_2_refined_foot.shp"
        ),
    )
    parser.add_argument(
        "--tile-shp-2",
        default=None,
        metavar="SHP",
        help=(
            "Refined footprint SHP for tile 2 (MODE A). "
            "E.g. .../refined_footprints/D3C1213-200366A049_tile_2_refined_foot.shp"
        ),
    )

    # MODE B: mosaic dirs
    parser.add_argument(
        "--mosaic-dir-1",
        default=None,
        help="Mosaic directory for image 1, e.g. data/images/mosaics/D3C1213-200366F048 (MODE B)",
    )
    parser.add_argument(
        "--mosaic-dir-2",
        default=None,
        help="Mosaic directory for image 2, e.g. data/images/mosaics/D3C1213-200366A049 (MODE B)",
    )

    # Common args
    parser.add_argument(
        "--dem",
        default="/home/developer/KH_Sat_Imgery_Processing/data/dem/GR_EUDEM_WGS84.tif",
        help="Source DEM path",
    )
    parser.add_argument(
        "--dem-root",
        default="/home/developer/KH_Sat_Imgery_Processing/data/dem/pairs_dem",
        help="Root directory to store per-pair DEM subdirs (default: data/dem/pairs_dem)",
    )
    parser.add_argument(
        "--buffer-deg",
        type=float,
        default=0.02,
        help="Buffer distance in degrees around union footprint (default: 0.02)",
    )
    parser.add_argument(
        "--clear-other-pairs",
        action="store_true",
        help="Delete pair DEM subdirs under --dem-root except current pair",
    )
    parser.add_argument(
        "--asp-size-limit",
        type=int,
        default=79999,
        help="ASP max pixel dimension limit to validate output DEM (default: 79999)",
    )
    args = parser.parse_args()

    dem_path = Path(args.dem)
    dem_root = Path(args.dem_root)

    if not dem_path.is_file():
        print(f"ERROR: DEM does not exist: {dem_path}", file=sys.stderr)
        return 1

    # -----------------------------------------------------------------------
    # Resolve inputs depending on mode
    # -----------------------------------------------------------------------

    mode_a = args.tile_shp_1 is not None or args.tile_shp_2 is not None
    mode_b = args.mosaic_dir_1 is not None or args.mosaic_dir_2 is not None

    if mode_a and mode_b:
        print(
            "ERROR: Use either --tile-shp-1/2 (MODE A) or --mosaic-dir-1/2 (MODE B), not both.",
            file=sys.stderr,
        )
        return 1

    if not mode_a and not mode_b:
        print(
            "ERROR: Provide either --tile-shp-1 + --tile-shp-2 (MODE A) "
            "or --mosaic-dir-1 + --mosaic-dir-2 (MODE B).",
            file=sys.stderr,
        )
        return 1

    corner_str_1: Optional[str] = None
    corner_str_2: Optional[str] = None
    img1_id: str
    img2_id: str

    if mode_a:
        if args.tile_shp_1 is None or args.tile_shp_2 is None:
            print("ERROR: Both --tile-shp-1 and --tile-shp-2 are required in MODE A.", file=sys.stderr)
            return 1

        shp1 = Path(args.tile_shp_1)
        shp2 = Path(args.tile_shp_2)

        for shp in (shp1, shp2):
            if not shp.is_file():
                print(f"ERROR: tile SHP does not exist: {shp}", file=sys.stderr)
                return 1

        img1_id, img2_id, pair_name = derive_pair_name_from_tile_shps(shp1, shp2)
        log_info(f"MODE A: tile SHPs | pair_name={pair_name}")
        log_info(f"  tile_1={img1_id}  shp={shp1.name}")
        log_info(f"  tile_2={img2_id}  shp={shp2.name}")

    else:  # MODE B
        if args.mosaic_dir_1 is None or args.mosaic_dir_2 is None:
            print("ERROR: Both --mosaic-dir-1 and --mosaic-dir-2 are required in MODE B.", file=sys.stderr)
            return 1

        mdir1 = Path(args.mosaic_dir_1).resolve()
        mdir2 = Path(args.mosaic_dir_2).resolve()

        for d in (mdir1, mdir2):
            if not d.is_dir():
                print(f"ERROR: mosaic directory does not exist: {d}", file=sys.stderr)
                return 1

        img1_id = mdir1.name
        img2_id = mdir2.name

        shp1 = find_footprint_shp(mdir1, img1_id)
        shp2 = find_footprint_shp(mdir2, img2_id)

        cc1 = find_corner_coords_file(mdir1, img1_id)
        cc2 = find_corner_coords_file(mdir2, img2_id)
        corner_str_1 = parse_corner_coords(cc1)
        corner_str_2 = parse_corner_coords(cc2)

        pair_name = derive_pair_name_from_ids(img1_id, img2_id)
        log_info(f"MODE B: mosaic dirs | pair_name={pair_name}")

    # -----------------------------------------------------------------------
    # Build union geometry and output DEM
    # -----------------------------------------------------------------------

    g1 = read_geom(shp1)
    g2 = read_geom(shp2)

    union_geom = g1.Union(g2)
    buffered = union_geom.Buffer(args.buffer_deg)

    pair_dem_dir = dem_root / pair_name
    pair_dem_dir.mkdir(parents=True, exist_ok=True)
    cutline_geojson = pair_dem_dir / f"{pair_name}_dem_footprint.geojson"
    out_dem = pair_dem_dir / f"{pair_name}_dem.tif"

    # Write cutline GeoJSON
    geojson_drv = ogr.GetDriverByName("GeoJSON")
    if cutline_geojson.exists():
        geojson_drv.DeleteDataSource(str(cutline_geojson))
    ds = geojson_drv.CreateDataSource(str(cutline_geojson))
    lyr = ds.CreateLayer("cutline", geom_type=ogr.wkbPolygon)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetGeometry(buffered)
    lyr.CreateFeature(feat)
    feat = None
    ds = None

    # Crop DEM
    warp_opts = gdal.WarpOptions(
        format="GTiff",
        cutlineDSName=str(cutline_geojson),
        cropToCutline=True,
        dstNodata=-9999,
    )
    out_ds = gdal.Warp(str(out_dem), str(dem_path), options=warp_opts)
    if out_ds is None:
        print("ERROR: gdal.Warp failed while creating pair DEM", file=sys.stderr)
        return 1
    out_ds = None

    # -----------------------------------------------------------------------
    # Validate ASP size limit
    # -----------------------------------------------------------------------

    w, h, ok = check_dem_size(out_dem, limit=args.asp_size_limit)
    log_info(f"pair_dem_size={w}x{h}px")
    if ok:
        log_info(f"asp_size_check=PASS (<= {args.asp_size_limit}px in each dim)")
    else:
        log_info(
            f"asp_size_check=WARNING: DEM size {w}x{h} exceeds ASP limit {args.asp_size_limit}. "
            "Reduce --buffer-deg or use a smaller tile extent."
        )

    # -----------------------------------------------------------------------
    # Save and print corner coord strings (MODE B only)
    # Corner coords in MODE A already exist in refined_footprints/ from
    # build_cam_init_inputs.py — no need to re-write them here.
    # -----------------------------------------------------------------------

    if mode_b:
        corners_dir = Path("data/aux_files/corners") / pair_name
        corners_dir.mkdir(parents=True, exist_ok=True)
        for img_id, corner_str in [(img1_id, corner_str_1), (img2_id, corner_str_2)]:
            out_cc = corners_dir / f"{img_id}_cam_gen_corners.txt"
            with open(out_cc, "w", encoding="utf-8") as f:
                f.write(f"# cam_gen --lon-lat-values string for {img_id}\n")
                f.write(f"# Order: UL_lon UL_lat UR_lon UR_lat LR_lon LR_lat LL_lon LL_lat\n")
                f.write(f"{corner_str}\n")
            log_info(f"corner_coords_{img_id}={corner_str}")
            log_info(f"corner_coords_saved={out_cc}")

    # -----------------------------------------------------------------------
    # Optional cleanup
    # -----------------------------------------------------------------------

    if args.clear_other_pairs:
        remove_other_pair_dirs(dem_root, pair_name)

    elapsed = time.perf_counter() - t0
    log_info(f"status=success")
    log_info(f"pair={pair_name}")
    log_info(f"tile_ids={img1_id},{img2_id}")
    log_info(f"pair_footprint={cutline_geojson}")
    log_info(f"pair_dem={out_dem}")
    log_info(f"elapsed_sec={elapsed:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
