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
    - Pair name  = auto-derived from image IDs
    - Corner source priority (applied per image):
        1. <mosaic_dir>/for_footprint_refinement/<image_id>_mosaic_sub16_for_footprint_refinement.tfwx
           (+ .tif.aux.xml)  — from manual ArcGIS/QGIS georeferencing.
           When used, a matching <image_id>_refined_footprint.shp is also written
           in that same directory, and used as the DEM-clip footprint.
        2. data/aux_files/metadata/<image_id>.txt (USGS NW/NE/SE/SW corners)
           When used, the existing <mosaic_dir>/footprint/<image_id>_footprint.shp
           is used as the DEM-clip footprint.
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
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from osgeo import gdal, ogr, osr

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


# ---------------------------------------------------------------------------
# Corner-source hierarchy (tfwx → USGS metadata)
# ---------------------------------------------------------------------------
# These helpers mirror stage_a6_pair_selection.py so the same priority order
# applies to cam_gen corner files and to the footprint used for DEM clipping.


def _read_world_file(path: Path) -> Tuple[float, float, float, float, float, float]:
    """Read a .tfw/.tfwx (European decimal commas tolerated). Returns GDAL GT."""
    vals = [ln.strip().replace(",", ".") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(vals) < 6:
        raise RuntimeError(f"Invalid world file (need 6 lines): {path}")
    a = float(vals[0]); d = float(vals[1])
    b = float(vals[2]); e = float(vals[3])
    c = float(vals[4]); f = float(vals[5])
    ulx = c - 0.5 * a - 0.5 * b
    uly = f - 0.5 * d - 0.5 * e
    return (ulx, a, b, uly, d, e)


def _aux_to_srs(aux_path: Path) -> osr.SpatialReference:
    """Parse CRS from ArcGIS .aux.xml (WKID or WKT)."""
    tree = ET.parse(aux_path)
    root = tree.getroot()
    wkid = None
    for tag in ("LatestWKID", "WKID"):
        elems = list(root.iter(tag))
        if elems:
            txt = (elems[-1].text or "").strip()
            if txt.isdigit():
                wkid = int(txt)
                break
    if wkid is not None:
        srs = osr.SpatialReference()
        if srs.ImportFromEPSG(wkid) == 0:
            return srs
    for tag in ("WKT", "WKT2"):
        elems = list(root.iter(tag))
        if elems:
            txt = (elems[-1].text or "").strip()
            if txt:
                srs = osr.SpatialReference()
                if srs.ImportFromWkt(txt) == 0:
                    return srs
    raise RuntimeError(f"Could not parse CRS from aux.xml: {aux_path}")


def _corners_from_gt(
    gt: Tuple[float, float, float, float, float, float],
    width: int,
    height: int,
    srs: osr.SpatialReference,
) -> List[Tuple[float, float]]:
    px = [(0, 0), (width, 0), (width, height), (0, height)]  # UL, UR, LR, LL
    pts = []
    for col, row in px:
        x = gt[0] + col * gt[1] + row * gt[2]
        y = gt[3] + col * gt[4] + row * gt[5]
        pts.append((x, y))
    wgs84 = osr.SpatialReference(); wgs84.ImportFromEPSG(4326)
    src = srs.Clone()
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not src.IsSame(wgs84):
        ct = osr.CoordinateTransformation(src, wgs84)
        out: List[Tuple[float, float]] = []
        for x, y in pts:
            lon, lat, *_ = ct.TransformPoint(x, y)
            out.append((lon, lat))
        return out
    return pts


def corners_from_refinement_georef(image_id: str, mosaic_dir: Path) -> Optional[List[Tuple[float, float]]]:
    """Read corners from manual-georef sidecars in <mosaic_dir>/for_footprint_refinement/."""
    ref_tif = (
        mosaic_dir
        / "for_footprint_refinement"
        / f"{image_id}_mosaic_sub16_for_footprint_refinement.tif"
    )
    tfwx = ref_tif.with_suffix(".tfwx")
    aux = Path(str(ref_tif) + ".aux.xml")
    if not ref_tif.is_file() or not tfwx.is_file() or not aux.is_file():
        return None
    ds = gdal.Open(str(ref_tif), gdal.GA_ReadOnly)
    if ds is None:
        return None
    w = int(ds.RasterXSize)
    h = int(ds.RasterYSize)
    ds = None
    gt = _read_world_file(tfwx)
    srs = _aux_to_srs(aux)
    return _corners_from_gt(gt, w, h, srs)


def corners_from_metadata_txt(aux_meta_dir: Path, image_id: str) -> Optional[List[Tuple[float, float]]]:
    """Read corners from USGS metadata TXT in data/aux_files/metadata/."""
    p = aux_meta_dir / f"{image_id}.txt"
    if not p.is_file():
        return None
    kv: Dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        if "\t" in line:
            k, v = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            k, v = parts
        kv[k.strip().lower()] = v.strip()
    required = [
        "nw corner lat dec", "nw corner long dec",
        "ne corner lat dec", "ne corner long dec",
        "se corner lat dec", "se corner long dec",
        "sw corner lat dec", "sw corner long dec",
    ]
    if not all(k in kv for k in required):
        return None
    nw = (float(kv["nw corner long dec"]), float(kv["nw corner lat dec"]))
    ne = (float(kv["ne corner long dec"]), float(kv["ne corner lat dec"]))
    se = (float(kv["se corner long dec"]), float(kv["se corner lat dec"]))
    sw = (float(kv["sw corner long dec"]), float(kv["sw corner lat dec"]))
    return [nw, ne, se, sw]  # UL, UR, LR, LL


def corners_to_camgen_str(corners: List[Tuple[float, float]]) -> str:
    """Format 4 corners (UL,UR,LR,LL) as cam_gen --lon-lat-values string."""
    if len(corners) != 4:
        raise RuntimeError(f"Need 4 corners, got {len(corners)}")
    tokens: List[str] = []
    for lon, lat in corners:
        tokens.extend([f"{lon:.15f}", f"{lat:.15f}"])
    return " ".join(tokens)


def write_footprint_shp_from_corners(
    shp_path: Path,
    image_id: str,
    corners: List[Tuple[float, float]],
) -> None:
    """Write a 5-vertex closed-polygon shapefile (UL→UR→LR→LL→UL) in EPSG:4326."""
    if len(corners) != 4:
        raise RuntimeError(f"Need 4 corners for {image_id}, got {len(corners)}")
    shp_path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if shp_path.exists():
        drv.DeleteDataSource(str(shp_path))
    ds = drv.CreateDataSource(str(shp_path))
    srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    lyr = ds.CreateLayer("footprint", srs, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("image_id", ogr.OFTString))
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in corners:
        ring.AddPoint_2D(lon, lat)
    ring.AddPoint_2D(corners[0][0], corners[0][1])  # close ring
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetField("image_id", image_id)
    feat.SetGeometry(poly)
    lyr.CreateFeature(feat)
    feat = None
    ds = None


def resolve_corners_and_footprint(
    image_id: str,
    mosaic_dir: Path,
    aux_meta_dir: Path,
) -> Tuple[List[Tuple[float, float]], str, Path]:
    """
    Resolve corner source with priority: tfwx → USGS metadata.

    Returns (corners, source_tag, footprint_shp_path).

    - If tfwx is the source: writes a refined footprint shp inside
      <mosaic_dir>/for_footprint_refinement/<image_id>_refined_footprint.shp
      and returns that path.
    - If metadata is the source: returns the existing metadata-derived
      <mosaic_dir>/footprint/<image_id>_footprint.shp path.
    """
    corners = corners_from_refinement_georef(image_id, mosaic_dir)
    if corners is not None:
        refined_shp = (
            mosaic_dir
            / "for_footprint_refinement"
            / f"{image_id}_refined_footprint.shp"
        )
        write_footprint_shp_from_corners(refined_shp, image_id, corners)
        return corners, "tfwx+aux.xml", refined_shp

    corners = corners_from_metadata_txt(aux_meta_dir, image_id)
    if corners is not None:
        meta_shp = mosaic_dir / "footprint" / f"{image_id}_footprint.shp"
        if not meta_shp.is_file():
            raise FileNotFoundError(
                f"Metadata corners resolved but footprint shp missing: {meta_shp}"
            )
        return corners, "metadata", meta_shp

    raise RuntimeError(
        f"No corner source available for {image_id} "
        f"(tried tfwx in {mosaic_dir}/for_footprint_refinement/ and "
        f"metadata in {aux_meta_dir})"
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
    parser.add_argument(
        "--aux-meta-dir",
        default="/home/developer/KH_Sat_Imgery_Processing/data/aux_files/metadata",
        help="Directory holding <image_id>.txt USGS metadata files (MODE B fallback corner source)",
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

        aux_meta_dir = Path(args.aux_meta_dir)

        corners_1, src_1, shp1 = resolve_corners_and_footprint(img1_id, mdir1, aux_meta_dir)
        corners_2, src_2, shp2 = resolve_corners_and_footprint(img2_id, mdir2, aux_meta_dir)
        corner_str_1 = corners_to_camgen_str(corners_1)
        corner_str_2 = corners_to_camgen_str(corners_2)

        pair_name = derive_pair_name_from_ids(img1_id, img2_id)
        log_info(f"MODE B: mosaic dirs | pair_name={pair_name}")
        log_info(f"  corner_source_{img1_id}={src_1}  footprint_shp={shp1}")
        log_info(f"  corner_source_{img2_id}={src_2}  footprint_shp={shp2}")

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
