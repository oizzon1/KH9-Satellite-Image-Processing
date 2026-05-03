#!/usr/bin/env python3
"""Solo-image NITF/RPC builder for KH-9 mosaics that have no stereo partner.

Use case: a strip-end image (e.g. F065 with no F066 forward partner) still needs
an RPC NITF to fill an AOI tile. We have no bundle adjustment to lean on, so we
infer the camera directly from corner coordinates with cam_gen, lift it to full
resolution, and clip the RPC fitting to the requested AOI tile polygon.

Outputs land under ``results_kh_derivatives/results_ASP/<image_id>_solo/`` with
the NITF placed in
``results_kh_derivatives/results_NITF-RPC/<aoi_name>/<image_id>_solo/``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from osgeo import gdal, ogr, osr  # noqa: E402

from kh_modules.kh_postprocessing_module import stage_c1_rpc_generation as c1  # noqa: E402

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    bar = "═" * 78
    print(f"\n\033[1;36m{bar}\033[0m")
    print(f"\033[1;36m  {title}\033[0m")
    print(f"\033[1;36m{bar}\033[0m")


def _ok(msg: str) -> None:
    print(f"\033[1;32m✅ {msg}\033[0m")


def _warn(msg: str) -> None:
    print(f"\033[1;33m⚠️  {msg}\033[0m")


def _err(msg: str) -> None:
    print(f"\033[1;31m❌ {msg}\033[0m")


def _step(msg: str) -> None:
    print(f"\033[1;34m→ {msg}\033[0m")


def _resolve_corners(
    image_id: str,
    mosaics_root: Path,
    aux_root: Path,
    out_file: Path,
) -> str:
    """Try refinement → metadata → initial footprint, write camgen corners file."""
    sources = [
        (
            "for_footprint_refinement tfwx+aux.xml",
            lambda: c1.corners_from_refinement_georef(image_id, mosaics_root),
        ),
        (
            "aux_files/metadata",
            lambda: c1.corners_from_metadata(aux_root / "metadata", image_id),
        ),
        (
            f"aux_files/{c1.DEFAULT_IM_FP_FROM_META_DIRNAME}",
            lambda: c1.corners_from_initial_footprint(
                aux_root / c1.DEFAULT_IM_FP_FROM_META_DIRNAME, image_id
            ),
        ),
    ]
    for source, getter in sources:
        try:
            corners = getter()
        except Exception as exc:
            _warn(f"Corners source failed ({source}): {exc}")
            corners = None
        if corners is None:
            continue
        c1.write_camgen_corners(out_file, image_id, corners, source)
        _ok(f"Corners written from {source} → {out_file}")
        return source
    raise RuntimeError(
        f"Could not resolve corners for {image_id} from refinement, metadata, or footprint."
    )


def _clip_dem_to_corners(
    source_dem: Path,
    corners_lonlat: List[Tuple[float, float]],
    out_path: Path,
    buffer_deg: float = 0.05,
) -> None:
    """Clip the source DEM to the image footprint plus a buffer (degrees)."""
    lons = [c[0] for c in corners_lonlat]
    lats = [c[1] for c in corners_lonlat]
    minx = min(lons) - buffer_deg
    maxx = max(lons) + buffer_deg
    miny = min(lats) - buffer_deg
    maxy = max(lats) + buffer_deg
    cmd = [
        "gdalwarp",
        "-overwrite",
        "-te",
        f"{minx}",
        f"{miny}",
        f"{maxx}",
        f"{maxy}",
        "-r",
        "bilinear",
        str(source_dem),
        str(out_path),
    ]
    c1.run_cmd(cmd, dry_run=False)


def _read_corners_from_camgen_file(path: Path) -> List[Tuple[float, float]]:
    """Re-read the 4 corners from the cam_gen corners file."""
    line = c1.parse_refined_cam_line(path)
    vals = [float(x) for x in line.split()]
    if len(vals) != 8:
        raise RuntimeError(f"Expected 8 lon/lat values, got {len(vals)} from {path}")
    return [
        (vals[0], vals[1]),
        (vals[2], vals[3]),
        (vals[4], vals[5]),
        (vals[6], vals[7]),
    ]


def _read_tile_polygon(scheme_shp: Path, tile_index: int) -> List[Tuple[float, float]]:
    """Return polygon ring vertices (lon, lat) for the given tile feature."""
    ds = ogr.Open(str(scheme_shp))
    if ds is None:
        raise RuntimeError(f"Cannot open scheme shapefile {scheme_shp}")
    lyr = ds.GetLayer(0)
    n = lyr.GetFeatureCount()
    if tile_index < 0 or tile_index >= n:
        raise RuntimeError(
            f"tile_index {tile_index} out of range (scheme has {n} features)"
        )
    feat = lyr.GetFeature(tile_index)
    if feat is None:
        feat = None
        for i, f in enumerate(lyr):
            if i == tile_index:
                feat = f
                break
        lyr.ResetReading()
    if feat is None:
        raise RuntimeError(f"No feature at index {tile_index} in {scheme_shp}")
    geom = feat.GetGeometryRef()
    if geom is None or geom.GetGeometryType() not in (ogr.wkbPolygon, ogr.wkbMultiPolygon):
        raise RuntimeError(f"Feature {tile_index} is not a polygon")
    if geom.GetGeometryType() == ogr.wkbMultiPolygon:
        geom = geom.GetGeometryRef(0)
    ring = geom.GetGeometryRef(0)
    pts: List[Tuple[float, float]] = []
    for i in range(ring.GetPointCount()):
        x, y, _ = ring.GetPoint(i)
        pts.append((x, y))
    ds = None
    return pts


def _bbox_of(points: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    return (min(lons), min(lats), max(lons), max(lats))


def _intersect_bboxes(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float, float, float]]:
    minx = max(a[0], b[0])
    miny = max(a[1], b[1])
    maxx = min(a[2], b[2])
    maxy = min(a[3], b[3])
    if minx >= maxx or miny >= maxy:
        return None
    return (minx, miny, maxx, maxy)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a solo-image RPC NITF for a KH-9 mosaic that has no stereo partner."
    )
    p.add_argument("--image-id", required=True, help="e.g. D3C1206-400523F065")
    p.add_argument("--aoi-name", required=True, help="e.g. Arta_Thesprotia_Preveza")
    p.add_argument("--tile-scheme-shp", required=True, type=Path,
                   help="Shapefile with AOI tile polygons in WGS84")
    p.add_argument("--tile-index", required=True, type=int,
                   help="0-based feature index of the tile to fill")
    p.add_argument("--source-dem", required=True, type=Path,
                   help="Source DEM (orthometric or ellipsoidal — geoid handled here)")
    p.add_argument("--mosaics-root", default=REPO_ROOT / "data" / "images" / "mosaics",
                   type=Path)
    p.add_argument("--aux-root", default=REPO_ROOT / "data" / "aux_files", type=Path)
    p.add_argument("--results-asp-root",
                   default=REPO_ROOT / "results_kh_derivatives" / "results_ASP",
                   type=Path)
    p.add_argument("--results-rpc-root",
                   default=REPO_ROOT / "results_kh_derivatives" / "results_NITF-RPC",
                   type=Path)
    p.add_argument("--sample-tsai",
                   default=REPO_ROOT / "kh_modules" / "kh_processing_module"
                   / "files" / "KH9_cam_template_sub16.tsai",
                   type=Path)
    p.add_argument("--solo-suffix", default="_solo",
                   help="Suffix appended to image_id for the run dir")
    p.add_argument("--copy-to", default=None, type=Path,
                   help="Optional Windows mount dir to mirror the NITF into")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--full-image-height", action="store_true",
                   help="Clip only longitude to tile polygon; preserve full image latitude range")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dry = args.dry_run

    image_id = args.image_id
    run_name = f"{image_id}{args.solo_suffix}"
    run_dir = args.results_asp_root / run_name
    cam_dir = run_dir / "cameras"
    dem_dir = run_dir / "dem"
    rep_dir = run_dir / "reports"
    for d in (cam_dir, dem_dir, rep_dir):
        c1.ensure_dir(d)

    # Locate F065 mosaic + sub16
    mosaic_dir = args.mosaics_root / image_id
    full_img, sub_img = c1.get_mosaic_paths(image_id, args.mosaics_root)
    if not full_img.is_file() or not sub_img.is_file():
        _err(f"Mosaic files missing for {image_id} under {mosaic_dir}")
        return 2

    full_w, full_h = c1.image_dims(full_img)
    sub_w, sub_h = c1.image_dims(sub_img)

    _section(f"SOLO NITF — {image_id}")
    print(f"  AOI:               {args.aoi_name}")
    print(f"  Tile scheme:       {args.tile_scheme_shp.name} [feature #{args.tile_index}]")
    print(f"  Run dir:           {run_dir}")
    print(f"  Sub16 mosaic:      {sub_img.name}  ({sub_w}×{sub_h})")
    print(f"  Full-res mosaic:   {full_img.name}  ({full_w}×{full_h})")
    print(f"  Source DEM:        {args.source_dem}")
    print(f"  Sample TSAI:       {args.sample_tsai}")

    # 1) Resolve corners
    _section("1) Resolve corners")
    corners_file = cam_dir / f"{image_id}_cam_gen_corners.txt"
    source = _resolve_corners(image_id, args.mosaics_root, args.aux_root, corners_file)
    img_corners = _read_corners_from_camgen_file(corners_file)

    # 2) Prepare DEM (clip → ellipsoidal → UTM)
    _section("2) Prepare reference DEM (ellipsoidal, UTM)")
    dem_clipped = dem_dir / f"{image_id}_dem_clipped.tif"
    dem_ellip_prefix = dem_dir / "ref_ellipsoid.tif"
    dem_ellip = dem_dir / "ref_ellipsoid.tif-adj.tif"
    dem_utm = dem_dir / "ref_utm.tif"

    if not dry:
        _step(f"Clip source DEM to footprint+0.05° → {dem_clipped.name}")
        _clip_dem_to_corners(args.source_dem, img_corners, dem_clipped)

        _step("dem_geoid --reverse-adjustment (orthometric → ellipsoidal)")
        c1.run_cmd(
            ["dem_geoid", "--reverse-adjustment", str(dem_clipped),
             "-o", str(dem_ellip_prefix)],
            dry_run=False,
        )
        if not dem_ellip.is_file():
            # Some dem_geoid versions write directly to <prefix> (no -adj suffix).
            alt = dem_ellip_prefix
            if alt.is_file():
                shutil.copyfile(alt, dem_ellip)
            else:
                _err(f"dem_geoid output not found: {dem_ellip}")
                return 3

        epsg = c1.detect_utm_epsg_from_raster(dem_ellip)
        _step(f"Reproject ellipsoidal DEM → {epsg}")
        c1.run_cmd(
            ["gdalwarp", "-overwrite", "-t_srs", epsg, "-r", "bilinear",
             str(dem_ellip), str(dem_utm)],
            dry_run=False,
        )
    else:
        _ok("Dry run: skipping DEM prep")

    # 3) Adaptive sample TSAI (pitch tuned to actual ground span)
    _section("3) Build adaptive sample TSAI for sub16")
    sample_fields = c1.parse_tsai(args.sample_tsai)
    sample_pitch = float(sample_fields["pitch"])
    focal = float(sample_fields["f"])
    new_pitch = c1._compute_adaptive_pitch(
        corners_file=corners_file,
        image_width_px=sub_w,
        sample_pitch=sample_pitch,
        focal_length=focal,
    )
    if new_pitch is None:
        sample_for_camgen = args.sample_tsai
        _ok(f"Default pitch ({sample_pitch:.4e}) within 15% of actual span — no override")
    else:
        sample_for_camgen = c1._make_adaptive_sample_tsai(
            args.sample_tsai, new_pitch, cam_dir, tag=f"{image_id}"
        )
        _ok(f"Adaptive pitch {new_pitch:.6e} → {sample_for_camgen.name}")

    # 4) cam_gen on sub16
    _section("4) cam_gen on sub16 mosaic")
    sub_cam = cam_dir / f"{image_id}_sub16.tsai"
    sub_gcp = cam_dir / f"{image_id}_sub16.gcp"
    c1.run_cam_gen(
        image_sub16=sub_img,
        corners_file=corners_file,
        sample_tsai=sample_for_camgen,
        ref_utm=dem_utm,
        out_cam=sub_cam,
        out_gcp=sub_gcp,
        dry_run=dry,
    )
    if not dry and not sub_cam.is_file():
        _err(f"cam_gen did not produce {sub_cam}")
        return 4

    # 5) Lift sub16 → full-res
    _section("5) Lift sub16 camera → full-res")
    full_cam = cam_dir / f"{image_id}_fullres.tsai"
    if not dry:
        c1.infer_fullres_camera(sub_cam, sub_img, full_img, full_cam)
        _ok(f"Wrote {full_cam}")

    # 6) Compute clipping bbox = image footprint ∩ tile polygon
    _section("6) Compute lon/lat clipping range from tile polygon")
    tile_ring = _read_tile_polygon(args.tile_scheme_shp, args.tile_index)
    img_bbox = _bbox_of(img_corners)
    tile_bbox = _bbox_of(tile_ring)
    if args.full_image_height:
        lon_min = max(img_bbox[0], tile_bbox[0])
        lon_max = min(img_bbox[2], tile_bbox[2])
        if lon_min >= lon_max:
            _err(f"Image footprint does not overlap tile {args.tile_index} in longitude")
            return 5
        clip_bbox = (lon_min, img_bbox[1], lon_max, img_bbox[3])
    else:
        clip_bbox = _intersect_bboxes(img_bbox, tile_bbox)
        if clip_bbox is None:
            _err(
                f"Image footprint does not intersect tile {args.tile_index}\n"
                f"  image: {img_bbox}\n  tile:  {tile_bbox}"
            )
            return 5
    _ok(
        f"Tile bbox:  ({tile_bbox[0]:.5f}, {tile_bbox[1]:.5f}) → "
        f"({tile_bbox[2]:.5f}, {tile_bbox[3]:.5f})"
    )
    _ok(
        f"Clip bbox:  ({clip_bbox[0]:.5f}, {clip_bbox[1]:.5f}) → "
        f"({clip_bbox[2]:.5f}, {clip_bbox[3]:.5f})"
    )

    # 7) Height range from clipped DEM (ellipsoidal)
    _section("7) Compute height range")
    h_range = c1._dem_height_range(dem_ellip, buffer=200.0) if not dry else (-200.0, 3000.0)
    if h_range is None:
        _warn("Could not read DEM stats — falling back to (-200, 3000)")
        h_range = (-200.0, 3000.0)
    _ok(f"Height range (ellipsoidal): {h_range[0]:.1f} → {h_range[1]:.1f} m")

    # 8) Build NITF/RPC
    _section("8) Build NITF/RPC (cam2rpc + gdal_translate)")
    rpc_dir = args.results_rpc_root / args.aoi_name / f"{image_id}_solo"
    c1.ensure_dir(rpc_dir)
    out_ntf = rpc_dir / f"{image_id}__tile{args.tile_index:02d}_{args.aoi_name}_rpc00b.ntf"
    tmp_dir = run_dir / f"tmp_cam2rpc_tile{args.tile_index:02d}"
    c1.ensure_dir(tmp_dir)

    cam2rpc = c1.find_cam2rpc(None)
    gdalinfo_bin = c1.check_exe("gdalinfo")
    gdaltransform_bin = c1.check_exe("gdaltransform")
    gdal_translate_bin = c1.check_exe("gdal_translate")

    c1.build_ntf_rpc(
        cam2rpc_bin=cam2rpc,
        gdalinfo_bin=gdalinfo_bin,
        gdaltransform_bin=gdaltransform_bin,
        gdal_translate_bin=gdal_translate_bin,
        image_path=full_img,
        camera_path=full_cam,
        dem_path=dem_ellip,
        out_ntf=out_ntf,
        tmp_dir=tmp_dir,
        dry_run=dry,
        lon_lat_range=clip_bbox,
        height_range=h_range,
    )

    # 9) Optional Windows mirror
    if args.copy_to is not None and not dry:
        _section("9) Mirror NITF to Windows mount")
        try:
            args.copy_to.mkdir(parents=True, exist_ok=True)
            files: List[Path] = [out_ntf]
            for ext in (".aux.xml", ".ovr"):
                p = out_ntf.with_suffix(out_ntf.suffix + ext)
                if p.is_file():
                    files.append(p)
            for f in files:
                shutil.copy2(f, args.copy_to / f.name)
                _ok(f"copied {f.name} → {args.copy_to}")
            sidecar = rpc_dir / "COPIED_TO_WINDOWS.txt"
            sidecar.write_text(
                f"image_id={image_id}\n"
                f"aoi={args.aoi_name}\n"
                f"copied_to={args.copy_to}\n"
                f"copied_at={dt.datetime.now().isoformat()}\n"
                f"files_copied={len(files)}\n",
                encoding="utf-8",
            )
        except Exception as exc:
            _warn(f"Windows mirror failed: {exc}")

    # Report
    rpt = rep_dir / f"{image_id}_solo_tile{args.tile_index:02d}_report.md"
    rpt.write_text(
        "\n".join(
            [
                f"# Solo NITF report — {image_id}",
                f"",
                f"- AOI: {args.aoi_name}",
                f"- Tile scheme: `{args.tile_scheme_shp.name}` feature #{args.tile_index}",
                f"- Source DEM: `{args.source_dem}`",
                f"- Corners source: {source}",
                f"- Sub16 dims: {sub_w} × {sub_h}",
                f"- Full-res dims: {full_w} × {full_h}",
                f"- Tile bbox (lon/lat): {tile_bbox}",
                f"- Clip bbox (lon/lat): {clip_bbox}",
                f"- Height range: {h_range}",
                f"- Output NITF: `{out_ntf}`",
                f"- Generated: {dt.datetime.now().isoformat()}",
                f"",
            ]
        ),
        encoding="utf-8",
    )

    _section("DONE")
    _ok(f"NITF: {out_ntf}")
    _ok(f"Report: {rpt}")
    print(f"Done. \033[1;32m✅ processed=1\033[0m \033[1;31m❌ failed=0\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
