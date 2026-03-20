#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORTHOS_DIR = Path('/mnt/d/Work/KH9_BaseMaps_GR/Orthos')
DEFAULT_OUTPUT_DIR = Path('/mnt/d/Work/KH9_BaseMaps_GR/Deliverable_Tiles_LSO_Scheme')
DEFAULT_LSO_SCHEME = REPO_ROOT / 'data' / 'aux_files' / 'LSO_Tile_Scheme' / 'LSO_EGSA.shp'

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


def transform_geom(geom: ogr.Geometry, src_srs: osr.SpatialReference, dst_srs: osr.SpatialReference) -> ogr.Geometry:
    g = geom.Clone()
    ct = osr.CoordinateTransformation(src_srs, dst_srs)
    g.Transform(ct)
    return g


def collect_orthos(orthos_dir: Path, accepted_file: Optional[Path]) -> List[Path]:
    out: List[Path] = []
    seen = set()

    if accepted_file and accepted_file.is_file():
        for line in accepted_file.read_text(encoding='utf-8', errors='ignore').splitlines():
            p = Path(line.strip())
            if not p:
                continue
            rp = p.resolve()
            if rp.is_file() and rp not in seen:
                out.append(rp)
                seen.add(rp)

    if not out and orthos_dir.is_dir():
        exts = {'.tif', '.tiff', '.jp2', '.vrt'}
        for p in sorted(orthos_dir.rglob('*')):
            if p.is_file() and p.suffix.lower() in exts:
                rp = p.resolve()
                if rp not in seen:
                    out.append(rp)
                    seen.add(rp)

    return out


def open_layer(path: Path, layer_name: Optional[str]) -> Tuple[ogr.DataSource, ogr.Layer]:
    ds = ogr.Open(str(path), 0)
    if ds is None:
        raise RuntimeError(f'Failed to open vector: {path}')
    lyr = ds.GetLayerByName(layer_name) if layer_name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError(f'Failed to open layer from: {path}')
    return ds, lyr


def load_aoi_union_2100(aoi_path: Path, aoi_layer: Optional[str], target_srs: osr.SpatialReference) -> ogr.Geometry:
    ds, lyr = open_layer(aoi_path, aoi_layer)
    srs = lyr.GetSpatialRef()
    if srs is None:
        raise RuntimeError(f'AOI layer has no CRS: {aoi_path}')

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
        if not srs.IsSame(target_srs):
            gg = transform_geom(gg, srs, target_srs)
        g_union = gg if g_union is None else g_union.Union(gg)
        count += 1

    if g_union is None or g_union.IsEmpty():
        raise RuntimeError('AOI has no valid geometry after transformation.')

    _ok(f'Loaded AOI features: {count}')
    return g_union


def build_lso_cutline_gpkg(
    lso_path: Path,
    lso_layer: Optional[str],
    code_field: str,
    aoi_2100: ogr.Geometry,
    gpkg_path: Path,
    target_srs: osr.SpatialReference,
) -> int:
    ds, lyr = open_layer(lso_path, lso_layer)
    lso_srs = lyr.GetSpatialRef()
    if lso_srs is None:
        _warn('LSO scheme has unknown CRS. Assuming EPSG:2100 as requested.')
        lso_srs = target_srs
    if lyr.GetLayerDefn().GetFieldIndex(code_field) < 0:
        raise RuntimeError(f"LSO code field '{code_field}' not found in layer '{lyr.GetName()}'.")

    aoi_in_lso = aoi_2100 if lso_srs.IsSame(target_srs) else transform_geom(aoi_2100, target_srs, lso_srs)

    try:
        lyr.SetSpatialFilter(aoi_in_lso)
    except Exception:
        pass

    code_to_geom: Dict[str, ogr.Geometry] = {}

    for feat in lyr:
        raw_code = feat.GetField(code_field)
        if raw_code is None:
            continue
        code = str(raw_code).strip()
        if not code:
            continue
        g = feat.GetGeometryRef()
        if g is None or g.IsEmpty():
            continue

        gg = g.Clone()
        if not gg.IsValid():
            gg = gg.Buffer(0)
        if gg is None or gg.IsEmpty():
            continue

        if lso_srs.IsSame(target_srs):
            g_2100 = gg
        else:
            g_2100 = transform_geom(gg, lso_srs, target_srs)

        inter = g_2100.Intersection(aoi_2100)
        if inter is None or inter.IsEmpty() or inter.GetArea() <= 0:
            continue

        if code in code_to_geom:
            code_to_geom[code] = code_to_geom[code].Union(inter)
        else:
            code_to_geom[code] = inter

    if gpkg_path.exists():
        gpkg_path.unlink()
    drv = ogr.GetDriverByName('GPKG')
    if drv is None:
        raise RuntimeError('GPKG driver not available in GDAL/OGR.')

    out_ds = drv.CreateDataSource(str(gpkg_path))
    if out_ds is None:
        raise RuntimeError(f'Failed to create GPKG: {gpkg_path}')

    out_lyr = out_ds.CreateLayer('cutlines', srs=target_srs, geom_type=ogr.wkbMultiPolygon)
    fld = ogr.FieldDefn(code_field, ogr.OFTString)
    fld.SetWidth(64)
    out_lyr.CreateField(fld)

    for code, geom in sorted(code_to_geom.items()):
        if geom is None or geom.IsEmpty():
            continue
        g_out = geom.Clone()
        if g_out.GetGeometryType() == ogr.wkbPolygon:
            mp = ogr.Geometry(ogr.wkbMultiPolygon)
            mp.AddGeometry(g_out)
            g_out = mp

        f = ogr.Feature(out_lyr.GetLayerDefn())
        f.SetField(code_field, code)
        f.SetGeometry(g_out)
        out_lyr.CreateFeature(f)

    out_ds = None
    ds = None

    return len(code_to_geom)


def is_raster_empty(path: Path, sample_size: int = 512) -> bool:
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return True
    w, h = ds.RasterXSize, ds.RasterYSize
    if w <= 0 or h <= 0:
        return True

    out_w = min(sample_size, w)
    out_h = min(sample_size, h)
    tmp = gdal.Translate('', ds, format='MEM', width=out_w, height=out_h, resampleAlg='nearest')
    if tmp is None or tmp.RasterCount < 1:
        return True

    alpha = None
    for i in range(1, tmp.RasterCount + 1):
        b = tmp.GetRasterBand(i)
        if b.GetColorInterpretation() == gdal.GCI_AlphaBand:
            alpha = b
            break

    if alpha is not None:
        arr = alpha.ReadAsArray()
        return bool(np.count_nonzero(arr > 0) == 0)

    b1 = tmp.GetRasterBand(1)
    arr = b1.ReadAsArray()
    nd = b1.GetNoDataValue()
    if nd is None:
        return bool(np.count_nonzero(arr) == 0)
    return bool(np.count_nonzero(arr != nd) == 0)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Stage D2: Tile refined orthos to LSO scheme clipped by AOI.')
    ap.add_argument('--orthos-dir', default=str(DEFAULT_ORTHOS_DIR), help='Directory containing refined orthos.')
    ap.add_argument('--accepted-orthos-file', default=None, help='Optional D1 accepted orthos list file.')
    ap.add_argument('--aoi-path', required=True, help='AOI vector path used for clipping.')
    ap.add_argument('--aoi-layer', default=None, help='AOI layer name (optional).')
    ap.add_argument('--lso-scheme', default=str(DEFAULT_LSO_SCHEME), help='LSO scheme shapefile/gpkg path.')
    ap.add_argument('--lso-layer', default=None, help='LSO layer name (optional).')
    ap.add_argument('--tile-code-field', default='code', help='LSO field used for tile naming.')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUTPUT_DIR), help='Output dir for JP2 deliverables.')
    ap.add_argument('--work-dir', default=None, help='Optional work directory (defaults to out-dir/_work).')
    ap.add_argument('--target-epsg', type=int, default=2100, help='Target projected CRS EPSG.')
    ap.add_argument('--jp2-quality', type=int, default=25, help='JP2 quality (1-100).')
    ap.add_argument('--overwrite', action='store_true', help='Overwrite existing output tiles.')
    ap.add_argument('--dry-run', action='store_true', help='Print actions without writing outputs.')
    args = ap.parse_args(argv)

    orthos_dir = Path(args.orthos_dir).resolve()
    accepted_file = Path(args.accepted_orthos_file).resolve() if args.accepted_orthos_file else None
    aoi_path = Path(args.aoi_path).resolve()
    lso_path = Path(args.lso_scheme).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_dir / '_work')

    _section('Stage D2 - LSO Delivery Tiling')
    _ok(f'Orthos dir: {orthos_dir}')
    _ok(f'AOI: {aoi_path}')
    _ok(f'LSO scheme: {lso_path}')
    _ok(f'Output dir: {out_dir}')
    _ok(f'Target CRS: EPSG:{args.target_epsg}')

    if not aoi_path.is_file():
        _err(f'AOI does not exist: {aoi_path}')
        return 1
    if not lso_path.is_file():
        _err(f'LSO scheme does not exist: {lso_path}')
        return 1

    orthos = collect_orthos(orthos_dir, accepted_file)
    if not orthos:
        _err('No orthos found for D2 tiling.')
        return 1

    ensure_dir(out_dir)
    ensure_dir(work_dir)

    target_srs = srs_from_epsg(args.target_epsg)

    _step('Loading AOI and building clipped LSO cutlines')
    aoi_2100 = load_aoi_union_2100(aoi_path, args.aoi_layer, target_srs)

    cutline_gpkg = work_dir / 'lso_cutlines.gpkg'
    n_codes = build_lso_cutline_gpkg(
        lso_path=lso_path,
        lso_layer=args.lso_layer,
        code_field=args.tile_code_field,
        aoi_2100=aoi_2100,
        gpkg_path=cutline_gpkg,
        target_srs=target_srs,
    )
    if n_codes == 0:
        _warn('No LSO tiles intersect AOI. Nothing to export.')
        return 0
    _ok(f'LSO intersecting tile codes: {n_codes}')

    _step('Building ortho VRT mosaic')
    vrt_src = work_dir / 'orthos_src.vrt'
    vrt_2100 = work_dir / 'orthos_2100.vrt'

    if not args.dry_run:
        if vrt_src.exists():
            vrt_src.unlink()
        if vrt_2100.exists():
            vrt_2100.unlink()

        src_vrt_ds = gdal.BuildVRT(str(vrt_src), [str(p) for p in orthos])
        if src_vrt_ds is None:
            raise RuntimeError('Failed to build source orthos VRT.')
        src_vrt_ds = None

        warped_vrt_ds = gdal.Warp(
            str(vrt_2100),
            str(vrt_src),
            format='VRT',
            dstSRS=f'EPSG:{args.target_epsg}',
            resampleAlg='bilinear',
            multithread=True,
        )
        if warped_vrt_ds is None:
            raise RuntimeError('Failed to build EPSG:2100 warped VRT.')
        warped_vrt_ds = None

    _step('Exporting JP2 deliverable tiles')
    cut_ds = ogr.Open(str(cutline_gpkg), 0)
    if cut_ds is None:
        raise RuntimeError(f'Failed to open cutline gpkg: {cutline_gpkg}')
    cut_lyr = cut_ds.GetLayerByName('cutlines')
    if cut_lyr is None:
        raise RuntimeError('Cutline layer "cutlines" missing.')

    summary_rows: List[Dict[str, str]] = []
    count_ok = 0
    count_skip = 0

    for feat in cut_lyr:
        code = str(feat.GetField(args.tile_code_field)).strip()
        if not code:
            continue

        out_tile = out_dir / f'{code}_KH9.jp2'
        if out_tile.exists() and not args.overwrite:
            summary_rows.append({'code': code, 'status': 'SKIP', 'output': str(out_tile), 'message': 'exists'})
            count_skip += 1
            continue

        if args.dry_run:
            summary_rows.append({'code': code, 'status': 'DRYRUN', 'output': str(out_tile), 'message': 'not written'})
            continue

        where = f"{args.tile_code_field}='{code.replace("'", "''")}'"
        ds_out = gdal.Warp(
            str(out_tile),
            str(vrt_2100),
            format='JP2OpenJPEG',
            dstSRS=f'EPSG:{args.target_epsg}',
            cutlineDSName=str(cutline_gpkg),
            cutlineLayer='cutlines',
            cutlineWhere=where,
            cropToCutline=True,
            dstNodata=0,
            multithread=True,
            creationOptions=[
                f'QUALITY={args.jp2_quality}',
                'REVERSIBLE=NO',
                'PROGRESSION=LRCP',
            ],
        )
        if ds_out is None:
            summary_rows.append({'code': code, 'status': 'FAIL', 'output': str(out_tile), 'message': 'warp failed'})
            continue
        ds_out = None

        if is_raster_empty(out_tile):
            try:
                out_tile.unlink()
            except Exception:
                pass
            summary_rows.append({'code': code, 'status': 'SKIP', 'output': str(out_tile), 'message': 'empty after cutline'})
            count_skip += 1
            continue

        summary_rows.append({'code': code, 'status': 'OK', 'output': str(out_tile), 'message': ''})
        count_ok += 1

    summary_csv = out_dir / 'd2_lso_tiling_summary.csv'
    with summary_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['code', 'status', 'output', 'message'])
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    _section('Stage D2 Complete')
    _ok(f'Generated tiles: {count_ok}')
    _warn(f'Skipped tiles: {count_skip}')
    _ok(f'Summary CSV: {summary_csv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
