#!/usr/bin/env python3
"""
Build raw-image footprint shapefiles from metadata TXT files.

Input metadata format (one line per key/value):
  <key>\t<value>

Default input dir:
  data/metadata

Default output dir:
  data/metadata/raw_images_footprints
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from osgeo import ogr, osr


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

# Optional metadata keys to include as shapefile attributes.
OPTIONAL_ATTR_KEYS = {
    "acquisition date": "acq_date",
    "mission": "mission",
    "frame number": "frame_num",
    "image type": "img_type",
    "camera": "camera",
    "camera resolution": "cam_res",
    "film type": "film_type",
    "generation": "generation",
    "polarity": "polarity",
    "operations number": "ops_number",
    "center latitude dec": "center_lat",
    "center longitude dec": "center_lon",
}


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


def write_shapefile(
    out_path: Path,
    image_id: str,
    corners: List[Tuple[float, float]],
    attrs: Optional[Dict[str, str]] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if out_path.exists():
        drv.DeleteDataSource(str(out_path))

    ds = drv.CreateDataSource(str(out_path))
    if ds is None:
        raise RuntimeError(f"Failed creating datasource: {out_path}")

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    layer = ds.CreateLayer("raw_image_footprint", srs, ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("image_id", ogr.OFTString))

    # Add optional attribute fields.
    attr_field_names: List[str] = []
    if attrs:
        for field_name in attrs:
            # Shapefile field names limited to 10 chars — OGR truncates silently.
            fld = ogr.FieldDefn(field_name, ogr.OFTString)
            fld.SetWidth(80)
            layer.CreateField(fld)
            attr_field_names.append(field_name)

    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in corners:
        ring.AddPoint(lon, lat)
    ring.AddPoint(corners[0][0], corners[0][1])

    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)

    feat = ogr.Feature(layer.GetLayerDefn())
    feat.SetField("image_id", image_id)
    for field_name in attr_field_names:
        feat.SetField(field_name, attrs[field_name])
    feat.SetGeometry(poly)
    layer.CreateFeature(feat)

    feat = None
    ds = None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build raw-image footprint shapefiles from metadata TXT files.")
    parser.add_argument("--python-bin", default=sys.executable, help=argparse.SUPPRESS)
    parser.add_argument(
        "--metadata-dir",
        default="/home/developer/KH_Sat_Imgery_Processing/data/metadata",
        help="Directory containing metadata .txt files",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for shapefiles (default: <metadata-dir>/raw_images_footprints)",
    )
    parser.add_argument(
        "--only-images",
        nargs="+",
        default=None,
        help="Optional list of image IDs to process (e.g. D3...F027 D3...A028)",
    )
    args = parser.parse_args(argv)

    metadata_dir = Path(args.metadata_dir)
    if not metadata_dir.is_dir():
        print(f"ERROR: metadata dir does not exist: {metadata_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else metadata_dir / "raw_images_footprints"
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(metadata_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt metadata files found in: {metadata_dir}")
        return 0

    created = 0
    skipped = 0
    wanted = {s.strip() for s in (args.only_images or []) if s and s.strip()}
    matched: set[str] = set()
    for txt in txt_files:
        try:
            parsed = parse_metadata_txt(txt)
            req = extract_required(parsed, txt)
            image_id = req["entity_id"].strip()
            if wanted and image_id not in wanted:
                continue
            corners = [
                (to_float(req["nw_lon"], "nw_lon", txt), to_float(req["nw_lat"], "nw_lat", txt)),
                (to_float(req["ne_lon"], "ne_lon", txt), to_float(req["ne_lat"], "ne_lat", txt)),
                (to_float(req["se_lon"], "se_lon", txt), to_float(req["se_lat"], "se_lat", txt)),
                (to_float(req["sw_lon"], "sw_lon", txt), to_float(req["sw_lat"], "sw_lat", txt)),
            ]
            # Collect optional metadata attributes.
            opt_attrs: Dict[str, str] = {}
            for in_key, out_key in OPTIONAL_ATTR_KEYS.items():
                val = parsed.get(in_key)
                if val is not None:
                    opt_attrs[out_key] = val
            shp_path = out_dir / f"{image_id}.shp"
            write_shapefile(shp_path, image_id, corners, attrs=opt_attrs)
            print(f"OK: {txt.name} -> {shp_path}")
            created += 1
            matched.add(image_id)
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP: {txt.name}: {exc}")
            skipped += 1

    if wanted:
        missing = sorted(wanted - matched)
        if missing:
            print(
                f"WARN: requested image IDs not found in metadata: {', '.join(missing)}",
                file=sys.stderr,
            )
        if created == 0:
            print(
                "ERROR: no metadata footprints created for requested image IDs.",
                file=sys.stderr,
            )
            return 1

    print(f"Done. Created: {created}, Skipped: {skipped}, Output dir: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
