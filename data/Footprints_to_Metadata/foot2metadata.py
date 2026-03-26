#!/usr/bin/env python3
"""
Convert KH9 footprint attributes to metadata TXT files with the exact key layout
expected by the KH pipeline metadata parsers.

Default input : data/Footprints_to_Metadata/*.shp
Default output: data/aux_files/metadata/*.txt
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from osgeo import ogr


OUTPUT_KEYS_IN_ORDER: List[Tuple[str, str]] = [
    ("Entity ID", "entity_id"),
    ("Acquisition Date", "acquisition_date"),
    ("Mission", "mission"),
    ("Frame Number", "frame_number"),
    ("Image Type", "image_type"),
    ("Camera", "camera"),
    ("Camera Resolution", "camera_resolution"),
    ("Film Type", "film_type"),
    ("Generation", "generation"),
    ("Polarity", "polarity"),
    ("Operations Number", "operations_number"),
    ("Download Available", "download_available"),
    ("Center Latitude", "center_lat_dms"),
    ("Center Longitude", "center_lon_dms"),
    ("NW Corner Lat", "nw_lat_dms"),
    ("NW Corner Long", "nw_lon_dms"),
    ("NE Corner Lat", "ne_lat_dms"),
    ("NE Corner Long", "ne_lon_dms"),
    ("SE Corner Lat", "se_lat_dms"),
    ("SE Corner Long", "se_lon_dms"),
    ("SW Corner Lat", "sw_lat_dms"),
    ("SW Corner Long", "sw_lon_dms"),
    ("Center Latitude dec", "center_lat_dec"),
    ("Center Longitude dec", "center_lon_dec"),
    ("NW Corner Lat dec", "nw_lat_dec"),
    ("NW Corner Long dec", "nw_lon_dec"),
    ("NE Corner Lat dec", "ne_lat_dec"),
    ("NE Corner Long dec", "ne_lon_dec"),
    ("SE Corner Lat dec", "se_lat_dec"),
    ("SE Corner Long dec", "se_lon_dec"),
    ("SW Corner Lat dec", "sw_lat_dec"),
    ("SW Corner Long dec", "sw_lon_dec"),
]


SOURCE_ALIASES: Dict[str, List[str]] = {
    "entity_id": ["entity_id", "entityid"],
    "acquisition_date": ["acquisitio", "acquisition_date", "acquisitiondate"],
    "mission": ["mission"],
    "frame_number": ["frame_numb", "framenumber"],
    "image_type": ["image_type", "imagetype"],
    "camera": ["camera"],
    "camera_resolution": ["camera_res", "cameraresolution"],
    "film_type": ["film_type", "filmtype"],
    "generation": ["generation"],
    "polarity": ["polarity"],
    "operations_number": ["operations", "operationsnumber"],
    "download_available": ["download_a", "downloadavailable"],
    "center_lat_dms": ["center_lat", "centerlatitude"],
    "center_lon_dms": ["center_lon", "centerlongitude"],
    "nw_lat_dms": ["nw_corner", "nwcornerlat"],
    "nw_lon_dms": ["nw_corne_1", "nwcornerlong", "nwcornerlon"],
    "ne_lat_dms": ["ne_corner", "necornerlat"],
    "ne_lon_dms": ["ne_corne_1", "necornerlong", "necornerlon"],
    "se_lat_dms": ["se_corner", "secornerlat"],
    "se_lon_dms": ["se_corne_1", "secornerlong", "secornerlon"],
    "sw_lat_dms": ["sw_corner", "swcornerlat"],
    "sw_lon_dms": ["sw_corne_1", "swcornerlong", "swcornerlon"],
    "center_lat_dec": ["center_l_1", "centerlatdec"],
    "center_lon_dec": ["center_l_2", "centerlondec"],
    "nw_lat_dec": ["nw_corne_2", "nwcornerlatdec"],
    "nw_lon_dec": ["nw_corne_3", "nwcornerlongdec", "nwcornerlondec"],
    "ne_lat_dec": ["ne_corne_2", "necornerlatdec"],
    "ne_lon_dec": ["ne_corne_3", "necornerlongdec", "necornerlondec"],
    "se_lat_dec": ["se_corne_2", "secornerlatdec"],
    "se_lon_dec": ["se_corne_3", "secornerlongdec", "secornerlondec"],
    "sw_lat_dec": ["sw_corne_2", "swcornerlatdec"],
    "sw_lon_dec": ["sw_corne_3", "swcornerlongdec", "swcornerlondec"],
}


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def detect_newline_style(template_dir: Path) -> str:
    sample = next(iter(sorted(template_dir.glob("*.txt"))), None)
    if sample is None:
        return "\n"
    raw = sample.read_bytes()
    return "\r\n" if b"\r\n" in raw else "\n"


def normalize_value(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    s = html.unescape(s).replace("\xa0", " ")

    # Date normalization: YYYY-MM-DD -> YYYY/MM/DD
    m = re.fullmatch(r"(\d{4})[-/](\d{2})[-/](\d{2})", s)
    if m:
        return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"

    # Flatten integer-like floats (e.g., 366.0 -> 366)
    if re.fullmatch(r"[-+]?\d+\.0+", s):
        return s.split(".", 1)[0]

    return s


def build_feature_field_map(layer: ogr.Layer, feat: ogr.Feature) -> Dict[str, str]:
    out: Dict[str, str] = {}
    defn = layer.GetLayerDefn()
    for i in range(defn.GetFieldCount()):
        fld = defn.GetFieldDefn(i).GetNameRef()
        key = norm_name(fld)
        out[key] = normalize_value(feat.GetField(i))
    return out


def resolve_value(field_map: Dict[str, str], canonical: str) -> Optional[str]:
    aliases = SOURCE_ALIASES.get(canonical, [])
    for alias in aliases:
        v = field_map.get(norm_name(alias))
        if v is not None and v != "":
            return v
    return None


def convert_feature(layer: ogr.Layer, feat: ogr.Feature) -> Tuple[Optional[str], Dict[str, str], List[str]]:
    field_map = build_feature_field_map(layer, feat)
    converted: Dict[str, str] = {}
    missing: List[str] = []

    for _, canonical in OUTPUT_KEYS_IN_ORDER:
        v = resolve_value(field_map, canonical)
        if v is None:
            missing.append(canonical)
            converted[canonical] = ""
        else:
            converted[canonical] = v

    image_id = converted.get("entity_id", "").strip()
    if not image_id:
        image_id = None

    return image_id, converted, missing


def render_metadata_text(values: Dict[str, str], newline: str) -> str:
    lines = []
    for display_key, canonical in OUTPUT_KEYS_IN_ORDER:
        lines.append(f"{display_key}\t{values.get(canonical, '')}")
    return newline.join(lines) + newline


def process_shapefile(shp: Path, out_dir: Path, overwrite: bool, newline: str) -> Tuple[int, int, int, List[str]]:
    ds = ogr.Open(str(shp))
    if ds is None:
        return 0, 0, 1, [f"[ERROR] Cannot open shapefile: {shp}"]

    lyr = ds.GetLayer(0)
    if lyr is None:
        return 0, 0, 1, [f"[ERROR] No layer in shapefile: {shp}"]

    written = 0
    skipped = 0
    failed = 0
    logs: List[str] = []

    for feat in lyr:
        image_id, converted, missing = convert_feature(lyr, feat)
        fid = feat.GetFID()

        if image_id is None:
            failed += 1
            logs.append(f"[ERROR] {shp.name} FID={fid}: missing entity_id")
            continue

        if missing:
            failed += 1
            logs.append(f"[ERROR] {shp.name} {image_id}: missing required fields: {', '.join(missing)}")
            continue

        out_file = out_dir / f"{image_id}.txt"
        if out_file.exists() and not overwrite:
            skipped += 1
            logs.append(f"[SKIP] {out_file.name} exists (use --overwrite).")
            continue

        text = render_metadata_text(converted, newline)
        out_file.write_text(text, encoding="utf-8", newline="")
        written += 1

    return written, skipped, failed, logs


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_in = here
    default_out = (here / "Metadata").resolve()

    ap = argparse.ArgumentParser(
        description="Convert KH9 footprint attributes to metadata TXT files for KH pipeline parsing."
    )
    ap.add_argument("--input-dir", default=str(default_in), help="Directory with footprint shapefiles (*.shp).")
    ap.add_argument("--out-dir", default=str(default_out), help="Output metadata directory.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing metadata files.")
    return ap.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)
    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not input_dir.is_dir():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return 1

    shp_files = sorted(input_dir.glob("*.shp"))
    if not shp_files:
        print(f"[ERROR] No .shp files found in: {input_dir}")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    newline = detect_newline_style(out_dir)

    print("==========================")
    print("Footprints -> Metadata TXT")
    print("==========================")
    print(f"[OK] Input dir: {input_dir}")
    print(f"[OK] Output dir: {out_dir}")
    print(f"[OK] Shapefiles: {len(shp_files)}")
    print(f"[OK] Overwrite: {args.overwrite}")

    total_written = 0
    total_skipped = 0
    total_failed = 0

    for shp in shp_files:
        w, s, f, logs = process_shapefile(shp, out_dir, args.overwrite, newline)
        total_written += w
        total_skipped += s
        total_failed += f
        print(f"[STEP] {shp.name}: written={w}, skipped={s}, failed={f}")
        for line in logs:
            print(line)

    print("\n=======")
    print("Summary")
    print("=======")
    print(f"[OK] Written: {total_written}")
    print(f"[OK] Skipped: {total_skipped}")
    print(f"[OK] Failed:  {total_failed}")

    return 1 if total_failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
