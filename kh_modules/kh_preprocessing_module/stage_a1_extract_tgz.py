#!/usr/bin/env python3
"""
Extract KH raw image archives (.tgz/.tar.gz) into per-image folders.

Defaults:
  --tgz-dir  /home/developer/KH_Sat_Imgery_Processing/data/images/tgz
  --out-dir  /home/developer/KH_Sat_Imgery_Processing/data/images/extracted
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract KH raw image archives into per-image folders.")
    p.add_argument("--python-bin", default=sys.executable, help=argparse.SUPPRESS)
    p.add_argument(
        "--tgz-dir",
        default="/home/developer/KH_Sat_Imgery_Processing/data/images/tgz",
        help="Directory containing .tgz/.tar.gz archives",
    )
    p.add_argument(
        "--out-dir",
        default="/home/developer/KH_Sat_Imgery_Processing/data/images/extracted",
        help="Output root directory for extracted image folders",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip archive extraction when destination already has tif files (default: on)",
    )
    p.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Force re-extraction even if destination appears populated",
    )
    p.add_argument(
        "--only-images",
        nargs="+",
        default=None,
        help="Optional list of image IDs to extract (e.g. D3...F027 D3...A028)",
    )
    return p.parse_args(argv)


def image_id_from_archive(path: Path) -> str:
    name = path.name
    if name.endswith(".tar.gz"):
        return name[: -len(".tar.gz")]
    if name.endswith(".tgz"):
        return name[: -len(".tgz")]
    return path.stem


def _dest_has_tifs(dest: Path) -> bool:
    return dest.is_dir() and any(dest.rglob("*.tif"))


def _expected_tif_count(archive: Path) -> int:
    count = 0
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            if m.name.lower().endswith(".tif"):
                count += 1
    return count


def _actual_tif_count(dest: Path) -> int:
    if not dest.is_dir():
        return 0
    return sum(1 for _ in dest.rglob("*.tif"))


def _dest_has_complete_tifs(dest: Path, archive: Path) -> bool:
    expected = _expected_tif_count(archive)
    if expected <= 0:
        return _dest_has_tifs(dest)
    actual = _actual_tif_count(dest)
    return actual >= expected


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    tgz_dir = Path(args.tgz_dir)
    out_dir = Path(args.out_dir)

    tgz_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted(list(tgz_dir.glob("*.tgz")) + list(tgz_dir.glob("*.tar.gz")))
    if args.only_images:
        wanted = {s.strip() for s in args.only_images if s and s.strip()}
        archives = [a for a in archives if image_id_from_archive(a) in wanted]
        if not archives:
            print(
                f"No matching archives found in {tgz_dir} for requested images: "
                f"{', '.join(sorted(wanted))}",
                file=sys.stderr,
            )
            return 1
    if not archives:
        print(f"No .tgz/.tar.gz archives found in: {tgz_dir}")
        return 0

    print(f"Found {len(archives)} archive(s) in {tgz_dir}")
    print("Extracting...")

    extracted = 0
    skipped = 0

    bar = tqdm(archives, desc="Archives", unit="archive", dynamic_ncols=True) if tqdm else None
    iterable = bar if bar is not None else archives
    for arc in iterable:
        image_id = image_id_from_archive(arc)
        dest = out_dir / image_id
        dest.mkdir(parents=True, exist_ok=True)
        if bar is not None:
            bar.set_postfix_str(f"current={image_id}")

        if args.resume and _dest_has_complete_tifs(dest, arc):
            skipped += 1
            print(f"Skipped (resume): {arc.name} -> {dest} (complete extraction detected)")
            if bar is not None:
                bar.set_postfix_str(f"current={image_id} extracted={extracted} skipped={skipped}")
            continue
        if args.resume and _dest_has_tifs(dest):
            print(f"Resume detected partial extraction, re-extracting: {arc.name} -> {dest}")

        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(dest)

        print(f"Extracted: {arc.name} -> {dest}")
        extracted += 1
        if bar is not None:
            bar.set_postfix_str(f"current={image_id} extracted={extracted} skipped={skipped}")

    if bar is not None:
        bar.close()

    print(f"Done. Extracted={extracted}, skipped={skipped}. Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
