#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from datetime import datetime


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def copy_glob(src: Path, dst: Path, patterns: list[str]) -> int:
    ensure_dir(dst)
    count = 0
    for pat in patterns:
        for f in sorted(src.glob(pat)):
            if f.is_file():
                target = dst / f.name
                if f.resolve() == target.resolve():
                    continue
                shutil.copy2(f, target)
                count += 1
    return count


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage A5: Sync aux files")
    ap.add_argument("--metadata-src", required=True)
    ap.add_argument("--metadata-dst", required=True)
    ap.add_argument("--footprints-src", required=True)
    ap.add_argument("--footprints-dst", required=True)
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    meta_src = Path(args.metadata_src).resolve()
    meta_dst = Path(args.metadata_dst).resolve()
    fp_src = Path(args.footprints_src).resolve()
    fp_dst = Path(args.footprints_dst).resolve()

    if not meta_src.is_dir():
        raise RuntimeError(f"Metadata source dir not found: {meta_src}")
    if not fp_src.is_dir():
        raise RuntimeError(f"Footprint source dir not found: {fp_src}")

    m_count = copy_glob(meta_src, meta_dst, ["*.txt"])
    fp_count = copy_glob(fp_src, fp_dst, ["*.shp", "*.shx", "*.dbf", "*.prj", "*.cpg", "*.qpj"])

    print(f"[{ts()}] OK metadata synced: {m_count} file(s) -> {meta_dst}")
    print(f"[{ts()}] OK footprints synced: {fp_count} file(s) -> {fp_dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
