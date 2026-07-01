#!/usr/bin/env python3
"""Regenerate stereo intersection-error rasters for pairs whose point clouds
were cleaned, so a metre-space 3D-consistency RMSE can be computed for all
completed pairs.

Faithfully reproduces the original dem2gcp triangulation of the *existing*
solution:
  * inputs : val2/<img>.map_pass2.tif  (pass2 mapprojected sub16 images)
             cameras/<img>_sub16_refined_pass2.tsai  (the refined cameras)
             dem/ref_blur.tif  (recreated from ref_utm if missing)
  * stereo : parallel_stereo --stereo-algorithm asp_mgm --subpixel-mode 9
  * grid   : point2dem --t_srs EPSG:2100 --tr 12 --errorimage

It only READS the refined cameras/images; the solution (cameras/, ba_pass2/,
NITF-RPC) is never modified. Output goes to the (empty) dem2gcp/ scratch.

Crash-safe & resumable:
  * Per-pair sentinel = dem2gcp/warped-IntersectionErr.tif. Pairs that already
    have it are skipped, so re-running continues from the first incomplete pair.
  * parallel_stereo is itself stage-resumable within a pair.
  * Designed to be launched detached (setsid/nohup); progress is appended to a
    log file and flushed per line.

Usage:
    python intersection_rerun.py [--results-asp DIR] [--tr 12] [--epsg EPSG:2100]
                                 [--keep-scratch] [--dry-run]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from osgeo import gdal

gdal.UseExceptions()

LOG_FH = None  # set in main


def log(msg: str) -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if LOG_FH is not None:
        LOG_FH.write(line + "\n")
        LOG_FH.flush()


def run(cmd: List[str], dry: bool) -> int:
    log("  $ " + " ".join(cmd))
    if dry:
        return 0
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
    if p.returncode != 0:
        # surface the tail of the tool output for diagnosis
        tail = "\n".join(p.stdout.splitlines()[-15:])
        log(f"  ! exit={p.returncode}\n{tail}")
    return p.returncode


def pair_images(pair_dir: Path) -> Optional[Tuple[str, str]]:
    """Return (img1, img2) in the original stereo order (F first, A second),
    taken from the pair-directory name <IMG1>_<IMG2>, and verify both refined
    pass2 cameras exist."""
    import re
    m = re.match(r"(D3C\S+?[FA]\d+)_(D3C\S+?[FA]\d+)$", pair_dir.name)
    if not m:
        return None
    i1, i2 = m.group(1), m.group(2)
    for i in (i1, i2):
        if not (pair_dir / "cameras" / f"{i}_sub16_refined_pass2.tsai").is_file():
            return None
    return i1, i2


def ensure_ref_blur(pair_dir: Path, dry: bool) -> Optional[Path]:
    """Recreate dem/ref_blur.tif from ref_utm.tif (gdalwarp coarsen) if absent.

    Mirrors prep_pair_dem(): coarse = ceil(|pixel_size|) of ref_utm.
    """
    dem_dir = pair_dir / "dem"
    ref_utm = dem_dir / "ref_utm.tif"
    ref_blur = dem_dir / "ref_blur.tif"
    if ref_blur.is_file():
        return ref_blur
    if not ref_utm.is_file():
        log(f"  ! missing {ref_utm} — cannot rebuild ref_blur")
        return None
    ds = gdal.Open(str(ref_utm))
    gt = ds.GetGeoTransform()
    ds = None
    coarse = int(math.ceil(abs(gt[1]))) if abs(gt[1]) > 0 else 30
    rc = run(["gdalwarp", "-overwrite", "-tr", str(coarse), str(coarse),
              "-r", "bilinear", str(ref_utm), str(ref_blur)], dry)
    return ref_blur if (dry or (rc == 0 and ref_blur.is_file())) else None


def process_pair(pair_dir: Path, tr: float, epsg: str,
                 keep_scratch: bool, dry: bool) -> str:
    """Returns one of: 'done', 'skip', 'fail'."""
    sentinel = pair_dir / "dem2gcp" / "warped-IntersectionErr.tif"
    if sentinel.is_file():
        return "skip"

    ids = pair_images(pair_dir)
    if ids is None:
        log(f"  ! {pair_dir.name}: no pair of refined_pass2 cameras")
        return "fail"
    i1, i2 = ids
    val2 = pair_dir / "val2"
    map1 = val2 / f"{i1}.map_pass2.tif"
    map2 = val2 / f"{i2}.map_pass2.tif"
    cam1 = pair_dir / "cameras" / f"{i1}_sub16_refined_pass2.tsai"
    cam2 = pair_dir / "cameras" / f"{i2}_sub16_refined_pass2.tsai"
    for f in (map1, map2, cam1, cam2):
        if not f.is_file():
            log(f"  ! {pair_dir.name}: missing input {f.name}")
            return "fail"

    ref_blur = ensure_ref_blur(pair_dir, dry)
    if ref_blur is None:
        return "fail"

    stereo_dir = pair_dir / "stereo_pass2"
    stereo_prefix = stereo_dir / "run"
    pc = Path(f"{stereo_prefix}-PC.tif")
    dem2gcp = pair_dir / "dem2gcp"
    dem2gcp.mkdir(parents=True, exist_ok=True)
    stereo_dir.mkdir(parents=True, exist_ok=True)

    # parallel_stereo (asp_mgm, subpixel 9) — reproduces the solution's PC.
    # --num-matches-from-disparity omitted: only the point cloud is needed.
    if not (pc.is_file()):
        rc = run([
            "parallel_stereo",
            "--stereo-algorithm", "asp_mgm",
            "--subpixel-mode", "9",
            str(map1), str(map2),
            str(cam1), str(cam2),
            str(stereo_prefix),
            str(ref_blur),
        ], dry)
        if rc != 0 and not dry:
            return "fail"
    else:
        log("  resume: reuse existing run-PC.tif")

    # point2dem --errorimage → dem2gcp/warped-IntersectionErr.tif
    rc = run([
        "point2dem",
        "--t_srs", epsg,
        "--tr", str(tr),
        "--errorimage",
        "-o", str(dem2gcp / "warped"),
        str(pc),
    ], dry)
    if rc != 0 and not dry:
        return "fail"
    if not dry and not sentinel.is_file():
        log(f"  ! {pair_dir.name}: point2dem ran but {sentinel.name} absent")
        return "fail"

    # reclaim disk: drop the bulky stereo scratch now that the raster exists
    if not keep_scratch and not dry:
        shutil.rmtree(stereo_dir, ignore_errors=True)
    return "done"


def main(argv: Optional[List[str]] = None) -> int:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-asp", type=Path,
                    default=repo / "results_kh_derivatives" / "results_ASP")
    ap.add_argument("--log", type=Path,
                    default=repo / "results_kh_derivatives" / "QUALITY" / "intersection_rerun.log")
    ap.add_argument("--tr", type=float, default=12.0)
    ap.add_argument("--epsg", default="EPSG:2100")
    ap.add_argument("--keep-scratch", action="store_true",
                    help="Keep stereo_pass2/ scratch instead of deleting after success.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process at most N pairs this run (0 = all). For validation.")
    args = ap.parse_args(argv)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    global LOG_FH
    LOG_FH = open(args.log, "a", encoding="utf-8")

    log("=" * 64)
    log(f"Intersection-error rerun START  (tr={args.tr} {args.epsg} "
        f"dry_run={args.dry_run})")

    # completed pairs (have BA pass2 residuals) lacking the intersection raster
    todo: List[Path] = []
    done_already = 0
    for d in sorted(args.results_asp.glob("D3C*_D3C*")):
        if not (d / "ba_pass2" / "run-final_residuals_pointmap.csv").is_file():
            continue
        if (d / "dem2gcp" / "warped-IntersectionErr.tif").is_file():
            done_already += 1
            continue
        todo.append(d)
    log(f"Pairs already with intersection raster: {done_already}")
    log(f"Pairs to (re)compute: {len(todo)}")
    if args.limit and len(todo) > args.limit:
        todo = todo[:args.limit]
        log(f"--limit {args.limit}: processing first {len(todo)} this run")

    n_done = n_skip = n_fail = 0
    for i, d in enumerate(todo, 1):
        log(f"[{i}/{len(todo)}] {d.name}")
        try:
            r = process_pair(d, args.tr, args.epsg, args.keep_scratch, args.dry_run)
        except Exception as exc:  # noqa: BLE001
            log(f"  ! exception: {exc}")
            r = "fail"
        if r == "done":
            n_done += 1
            log(f"  ✅ {d.name} → warped-IntersectionErr.tif")
        elif r == "skip":
            n_skip += 1
        else:
            n_fail += 1
            log(f"  ❌ {d.name} failed")

    log(f"Intersection-error rerun END. ✅ done={n_done} skip={n_skip} ❌ fail={n_fail}")
    log("=" * 64)
    LOG_FH.close()
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
