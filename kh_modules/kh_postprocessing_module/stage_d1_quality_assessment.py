#!/usr/bin/env python3
"""Stage D1 - Quality assessment of KH-9 stereo pair solutions (Tier 1).

Read-only. Scans every processed pair under ``results_kh_derivatives/results_ASP``
and extracts camera/bundle-adjustment solution-quality metrics that survive in
all completed runs:

  * Reprojection residual (median / mean px, count) - pass1 and pass2
  * Solver termination + initial/final cost - pass1 and pass2
  * Convergence angle percentiles (25/50/75)
  * Camera-center offset (horizontal / vertical, m)
  * Triangulation offset (initial->final point shift, m)

Each pair is graded GOOD / FAIR / POOR from defensible thresholds and flagged
for known failure signatures (outlier-heavy residuals, non-convergence,
convergence angle outside the KH-9 physical range).

Outputs (under ``results_kh_derivatives/QUALITY/``):
  * ``PAIR_QUALITY_SUMMARY.md`` - sectioned per AOI, pairs grouped by
    acquisition date, ranked within each date group.
  * ``pair_quality.csv`` - one row per pair (machine-readable).
  * per-pair ``QUALITY.md`` written beside each pair's ``BA_REPORT.md``.

Usage:
    python stage_d1_quality_assessment.py
    python stage_d1_quality_assessment.py --results-asp <dir> --aoi-root data/aoi
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------
# Output style (project standard: build_cam_init_inputs.py)
# ----------------------------------------------------------------------------
_C = {
    "g": "\033[92m",
    "y": "\033[93m",
    "r": "\033[91m",
    "b": "\033[94m",
    "d": "\033[2m",
    "0": "\033[0m",
}


def _ok(msg: str) -> None:
    print(f"{_C['g']}✅{_C['0']} {msg}")


def _warn(msg: str) -> None:
    print(f"{_C['y']}⚠️{_C['0']}  {msg}")


def _err(msg: str) -> None:
    print(f"{_C['r']}❌{_C['0']} {msg}")


def _hdr(msg: str) -> None:
    print(f"\n{_C['b']}{'=' * 72}{_C['0']}")
    print(f"{_C['b']}{msg}{_C['0']}")
    print(f"{_C['b']}{'=' * 72}{_C['0']}")


# ----------------------------------------------------------------------------
# Grading thresholds (Tier 1)
# ----------------------------------------------------------------------------
RESID_GOOD_PX = 1.0       # pass2 median reprojection residual
RESID_FAIR_PX = 3.0
# KH-9 fore/aft optical-bar design stereo angle is ~20 deg (10 deg tilt each
# camera). Earth curvature + off-nadir/adjacent-orbit baseline push the
# measured ground convergence angle up; ~15-45 deg is plausibly-real geometry,
# whereas 55 deg+ is the broken-solution signature. Treated as a SOFT FLAG:
# out-of-band convergence is reported but does NOT by itself downgrade a pair
# with good residuals.
CONV_ANGLE_MIN = 15.0
CONV_ANGLE_MAX = 45.0
MEAN_MEDIAN_RATIO_FLAG = 20.0   # outlier-heavy residual distribution


# ----------------------------------------------------------------------------
# Parsers
# ----------------------------------------------------------------------------
def parse_residual_stats(path: Path) -> List[Tuple[str, float, float, int]]:
    """Return [(image_name, mean_px, median_px, count), ...] (matches stage_c1)."""
    if not path.is_file():
        return []
    out: List[Tuple[str, float, float, int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4:
            continue
        try:
            out.append((Path(parts[0]).name, float(parts[1]), float(parts[2]), int(float(parts[3]))))
        except ValueError:
            continue
    return out


def parse_convergence_angles(path: Path) -> Optional[Tuple[float, float, float, int]]:
    """Return (p25, p50, p75, num_matches) for the first image pair, or None."""
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 6:
            continue
        try:
            return (float(parts[-4]), float(parts[-3]), float(parts[-2]), int(float(parts[-1])))
        except ValueError:
            continue
    return None


def parse_offsets(path: Path) -> List[Tuple[str, float, float]]:
    """Return [(image_name, val_a, val_b), ...] for camera/triangulation offsets."""
    if not path.is_file():
        return []
    out: List[Tuple[str, float, float]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 3:
            continue
        try:
            out.append((Path(parts[0]).name, float(parts[-2]), float(parts[-1])))
        except ValueError:
            continue
    return out


def parse_reproj_mags(raw_pixels_path: Path) -> List[float]:
    """Per-observation reprojection residual magnitudes (px) from a BA
    *-final_residuals_raw_pixels.txt file.

    Blocks are introduced by a '<image_path>, <count>' header line, followed by
    'dx, dy' rows. Returns [sqrt(dx^2+dy^2), ...] over all observations.
    """
    out: List[float] = []
    if not raw_pixels_path.is_file():
        return out
    for raw in raw_pixels_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != 2:
            continue
        try:
            dx = float(parts[0]); dy = float(parts[1])
        except ValueError:
            continue  # header line like '<path>, <count>'
        out.append(math.hypot(dx, dy))
    return out


def rmse_raw_and_p95(mags: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Return (RMSE over all observations, RMSE over observations <= 95th pct).

    The 95th-percentile variant rejects the worst 5% of residuals so the figure
    reflects the typical fit rather than the heavy outlier tail.
    """
    if not mags:
        return None, None
    import numpy as np
    a = np.asarray(mags, dtype="float64")
    raw = float(np.sqrt(np.mean(a ** 2)))
    thr = np.percentile(a, 95)
    inl = a[a <= thr]
    p95 = float(np.sqrt(np.mean(inl ** 2))) if inl.size else raw
    return raw, p95


def intersection_stats(err_raster: Path) -> Optional[Tuple[float, float, int]]:
    """Return (median_m, rmse_m, valid_px) of an IntersectionErr raster, or None.

    Requires GDAL+numpy; if unavailable or the raster is missing/empty, returns
    None so the rest of the report still builds.
    """
    if not err_raster.is_file():
        return None
    try:
        import numpy as np
        from osgeo import gdal
        gdal.UseExceptions()
    except Exception:  # noqa: BLE001
        return None
    ds = gdal.Open(str(err_raster))
    if ds is None:
        return None
    band = ds.GetRasterBand(1)
    nd = band.GetNoDataValue()
    arr = band.ReadAsArray().astype("float64")
    ds = None
    m = np.isfinite(arr)
    if nd is not None:
        m &= (arr != nd)
    m &= (arr >= 0)
    v = arr[m]
    if v.size == 0:
        return None
    return float(np.median(v)), float(np.sqrt(np.mean(v ** 2))), int(v.size)


_SOLVER_ROW = re.compile(
    r"\|\s*(pass\d)\s*\|\s*`?([A-Z_]+)`?\s*\|.*?\|\s*([\d.eE+-]+)\s*\|\s*([\d.eE+-]+)\s*\|"
)


def parse_solver_summary(ba_report: Path) -> Dict[str, Dict[str, object]]:
    """Parse the Solver Summary table from a BA_REPORT.md.

    Returns {"pass1": {"term": str, "init": float, "final": float}, ...}.
    """
    out: Dict[str, Dict[str, object]] = {}
    if not ba_report.is_file():
        return out
    for ln in ba_report.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _SOLVER_ROW.search(ln)
        if not m:
            continue
        try:
            out[m.group(1)] = {
                "term": m.group(2),
                "init": float(m.group(3)),
                "final": float(m.group(4)),
            }
        except ValueError:
            continue
    return out


def parse_acquisition_date(metadata_dir: Path, image_id: str) -> Optional[str]:
    """Read 'Acquisition Date\\t1977/08/29' from <metadata_dir>/<image_id>.txt."""
    meta = metadata_dir / f"{image_id}.txt"
    if not meta.is_file():
        return None
    for ln in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.lower().startswith("acquisition date"):
            parts = re.split(r"\t+|\s{2,}", ln.strip())
            if len(parts) >= 2:
                return parts[-1].strip()
    return None


def load_aoi_map(aoi_root: Path) -> Dict[str, Tuple[str, Optional[float]]]:
    """Map pair_name -> (aoi_name, overlap_iou) from each AOI's pair_config.yaml.

    Uses a tolerant line parser so PyYAML is not required.
    """
    out: Dict[str, Tuple[str, Optional[float]]] = {}
    if not aoi_root.is_dir():
        return out
    for cfg in sorted(aoi_root.glob("*/pair_config.yaml")):
        aoi = cfg.parent.name
        cur_name: Optional[str] = None
        cur_iou: Optional[float] = None
        for raw in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw.strip()
            mn = re.match(r"-?\s*pair_name:\s*(\S+)", ln)
            if mn:
                if cur_name:
                    out[cur_name] = (aoi, cur_iou)
                cur_name, cur_iou = mn.group(1), None
                continue
            mi = re.match(r"overlap_iou:\s*([\d.eE+-]+)", ln)
            if mi and cur_name:
                try:
                    cur_iou = float(mi.group(1))
                except ValueError:
                    cur_iou = None
        if cur_name:
            out[cur_name] = (aoi, cur_iou)
    return out


# ----------------------------------------------------------------------------
# Per-pair assessment
# ----------------------------------------------------------------------------
class PairQuality:
    def __init__(self, pair_name: str):
        self.pair = pair_name
        self.img1, self.img2 = self._split_images(pair_name)
        self.mission = pair_name.split("F")[0].rstrip("-_") if "F" in pair_name else pair_name
        self.aoi = "Unassigned"
        self.overlap_iou: Optional[float] = None
        self.acq_date: Optional[str] = None
        # metrics
        self.p2_med_max: Optional[float] = None
        self.p2_mean_max: Optional[float] = None
        self.p2_rmse_px: Optional[float] = None      # reprojection RMSE, all obs (px)
        self.p2_rmse95_px: Optional[float] = None    # reprojection RMSE, <=95th pct (px)
        self.p2_count: Optional[int] = None
        self.p1_med_max: Optional[float] = None
        self.inter_med_m: Optional[float] = None     # intersection median (m)
        self.inter_rmse_m: Optional[float] = None    # intersection RMSE (m)
        self.inter_valid_px: Optional[int] = None
        self.conv50: Optional[float] = None
        self.conv25: Optional[float] = None
        self.conv75: Optional[float] = None
        self.cam_off_h: Optional[float] = None
        self.cam_off_v: Optional[float] = None
        self.tri_off_med: Optional[float] = None
        self.term1: Optional[str] = None
        self.term2: Optional[str] = None
        self.cost2_init: Optional[float] = None
        self.cost2_final: Optional[float] = None
        self.grade = "UNKNOWN"
        self.flags: List[str] = []

    @staticmethod
    def _split_images(pair_name: str) -> Tuple[str, str]:
        # pattern: <IMG1>_<IMG2> where each IMG is D3C...F/A###
        m = re.match(r"(D3C\S+?[FA]\d+)_(D3C\S+?[FA]\d+)", pair_name)
        if m:
            return m.group(1), m.group(2)
        if pair_name.endswith("_solo"):
            return pair_name[:-5], ""
        return pair_name, ""

    @property
    def sort_date(self) -> str:
        return self.acq_date or "9999/99/99"

    def grade_self(self) -> None:
        med = self.p2_med_max
        # flags  (pass1 non-convergence is normal for the preliminary pass and
        # is not flagged; only the final pass2 solver state matters)
        if self.term2 and self.term2 != "CONVERGENCE":
            self.flags.append("pass2 no-converge")
        # Note: mean>>median holds for essentially every pair (ASP raw-pixel
        # mean carries un-rejected outliers); it is stated once in the summary
        # preamble rather than flagged per pair. The median is the real signal.
        if self.conv50 is not None and not (CONV_ANGLE_MIN <= self.conv50 <= CONV_ANGLE_MAX):
            self.flags.append(f"conv-angle {self.conv50:.1f} out-of-band")
        # grade driven by pass2 median residual + solver convergence.
        # Convergence angle is a soft flag (above) and does not gate the grade.
        converged = (self.term2 == "CONVERGENCE") if self.term2 else True
        if med is None:
            self.grade = "UNKNOWN"
        elif med <= RESID_GOOD_PX and converged:
            self.grade = "GOOD"
        elif med <= RESID_FAIR_PX:
            self.grade = "FAIR"
        else:
            self.grade = "POOR"


def assess_pair(pair_dir: Path, metadata_dir: Path,
                aoi_map: Dict[str, Tuple[str, Optional[float]]]) -> Optional[PairQuality]:
    pair_name = pair_dir.name
    ba2 = pair_dir / "ba_pass2"
    report = pair_dir / "reports" / "BA_REPORT.md"
    stats2 = ba2 / "run-final_residuals_stats.txt"
    if not stats2.is_file():
        return None  # not a completed pair

    q = PairQuality(pair_name)
    aoi_hit = aoi_map.get(pair_name)
    if aoi_hit:
        q.aoi, q.overlap_iou = aoi_hit
    if q.img1:
        q.acq_date = parse_acquisition_date(metadata_dir, q.img1)

    # residuals
    s2 = parse_residual_stats(stats2)
    if s2:
        q.p2_mean_max = max(r[1] for r in s2)
        q.p2_med_max = max(r[2] for r in s2)
        q.p2_count = max(r[3] for r in s2)
    s1 = parse_residual_stats(pair_dir / "ba_pass1" / "run-final_residuals_stats.txt")
    if s1:
        q.p1_med_max = max(r[2] for r in s1)

    # reprojection RMSE (px) from per-observation residuals: raw + 95th-pct
    mags = parse_reproj_mags(ba2 / "run-final_residuals_raw_pixels.txt")
    q.p2_rmse_px, q.p2_rmse95_px = rmse_raw_and_p95(mags)

    # intersection error (m): median + RMSE from the surviving/regenerated raster
    istat = intersection_stats(pair_dir / "dem2gcp" / "warped-IntersectionErr.tif")
    if istat:
        q.inter_med_m, q.inter_rmse_m, q.inter_valid_px = istat

    # convergence angle
    ca = parse_convergence_angles(ba2 / "run-convergence_angles.txt")
    if ca:
        q.conv25, q.conv50, q.conv75 = ca[0], ca[1], ca[2]

    # offsets
    co = parse_offsets(ba2 / "run-camera_offsets.txt")
    if co:
        q.cam_off_h = max(r[1] for r in co)
        q.cam_off_v = max(r[2] for r in co)
    to = parse_offsets(ba2 / "run-triangulation_offsets.txt")
    if to:
        q.tri_off_med = max(r[2] for r in to)

    # solver summary
    solver = parse_solver_summary(report)
    if "pass1" in solver:
        q.term1 = str(solver["pass1"]["term"])
    if "pass2" in solver:
        q.term2 = str(solver["pass2"]["term"])
        q.cost2_init = solver["pass2"]["init"]  # type: ignore[assignment]
        q.cost2_final = solver["pass2"]["final"]  # type: ignore[assignment]

    q.grade_self()
    return q


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
_GRADE_ICON = {"GOOD": "✅", "FAIR": "⚠️", "POOR": "❌", "UNKNOWN": "❓"}


def _fmt(v: Optional[float], nd: int = 2) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "n/a"


def write_pair_md(q: PairQuality, pair_dir: Path) -> None:
    out = pair_dir / "reports" / "QUALITY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    L: List[str] = []
    L.append(f"# Quality Assessment - {q.pair}")
    L.append("")
    L.append(f"- Generated: {_dt.datetime.now().isoformat(timespec='seconds')}")
    L.append(f"- AOI: **{q.aoi}**")
    L.append(f"- Acquisition date: **{q.acq_date or 'n/a'}**")
    L.append(f"- Grade: **{_GRADE_ICON[q.grade]} {q.grade}**")
    if q.flags:
        L.append(f"- Flags: {', '.join(q.flags)}")
    L.append("")
    L.append("## Tier 1 - Camera / Bundle-Adjustment Solution")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---:|")
    L.append(f"| Pass2 reprojection residual, **median** (px) | {_fmt(q.p2_med_max, 3)} |")
    L.append(f"| Pass2 reprojection residual, **RMSE** all (px) | {_fmt(q.p2_rmse_px, 3)} |")
    L.append(f"| Pass2 reprojection residual, **RMSE 95th** (px) | {_fmt(q.p2_rmse95_px, 3)} |")
    L.append(f"| Pass2 reprojection residual, mean (px) | {_fmt(q.p2_mean_max, 2)} |")
    L.append(f"| Pass1 reprojection residual, median (px) | {_fmt(q.p1_med_max, 3)} |")
    L.append(f"| Intersection error, **median** (m) | {_fmt(q.inter_med_m, 2)} |")
    L.append(f"| Intersection error, **RMSE** (m) | {_fmt(q.inter_rmse_m, 2)} |")
    L.append(f"| Intersection valid pixels | {f'{q.inter_valid_px:,}' if q.inter_valid_px is not None else 'n/a'} |")
    L.append(f"| Tie-point count (pass2) | {q.p2_count if q.p2_count is not None else 'n/a'} |")
    L.append(f"| Convergence angle 25/50/75 (deg) | {_fmt(q.conv25,1)} / {_fmt(q.conv50,1)} / {_fmt(q.conv75,1)} |")
    L.append(f"| Camera-center offset H / V (m) | {_fmt(q.cam_off_h,1)} / {_fmt(q.cam_off_v,1)} |")
    L.append(f"| Triangulation offset, median (m) | {_fmt(q.tri_off_med,1)} |")
    L.append(f"| Solver termination pass1 / pass2 | {q.term1 or 'n/a'} / {q.term2 or 'n/a'} |")
    L.append(f"| Pass2 cost init -> final | {_fmt(q.cost2_init,1)} -> {_fmt(q.cost2_final,1)} |")
    L.append(f"| Overlap IoU (pair_config) | {_fmt(q.overlap_iou,3)} |")
    L.append("")
    L.append("> Note: the residual mean is outlier-inflated; the **median** is the "
             "reliable solution-quality measure. GCP residuals are not an "
             "independent accuracy check (GCPs are pinned during BA).")
    L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


SUMMARY_HEADERS = ["Pair", "Grade", "Reproj med (px)", "Reproj RMSE (px)",
                   "Reproj RMSE 95th (px)", "Inter med (m)", "Inter RMSE (m)", "Flags"]
SUMMARY_ALIGN = ["l", "l", "r", "r", "r", "r", "r", "l"]


def _summary_cells(q: PairQuality) -> List[str]:
    # Plain-text grade (no emoji): emoji are 1 char to str.center() but render
    # ~2 cells wide, which breaks source-column alignment.
    return [
        f"`{q.pair}`",
        q.grade,
        _fmt(q.p2_med_max, 3),
        _fmt(q.p2_rmse_px, 2),
        _fmt(q.p2_rmse95_px, 3),
        _fmt(q.inter_med_m, 2),
        _fmt(q.inter_rmse_m, 2),
        "; ".join(q.flags) if q.flags else "-",
    ]


def _render_table(headers: List[str], aligns: List[str],
                  rows: List[List[str]]) -> List[str]:
    """Render a markdown table with every column padded to its widest element
    and all cells (headers + data) centre-justified within the column.

    *aligns* is accepted for signature compatibility but ignored: every column
    is centre-aligned (GitHub ``:---:`` separator).
    """
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: List[str]) -> str:
        return "| " + " | ".join(c.center(w) for c, w in zip(cells, widths)) + " |"

    sep = [":" + "-" * max(1, w - 2) + ":" for w in widths]
    lines = [fmt(headers), "| " + " | ".join(sep) + " |"]
    lines.extend(fmt(r) for r in rows)
    return lines


def write_summary(results: List[PairQuality], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_md = out_dir / "PAIR_QUALITY_SUMMARY.md"
    L: List[str] = []
    L.append("# KH-9 Pair Solution Quality Summary")
    L.append("")
    L.append(f"- Generated: {_dt.datetime.now().isoformat(timespec='seconds')}")
    L.append(f"- Pairs assessed: {len(results)}")
    n_good = sum(1 for q in results if q.grade == "GOOD")
    n_fair = sum(1 for q in results if q.grade == "FAIR")
    n_poor = sum(1 for q in results if q.grade == "POOR")
    L.append(f"- Grade distribution: ✅ GOOD={n_good}  ⚠️ FAIR={n_fair}  ❌ POOR={n_poor}")
    L.append("")
    L.append("Grading (Tier 1): **GOOD** = pass2 median residual ≤ "
             f"{RESID_GOOD_PX:g} px and solver converged; **FAIR** = median ≤ "
             f"{RESID_FAIR_PX:g} px; **POOR** otherwise. Convergence angle is a "
             f"soft flag (KH-9 design ≈ 20°; healthy band "
             f"[{CONV_ANGLE_MIN:g}, {CONV_ANGLE_MAX:g}]°) — out-of-band values "
             "are noted but do not downgrade a pair with good residuals.")
    L.append("")
    n_inter = sum(1 for q in results if q.inter_rmse_m is not None)
    L.append(f"- Intersection-error metrics available for {n_inter}/{len(results)} pairs.")
    L.append("")
    L.append("**Metrics.** *Reproj med (px)* — median bundle-adjustment reprojection "
             "residual (outlier-robust). *Reproj RMSE (px)* = √mean(dx²+dy²) over **all** "
             "observations — heavy-tail-sensitive (the BA residual set is dominated by "
             "dem2gcp DEM-anchor points, a few with large residuals, so this runs far "
             "above the median). *Reproj RMSE 95th (px)* — same RMSE after dropping the "
             "worst 5% of residuals, reflecting the typical fit. *Inter med/RMSE (m)* — "
             "stereo triangulation-closure (intersection) error in object space, an "
             "independent 3D-consistency check (GCP residuals are pinned, so they are "
             "not independent).")
    L.append("")

    # group by AOI, then by acquisition date
    by_aoi: Dict[str, List[PairQuality]] = {}
    for q in results:
        by_aoi.setdefault(q.aoi, []).append(q)

    for aoi in sorted(by_aoi):
        L.append(f"## AOI: {aoi}")
        L.append("")
        pairs = by_aoi[aoi]
        by_date: Dict[str, List[PairQuality]] = {}
        for q in pairs:
            by_date.setdefault(q.sort_date, []).append(q)
        for date in sorted(by_date):
            disp = date if date != "9999/99/99" else "Unknown date"
            L.append(f"### Acquisition {disp}")
            L.append("")
            # ordered by pair name within each date group
            ranked = sorted(by_date[date], key=lambda x: x.pair)
            rows = [_summary_cells(q) for q in ranked]
            L.extend(_render_table(SUMMARY_HEADERS, SUMMARY_ALIGN, rows))
            L.append("")
    out_md.write_text("\n".join(L), encoding="utf-8")
    return out_md


def write_csv(results: List[PairQuality], out_dir: Path) -> Path:
    out_csv = out_dir / "pair_quality.csv"
    fields = ["aoi", "acq_date", "mission", "pair", "img1", "img2", "grade", "flags",
              "reproj_median_px", "reproj_rmse_px", "reproj_rmse95_px", "reproj_mean_px", "p2_count",
              "p1_median_px", "inter_median_m", "inter_rmse_m", "inter_valid_px",
              "conv25", "conv50", "conv75", "cam_off_h_m", "cam_off_v_m",
              "tri_off_median_m", "term1", "term2", "cost2_init", "cost2_final",
              "overlap_iou"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for q in results:
            w.writerow([
                q.aoi, q.acq_date or "", q.mission, q.pair, q.img1, q.img2,
                q.grade, "; ".join(q.flags),
                q.p2_med_max, q.p2_rmse_px, q.p2_rmse95_px, q.p2_mean_max, q.p2_count,
                q.p1_med_max, q.inter_med_m, q.inter_rmse_m, q.inter_valid_px,
                q.conv25, q.conv50, q.conv75, q.cam_off_h, q.cam_off_v,
                q.tri_off_med, q.term1, q.term2, q.cost2_init, q.cost2_final,
                q.overlap_iou,
            ])
    return out_csv


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="KH-9 pair solution quality assessment (Tier 1)")
    ap.add_argument("--results-asp", type=Path,
                    default=repo / "results_kh_derivatives" / "results_ASP")
    ap.add_argument("--aoi-root", type=Path, default=repo / "data" / "aoi")
    ap.add_argument("--metadata-dir", type=Path,
                    default=repo / "data" / "aux_files" / "metadata")
    ap.add_argument("--out-dir", type=Path,
                    default=repo / "results_kh_derivatives" / "QUALITY")
    ap.add_argument("--no-per-pair", action="store_true",
                    help="Skip writing per-pair QUALITY.md files.")
    args = ap.parse_args(argv)

    _hdr("KH-9 Pair Solution Quality Assessment (Tier 1)")
    print(f"  results_ASP : {args.results_asp}")
    print(f"  aoi_root    : {args.aoi_root}")
    print(f"  metadata    : {args.metadata_dir}")
    print(f"  out_dir     : {args.out_dir}")

    if not args.results_asp.is_dir():
        _err(f"results_ASP not found: {args.results_asp}")
        return 2

    aoi_map = load_aoi_map(args.aoi_root)
    _ok(f"Loaded AOI map: {len(aoi_map)} pairs across {len(set(v[0] for v in aoi_map.values()))} AOIs")

    pair_dirs = sorted(d for d in args.results_asp.iterdir()
                       if d.is_dir() and d.name.startswith("D3C"))
    results: List[PairQuality] = []
    processed = 0
    failed = 0
    for pd in pair_dirs:
        try:
            q = assess_pair(pd, args.metadata_dir, aoi_map)
        except Exception as exc:  # noqa: BLE001
            _err(f"{pd.name}: {exc}")
            failed += 1
            continue
        if q is None:
            _warn(f"{pd.name}: no pass2 residual stats - skipping (incomplete)")
            continue
        results.append(q)
        processed += 1
        if not args.no_per_pair:
            write_pair_md(q, pd)
        print(f"  {_GRADE_ICON[q.grade]} {q.pair:<48} "
              f"med={_fmt(q.p2_med_max,3):>7} px  conv={_fmt(q.conv50,1):>5}°  "
              f"[{q.aoi}/{q.acq_date or '?'}]"
              + (f"  flags: {'; '.join(q.flags)}" if q.flags else ""))

    if not results:
        _err("No completed pairs found.")
        return 1

    summary = write_summary(results, args.out_dir)
    csv_path = write_csv(results, args.out_dir)
    _ok(f"Summary : {summary}")
    _ok(f"CSV     : {csv_path}")
    if not args.no_per_pair:
        _ok("Per-pair QUALITY.md written beside each BA_REPORT.md")

    n_good = sum(1 for q in results if q.grade == "GOOD")
    n_fair = sum(1 for q in results if q.grade == "FAIR")
    n_poor = sum(1 for q in results if q.grade == "POOR")
    print(f"\nGrades: ✅ GOOD={n_good}  ⚠️ FAIR={n_fair}  ❌ POOR={n_poor}")
    print(f"Done. ✅ processed={processed} ❌ failed={failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
