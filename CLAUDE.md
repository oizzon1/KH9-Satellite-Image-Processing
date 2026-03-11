# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Snapshot (2026-02-20)

This repository processes declassified KH-9 Hexagon imagery into stereo-derived DEM/ortho outputs using ASP tools. The active workflow is hybrid Python + Bash and includes manual GIS georeferencing inputs.

- Primary preprocessing modules: `kh_modules/kh_preprocessing_module/`
- Primary stereo runner: `kh_modules/kh_processing_module/scripts/declass_kh9_workflow_NTUA.sh`
- Legacy scripts still present: `declass_stereo.sh`, `declass_stereo_NTUA.sh`
- No test suite or lint configuration is currently present.

## Environment Setup

Package manager: Conda. Environment name: `kh_processing_env`.

```bash
# First-time setup
bash env_preparation/setup_kh_env.sh --asp-tar /path/to/StereoPipeline-<version>-x86_64-Linux.tar.bz2

# Activate before running scripts
conda activate kh_processing_env

# Verify tools
bash env_preparation/check_env.sh
```

Required external tools include ASP and GDAL tooling (`stereo`, `parallel_stereo`, `bundle_adjust`, `cam_gen`, `point2dem`, `mapproject`, `image_mosaic`, `gdalwarp`, `gdal_translate`).

## Canonical Processing Commands

### Phase A: Preprocessing and georef refinement inputs

```bash
# 1) Extract raw .tgz archives
python kh_modules/kh_preprocessing_module/raw_images_extraction.py

# 2) Crop/rotate subsets
python kh_modules/kh_preprocessing_module/crop_rotate.py
python kh_modules/kh_preprocessing_module/crop_rotate.py --one-image D3C1213-200366F048

# 3) Build mosaics and sub16 products
python kh_modules/kh_preprocessing_module/mosaic_kh_images.py
python kh_modules/kh_preprocessing_module/mosaic_kh_images.py --one-image D3C1213-200366F048

# 4) Tile mosaics for manual ArcGIS/QGIS georeferencing
python kh_modules/kh_preprocessing_module/mosaic_tiling.py --one-image D3C1213-200366F048

# 5) After manual georef sidecars exist (.tfwx/.aux.xml), build refined corners
python kh_modules/kh_preprocessing_module/build_cam_init_inputs.py \
  --mode tiles \
  --one-image D3C1213-200366F048

# 6) Build pair-clipped DEM + cam_gen corner strings
python kh_modules/kh_preprocessing_module/build_dem_pair.py \
  --mosaic-dir-1 data/images/mosaics/D3C1213-200366F048 \
  --mosaic-dir-2 data/images/mosaics/D3C1213-200366A048 \
  --dem data/dem/GR_EUDEM_WGS84.tif
```

### Phase B: Stereo processing (ASP 3.6.0 KH-9 flow)

```bash
bash kh_modules/kh_processing_module/scripts/declass_kh9_workflow_NTUA.sh \
  data/images/mosaic_tiles/<IMG1>_tiles/initial_tiles_dir/<IMG1>_tile_<N>_sub16.tif \
  data/images/mosaic_tiles/<IMG2>_tiles/initial_tiles_dir/<IMG2>_tile_<N>_sub16.tif \
  data/dem/pairs_dem/<PAIR>/<IMG1>_tile_<N>_cam_gen_corners.txt \
  data/dem/pairs_dem/<PAIR>/<IMG2>_tile_<N>_cam_gen_corners.txt \
  kh_modules/kh_processing_module/files/KH9_cam_template_sub16.tsai \
  data/dem/GR_EUDEM_WGS84.tif \
  results_kh_derivatives/pairs/<PAIR>/KH9_ASP360 \
  EPSG:2100

# Corner files contain standard UL→UR→LR→LL geographic coordinates.
# A-camera tiles are georeferenced north-up — NO corner reversal needed.
# The opticalbar model handles A-camera scan direction via negative forward_tilt.
```

## Architecture

### Active module layout

- `kh_modules/kh_preprocessing_module/`: extraction, crop/rotate, mosaics, tiling, refined-corner build, pair DEM build
- `kh_modules/kh_processing_module/scripts/`: KH stereo workflows and wrappers
- `kh_modules/kh_processing_module/files/`: TSAI templates (`KH9_cam_template.tsai`, `KH9_cam_template_sub16.tsai`, `sample_sub16.tsai`)
- `kh_modules/kh_postprocessing_module/`: postprocessing scaffolding

### Data and output layout

- `data/images/tgz/` → raw archives
- `data/images/extracted/` → subset rasters
- `data/images/cropped_rotated/` → cleaned subset rasters
- `data/images/mosaics/` → per-image mosaics, sub16, footprints
- `data/images/mosaic_tiles/` → tile georef workspace (`initial_tiles_dir`, `georef_tiles`)
- `data/dem/` → source DEM + per-pair clipped DEM outputs
- `results_kh_derivatives/pairs/<pair_id>/` → workflow run products

## Naming Conventions

- Image ID: `D<scene><camera><frame>` (example: `D3C1213-200366F048`)
- Pair ID: `pair_<scene>_<cam1>_<cam2>` (example: `pair_D3C1213-200366_F048_A049`)
- Corner order for `cam_gen`: `UL UR LR LL` (lon/lat pairs)

## Current Known Issues (from `CLAUDE_PLAN.md`)

These are known gaps that should be treated as active risks until fixed in code:

1. `declass_kh9_workflow_NTUA.sh` Stage 1 still uses `tail -1` on corner files and may read a comment instead of lon/lat.
2. `build_cam_init_inputs.py` world-file parsing does not normalize European decimal commas.
3. `build_cam_init_inputs.py` `.aux.xml` parser is limited to namespaced `PolynomialXform` and does not handle ArcGIS XF chains.
4. `resolve_corners()` does not robustly discover tile-derived refined corners in `mosaic_tiles/*/georef_tiles/refined_footprint/`.
5. `run_stereo_with_fallback()` is defined but Stage 4 currently hardcodes `parallel_stereo` with `--alignment-method none`.
6. Stage 3 BA flags in `declass_kh9_workflow_NTUA.sh` — FIXED in v19+: now uses `--solve-intrinsics --intrinsics-to-float other_intrinsics --intrinsics-to-share none --inline-adjustments --ip-inlier-factor 1000 --heights-from-dem-uncertainty 10000`.
7. ~~`build_dem_pair.py` does not currently rotate A-camera corner ordering for `cam_gen` export.~~ — RESOLVED: A-camera tiles ARE georeferenced north-up (GT[5]<0). No corner rotation needed. The opticalbar model handles 180° rotation via negative forward_tilt. Standard UL→UR→LR→LL corner order applies to both F and A cameras.
8. Stage 2 mapproject failures are warnings only; Stage 3 does not assert required projected inputs exist before BA.
9. `sample_sub16.tsai` forward_tilt issue — FIXED: use `KH9_cam_template_sub16.tsai` (forward_tilt=0.17453300, speed=8000, MCF=1).
10. `_fix_tile_icc` in `declass_kh9_workflow_NTUA.sh` — FIXED in v19+: added pixel-space guard (`abs(m_gt[1]) > 1e-2` → skip ICC patch). Prevents incorrect ICC computation when mosaic sub16 lacks geographic geotransform.

## Agent Workflow Rules

**Default operating mode — investigate, report, ask before acting:**

1. Read and understand the relevant code before drawing any conclusions.
2. Report findings clearly: what the code does, what is wrong, and why.
3. Propose a specific fix with the exact location and change described.
4. Ask for permission before implementing.

This applies to all code changes, pipeline runs, and file modifications.

**Exception:** The user may explicitly grant freedom to act autonomously for a session or task. In that case, proceed without asking for approval at each step, but still report what was done and why.

**Do not:**
- Run experiments or write code speculatively to "see what happens"
- Apply fixes without first reporting findings and getting approval
- Chain multiple actions without checking in when encountering unexpected results

## Script Output Style Standard

All Python and Bash scripts in this project must follow the output style established in `build_cam_init_inputs.py`. This is the approved standard:

- Colored status prefixes: `✅` for success, `⚠️` for warnings, `❌` for errors
- Section headers with `===` or `────` dividers to separate images/stages
- Key parameters printed in a structured block at the start of each processing unit (image, stage, tile)
- Progress reported per item, not just at the end
- Final summary line: `Done. ✅ processed=N ❌ failed=N`
- No silent operations — every significant action is logged

New scripts and modifications to existing scripts must match this style.

## Agent Notes

- Prefer `declass_kh9_workflow_NTUA.sh` for new KH-9 pair runs.
- Treat `docs/PROJECT_STRUCTURE.md` as the canonical structure map after its update; older docs may still reference previous paths.
- Keep outputs and temporary files under `results_kh_derivatives/` and `data/` only.
- A-camera tiles are correctly oriented after `crop_rotate.py` — do NOT apply corner reordering for A camera in any context. The 180°-rotation is a raw film property, undone during preprocessing.



› See my codebase again. I want to restructure so I can work both with tiles and with mosaics. So design an orchestrator script, call it KH_pipeline.py
  For mosaic approach:
   - Crop_Rotate all initial subsets in an image dir.
   - create mosaics from croped rotated initial subsets along with their sub16 version
   - auto create pairs (write it in a pair_config file that i can manually edit if I have to), from images footprints, selecting the pairs with the highest
  overlap (this with an argument auto_pairing). Pairs should never be of the same orbital position (eg. A048-F048, cause baseline will be too small). If no arg
  search for the config file.If not found, error Define config file, or manual pass two images as pair (args --img1 --img2). Also I can manualy run pipeline
  for a given pair (args --img1 , --img2).
   - While run the pair, use sample tsai for sub 16 following the KH9 documentation proposal
   - If tfwx and aux.xml in footprint refinement dir, infere corners from there, if not use corners from initial image metadata or footprints (organize them in
  a new dir named aux_files under images, in metadata and initial_footprints dirs. Cam_Gen corners file should be outputed in the cam dir of each pairs run dir
  in results_kh_derivatives/results_ASP/pair_name dir/
   - Run ASP to compute refined cameras (add option to add GCP if available),
   - Make a easy to read report (.md) of BAs (1st and 2nd pass) with main info, like CONVERGENCE, Residuals etc.
   - From sub16 refined camera, infere full resolution mosaic camera
   - create nitf mosaic with rpc under results_kh_derivatives/results_NITF-RPC/