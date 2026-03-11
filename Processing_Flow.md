# Processing Flow

This document summarizes the current stage-based flow orchestrated by `KH_pipeline.py`.

## Orchestrator
- `KH_pipeline.py` is now an orchestrator only.
- It calls dedicated stage scripts under:
- `kh_modules/kh_preprocessing_module`
- `kh_modules/kh_processing_module`
- `kh_modules/kh_postprocessing_module`

## Scope and Modes
- Primary mode: `--mode mosaic`
- Placeholder mode: `--mode tile` (not implemented yet)
- `--mode both` currently behaves as mosaic flow plus tile placeholder note

## Stage Scripts

### Preprocessing (`kh_modules/kh_preprocessing_module`)
- `stage_a1_extract_tgz.py`
- `stage_a2_build_metadata_footprints.py`
- `stage_a3_crop_rotate.py`
- `stage_a4_build_mosaics.py`
- `stage_a5_sync_aux.py`
- `stage_a6_build_dem_pair.py` (pair DEM clipping utility invoked by Stage B2)

### Processing (`kh_modules/kh_processing_module`)
- `stage_b1_pair_selection.py`
- `stage_b2_pair_refinement.py`

### Postprocessing (`kh_modules/kh_postprocessing_module`)
- `stage_c1_rpc_generation.py`
- `stage_c2_rpc_refinement.py` (NITF RPC refinement / in-place RPC update)

## High-Level Pipeline (Mosaic Mode)

### Stage B1 - Pair Selection
- Pairing selection order:
1. If `pair_config.yaml` exists, use enabled pairs from that config.
2. If config is missing, fallback to automatic overlap-based pairing.
- Rejects same-frame pairs (for example `A048` with `F048`).
- Writes selected pairs to a JSON handoff file under:
- `results_kh_derivatives/results_ASP/_pipeline_logs/`

### Stage B2 - Per-Pair Camera Refinement Pipeline
For each selected pair:
1. Build pair DEM (`build_dem_pair.py`) from pair footprint overlap.
2. Prepare DEM products (`ref_ellipsoid`, `ref_utm`, `ref_blur`).
3. Resolve initial corner coordinates (refinement georef/metadata/footprint fallback).
4. Run `cam_gen` for sub16 initial cameras.
5. `mapproject` validation pass 0 (`val0`).
6. Discover and optionally include GCP files.
7. Run BA pass 1 (`ba_pass1`) to refine cameras.
8. `mapproject` validation pass 1 (`val1`).
9. Run BA pass 2 (`ba_pass2`) with intrinsics refinement.
10. `mapproject` validation pass 2 (`val2`).
11. Write BA summary report `reports/BA_REPORT.md`.
12. Infer full-resolution mosaic cameras from refined sub16 cameras.
13. Stop before RPC stage (processing scope).

### Stage C1 - NITF RPC Generation
For each image in the pair:
- Checks whether mosaic dimensions are safe for RPC00B/NITF packaging.
- Branches automatically:
  - If dimensions are valid: generate one full-mosaic NITF with embedded RPC00B.
  - If too large: auto-compute minimum X-tiles and switch to tiled RPC export.
- User override:
  - `--tile` -> force tiling with auto tile count.
  - `--tile N` -> force exactly `N` tiles (validated against RPC00B limits).

### Stage C2 - Mosaic Tiling + Tile RPC (when selected)
- Tiles each full mosaic in X direction with fixed 5% overlap.
- Infers per-tile cameras from the refined full mosaic camera.
- Runs RPC generation per tile and exports per-tile NITF RPC outputs.
- Tile naming pattern:
  - `<mosaic_name>_tile1`, `<mosaic_name>_tile2`, ...
- Writes one footprint shapefile (EPSG:4326) per RPC image.

## Logging, Resume, and Timing
- Orchestrator prints per-stage command execution and timing summary.
- Stage scripts write detailed logs under:
- `results_kh_derivatives/results_ASP/_pipeline_logs/<timestamp>/`
- `--resume` remains default behavior.
- `--no-resume` forces recomputation.

## Main Output Roots
- ASP refinement outputs:
  - `results_kh_derivatives/results_ASP/<pair_name>/`
- NITF/RPC outputs:
  - `results_kh_derivatives/results_NITF-RPC/<pair_name>/`
- Key subfolders for RPC outputs:
  - `mosaic/` (full mosaic RPC NITFs when valid)
  - `NITF_Images/<image_id>/` (tile RPC NITFs)
  - `NITF_footprints/` (per-RPC-image footprint shapefiles)
  - `tmp_rpc/` (intermediate RPC products)
