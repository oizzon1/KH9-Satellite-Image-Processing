# GEMINI.md

This document provides a current, code-based snapshot of the KH-9 Hexagon satellite imagery processing pipeline. It supersedes older documentation and reflects the actual implemented behavior as discovered in the codebase.

## Project Overview

This repository provides an end-to-end automated pipeline to process declassified KH-9 Hexagon film strips into orthorectified geospatial products (NITF + RPCs) using the Ames Stereo Pipeline (ASP) and GDAL, orchestrated by the `KH_pipeline.py` script. For a comprehensive guide to the workflow, including all modes, steps, and expected outputs, please refer to [KH_PROCESSING_PIPELINE.md](KH_PROCESSING_PIPELINE.md).

## Pipeline Architecture

The pipeline is organized into modules with sequential stages:

### Preprocessing (`kh_modules/kh_preprocessing_module`)
*   **Stage A1 (`stage_a1_extract_tgz.py`)**: Extracts raw `.tgz` and `.tar.gz` image archives into working directories.
*   **Stage A2 (`stage_a2_build_metadata_footprints.py`)**: Parses raw `txt` metadata to construct initial footprint shapefiles (EPSG:4326).
*   **Stage A3 (`stage_a3_crop_rotate.py`)**: Crops the black film borders and rotates the raw subsets. 
    *   **Crucial A-Camera Logic:** This stage explicitly applies a **180° rotation** to all A-camera subsets. This normalizes the imagery so that both Forward (F) and Aft (A) cameras are oriented consistently (North-up) for the rest of the pipeline.
*   **Stage A4 (`stage_a4_build_mosaics.py`)**: Assembles the cropped subsets into complete continuous strips (mosaics) and downsampled `sub16` versions using `image_mosaic`.
*   **Stage A5 (`stage_a5_sync_aux.py`)**: Synchronizes auxiliary footprint and metadata files across the data directories.
*   **Stage A6 (`stage_a6_build_dem_pair.py`)**: Computes the spatial union of a selected stereo pair and clips a larger source DEM (e.g., Copernicus) to this precise footprint, creating a pair-specific DEM.

### Processing (`kh_modules/kh_processing_module`)
*   **Stage B1 (`stage_b1_pair_selection.py`)**: Automatically evaluates overlaps between F and A cameras to create optimal processing pairs. It strictly rejects pairs with the same frame number (e.g., F048 + A048) to ensure sufficient stereo baseline. Output is saved to `pair_config.yaml`.
*   **Stage B2 (`stage_b2_pair_refinement.py`)**: The core Ames Stereo Pipeline (ASP) engine block:
    *   Uses `cam_gen` with the base `KH9_cam_template_sub16.tsai` and the four corner coordinates to initialize the optical bar cameras.
    *   *Note on `forward_tilt`:* The template currently sets `forward_tilt = 0` for all cameras. The pipeline relies on the 180° physical image rotation from Stage A3 and the subsequent `bundle_adjust` optimizations to resolve the true camera geometries, rather than hardcoding negative/positive look angles.
    *   Runs **Pass 1 Bundle Adjustment** using tie-points and the pair-specific DEM.
    *   Runs **Pass 2 Bundle Adjustment** enabling `--solve-intrinsics` (floating focal length, optical center, and other intrinsics) to aggressively fit the optical bar model to the imagery.

### Postprocessing & Validation (`kh_modules/kh_postprocessing_module` & `kh_ortho_postprocessing`)
*   **Stage C1 (`stage_c1_rpc_generation.py`)**: Takes the heavily refined `.tsai` cameras and scales them to the full-resolution mosaic. It then uses ASP's `cam2rpc` to attach Rational Polynomial Coefficients and packages the final output as a NITF file. It includes logic to tile mosaics that exceed NITF size constraints.
*   **Stage C2 (`stage_c2_rpc_refinement.py`)**: Refines generated NITF RPC models using GCP constraints and updates RPC metadata in-place.
*   **Stage D1 (`stage_d1_ortho_validation.py`)**: Provides automated planimetric accuracy validation. It compares the output orthoimage against a ground-truth basemap using grid-based phase cross-correlation, generating an exhaustive Markdown report of the RMSE and CE90/CE95 metrics.

## Running the Pipeline

The pipeline is heavily stateful but supports resuming. It uses `--resume` by default, meaning it will skip stages where the target output files already exist. 

**Standard Run:**
```bash
python KH_pipeline.py --mode mosaic --auto-pairing
```

**Single Pair Target (Bypass Auto-Pairing):**
```bash
python KH_pipeline.py --mode mosaic --img1 D3C1213-200366F048 --img2 D3C1213-200366A049
```

## Known Codebase Realities vs. Legacy Documentation
*   **`forward_tilt` Handling:** Older documentation stated that the pipeline solves the Forward/Aft camera differences by injecting a negative `forward_tilt` (-10°) into the A-camera `.tsai` file. **This is false.** The current code uses a static template (`forward_tilt = 0`) for *both* cameras. The orientation is handled physically by rotating the A-camera raster 180° in Stage A3.
*   **Residuals:** Review of generated `BA_REPORT.md` files indicates that `bundle_adjust` often maxes out its 250 iterations (`NO_CONVERGENCE`). While median residuals are excellent (~0.1px), mean residuals are high (30px+), indicating localized failures or extreme distortion points still present in the optimization.
