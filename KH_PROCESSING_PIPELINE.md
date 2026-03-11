<!--
Panagiotis Fragkos, PhDc
NTUA/SRSE-GE/Photogrammetry Lab,  2026
-->
# KH-9 Imagery Processing Pipeline Guide

This document describes the workflow for processing declassified KH-9 Hexagon satellite imagery using the Ames Stereo Pipeline (ASP) and GDAL, orchestrated by the `KH_pipeline.py` script. It outlines the various processing modes, their steps, expected results, and provides instructions for environment setup and execution.

## Table of Contents
1.  [Environment Setup](#1-environment-setup)
2.  [Pipeline Overview](#2-pipeline-overview)
3.  [Processing Modes](#3-processing-modes)
    *   [Mosaic Mode (`--mode mosaic`)](#31-mosaic-mode---mode-mosaic)
    *   [Tile Mode (`--mode tile`)](#32-tile-mode---mode-tile)
4.  [Core Processing Stages](#4-core-processing-stages)
    *   [Phase A: Preprocessing (`kh_modules/kh_preprocessing_module`)](#phase-a-preprocessing-kh_moduleskh_preprocessing_module)
    *   [Phase B: Processing (`kh_modules/kh_processing_module`)](#phase-b-processing-kh_moduleskh_processing_module)
    *   [Phase C: Postprocessing (`kh_modules/kh_postprocessing_module`)](#phase-c-postprocessing-kh_moduleskh_postprocessing_module)
    *   [Phase D: Validation (`kh_modules/kh_ortho_postprocessing`)](#phase-d-validation-kh_moduleskh_ortho_postprocessing)
5.  [Running the Pipeline (Example Commands)](#5-running-the-pipeline-example-commands)
6.  [Expected Outputs and Locations](#6-expected-outputs-and-locations)

---
*Authored by: Panagiotis Fragkos, PhDc, NTUA/SRSE-GE/Photogrammetry Lab, 2026*

## 1. Environment Setup

The pipeline requires a Conda environment and several external tools (ASP, GDAL).

```bash
# First-time setup
bash env_preparation/setup_kh_env.sh --asp-tar /path/to/StereoPipeline-<version>-x86_64-Linux.tar.bz2

# Activate before running scripts
conda activate kh_processing_env

# Verify tools
bash env_preparation/check_env.sh
```

## 2. Pipeline Overview

The `KH_pipeline.py` script acts as the central orchestrator, managing a sequence of modular Python stages. It supports resume functionality (`--resume` by default) to skip already completed steps.

### Key Features:
*   **A-Camera Handling:** A-camera imagery is physically rotated 180° during preprocessing to ensure consistent "North-up" orientation, avoiding complex corner reordering in camera models.
*   **GCP Management:** Supports both manual GCP input via `gcp_pair_picker.py` and automated dense GCP generation using `dem2gcp` for high-accuracy terrain registration.
*   **Modular Stages:** The workflow is broken down into distinct, resumable stages (A1-D1) for clarity and fault tolerance.

## 3. Processing Modes

The pipeline supports different processing strategies tailored to the imagery characteristics.

### 3.1. Mosaic Mode (`--mode mosaic`)
This is the default mode, treating each F-A image pair as a single, continuous strip (mosaic). It aims for a globally consistent camera model across the entire strip.

**Steps Performed:**
1.  **Preprocessing (A1-A5):** Extracts raw images, builds footprints, crops/rotates subsets, builds `sub16` mosaics.
2.  **Pair DEM Preparation:** Clips the reference DEM to the pair's extent.
3.  **Camera Initialization (`cam_gen`):** Initializes camera models using dynamically derived corners (from the actual mosaic footprint, not static metadata center).
4.  **BA Pass 1:** Performs initial Bundle Adjustment with corner GCPs.
5.  **(Optional) Dense GCP Generation (`dem2gcp`):** If `--use-dem2gcp` is enabled:
    *   Runs stereo on `BA1` outputs to generate a point cloud.
    *   Compares the generated DEM to the reference DEM to create thousands of dense GCPs.
6.  **BA Pass 2:** Refines camera models further using all available GCPs (corner + dense `dem2gcp`), floating intrinsics for aggressive fitting.
7.  **Full-Resolution Camera Inference:** Scales `sub16` refined cameras to full mosaic resolution.
8.  **NITF RPC Generation (C1):** Creates RPC-enabled NITF files for the entire mosaic, or tiles it automatically if size limits are exceeded.

**Results Produced:**
*   A globally optimized camera model for the entire strip.
*   A seamless RPC-enabled NITF mosaic (or several tiles if forced/oversized).

### 3.2. Tile Mode (`--mode tile`)
This mode processes the imagery by dividing the `sub16` mosaics into smaller, overlapping tiles. Each tile pair is processed through its own independent BA and `dem2gcp` refinement.

**Steps Performed (for each tile):**
1.  **Tile Creation:** The `sub16` mosaics are cropped into multiple overlapping tiles (e.g., 6 tiles, each ~51.6km wide).
2.  **Corner Derivation:** Corners are derived for each individual tile.
3.  **Camera Initialization (`cam_gen`):** Initializes camera models for the tile pair using the tile's corner coordinates, ensuring the camera is centered over the actual tile area.
4.  **BA Pass 1 (Tile-Specific):** Performs initial Bundle Adjustment on the tile pair.
5.  **(Enabled by default with `--use-dem2gcp`) Dense GCP Generation (`dem2gcp`):**
    *   Runs stereo on `BA1` tile outputs.
    *   Compares tile DEM to reference DEM to generate dense GCPs for that specific tile.
6.  **BA Pass 2 (Tile-Specific with Dense GCPs):** Refines tile camera models, leveraging the local dense GCPs for precise ground registration.
7.  **Full-Resolution Tile Inference:** Scales `sub16` refined tile cameras to full-resolution.
8.  **NITF RPC Generation (C1):** Creates RPC-enabled NITF files for each full-resolution tile.

**Results Produced:**
*   Multiple RPC-enabled NITF files, each representing an accurately processed tile.
*   Highly accurate local camera models, capable of absorbing local film distortions.

## 4. Core Processing Stages

### Phase A: Preprocessing (`kh_modules/kh_preprocessing_module`)
*   **A1 - Extract TGZ Archives (`stage_a1_extract_tgz.py`)**: Extracts raw `.tgz` or `.tar.gz` archives into `data/images/extracted/<IMAGE_ID>/`.
*   **A2 - Build Footprints From Metadata (`stage_a2_build_metadata_footprints.py`)**: Parses `.txt` metadata files (e.g., from `data/aux_files/metadata/`) to create initial footprint shapefiles (`data/aux_files/im_footprints_from_metadata/`).
*   **A3 - Crop/Rotate Subsets (`stage_a3_crop_rotate.py`)**: Crops black borders from raw subsets. **Crucially, A-camera images are rotated 180° here** to ensure consistent North-up orientation throughout the pipeline. Outputs go to `data/images/cropped_rotated_subsets/`.
*   **A4 - Build Mosaics + Sub16 (`stage_a4_build_mosaics.py`)**: Stitches cropped subsets into full-strip mosaics and downsampled `sub16` versions using ASP `image_mosaic`. Outputs are in `data/images/mosaics/<IMAGE_ID>/`.
*   **A5 - Sync Aux Files (`stage_a5_sync_aux.py`)**: Copies relevant metadata and footprint files to centralized `data/aux_files/` locations.
*   **A6 - Build Pair DEM (`stage_a6_build_dem_pair.py`)**: Clips a larger source DEM (e.g., Copernicus) to the union of a stereo pair's footprint, creating a pair-specific DEM in `data/dem/pairs_dem/<PAIR_ID>/`.

### Phase B: Processing (`kh_modules/kh_processing_module`)
*   **B1 - Pair Selection (`stage_b1_pair_selection.py`)**: Automatically selects optimal F-A stereo pairs based on overlap, rejecting same-frame-number pairs to ensure sufficient baseline. Configuration is saved in `data/aux_files/pair_config.yaml`.
*   **B2 - Pair Refinement (`stage_b2_pair_refinement.py`)**: The core ASP-based camera refinement.
    *   **Camera Initialization:** Uses `cam_gen` with corner coordinates and a local center seed to generate initial `.tsai` camera models.
    *   **Bundle Adjustment (BA) Pass 1:** Performs BA using tie-points and initial GCPs.
    *   **(`dem2gcp` loop - new!):** Optionally (or in tile mode by default), runs a stereo pass and `dem2gcp` to generate dense GCPs from a reference DEM.
    *   **BA Pass 2:** Re-runs BA with dense GCPs and refined parameters to achieve high-accuracy registration.
    *   **Mapproject Validation:** Generates intermediate mapprojected images for visual validation (`val0`, `val1`, `val2` directories).

### Phase C: Postprocessing (`kh_modules/kh_postprocessing_module`)
*   **C1 - RPC Generation (`stage_c1_rpc_generation.py`)**: Infers full-resolution camera models from the refined `sub16` cameras, uses ASP `cam2rpc` to generate RPC coefficients, and packages the final products as RPC-enabled NITF files. Handles tiling for oversized mosaics.
*   **C2 - RPC Refinement (`stage_c2_rpc_refinement.py`)**: Refines RPC parameters for generated NITFs using GCP constraints and writes updated RPC metadata in-place.

### Phase D: Validation (`kh_modules/kh_ortho_postprocessing`)
*   **D1 - Ortho Validation (`stage_d1_ortho_validation.py`)**: Compares generated orthos against a ground-truth basemap using phase cross-correlation to produce accuracy reports (RMSE, CE90/CE95).

## 5. Running the Pipeline (Example Commands)

All runs are executed via `KH_pipeline.py`. The `--resume` flag is active by default, allowing interrupted runs to continue.

### Default Mosaic Processing (Full Strip)
```bash
python KH_pipeline.py --mode mosaic --img1 D3C1213-200366F048 --img2 D3C1213-200366A049
```
*   This command processes a specific pair in mosaic mode.

### High-Accuracy Tile Processing (Recommended for Distorted Strips)
```bash
python KH_pipeline.py --mode tile --use-dem2gcp --img1 D3C1213-200366F027 --img2 D3C1213-200366A028
```
*   This command processes a specific pair by dividing it into tiles, with each tile undergoing dense GCP refinement.
*   You can control tile width with `--tile-width <PIXELS>` (e.g., `--tile-width 4167` for ~50km tiles).

### Manual GCP Picking (Interactive)
```bash
python gcp_pair_picker.py 
  --img1 data/images/mosaics/D3C1213-200366F027/D3C1213-200366F027_mosaic_sub16.tif 
  --img2 data/images/mosaics/D3C1213-200366A028/D3C1213-200366A028_mosaic_sub16.tif 
  --ref-raster data/dem/Copernicus_DSM_GR_WGS84_32bitFLOAT.tif 
  --dem-raster data/dem/Copernicus_DSM_GR_WGS84_32bitFLOAT.tif 
  --out-dir data/aux_files/GCPs
```
*   This launches the interactive tool to create `.csv` GCP files. These can then be used by the pipeline with `--use-gcp`.

## 6. Expected Outputs and Locations

All primary outputs are organized under `results_kh_derivatives/` and `data/`.

*   **Raw Archives:** `data/images/tgz/`
*   **Extracted Images:** `data/images/extracted/<IMAGE_ID>/`
*   **Cropped/Rotated Images:** `data/images/cropped_rotated_subsets/<IMAGE_ID>/`
*   **Mosaics (full/sub16):** `data/images/mosaics/<IMAGE_ID>/`
*   **Auxiliary Files (Metadata, Footprints, GCPs):** `data/aux_files/`
    *   Manual GCPs from `gcp_pair_picker.py`: `data/aux_files/GCPs/<IMAGE_ID>.csv`
*   **Pair-Specific DEMs:** `data/dem/pairs_dem/<PAIR_ID>/<PAIR_ID>_dem.tif`
*   **ASP Processing Results:** `results_kh_derivatives/results_ASP/<PAIR_ID>/`
    *   `cameras/`: `.tsai` camera models (`init`, `refined_pass1`, `refined_pass2`, `fullres_refined`).
    *   `val0/`, `val1/`, `val2/`: Mapprojected images for visual inspection at different BA stages.
    *   `ba_pass1/`, `ba_pass2/`: Intermediate BA outputs.
    *   `stereo_pass1/`: Point clouds from the first stereo run (for `dem2gcp`).
    *   `dem2gcp/`: Temporary DEMs, hillshades, and dense GCP files from `dem2gcp`.
    *   `reports/BA_REPORT.md`: Detailed BA convergence and residual reports.
*   **NITF RPC Products:** `results_kh_derivatives/results_NITF-RPC/<PAIR_ID>/`
    *   `mosaic/`: Final RPC-enabled NITF mosaic (if not tiled).
    *   `tiles/<IMAGE_ID>/`: Final RPC-enabled NITF tiles (if tiled).
    *   `tile_footprints/`: Shapefiles showing footprints of generated tiles.
