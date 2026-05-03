# KH9 Satellite Image Processing

## Overview
This repository hosts a robust pipeline (30,257 lines of code in 4 modules and 20 scripts) designed for processing declassified KH-9 Hexagon satellite imagery. It leverages the powerful capabilities of the Ames Stereo Pipeline (ASP) and GDAL tools, orchestrated through a modular Python framework. The primary goal is to transform raw KH-9 imagery into high-quality, stereo-derived Digital Elevation Models (DEMs) and orthorectified image products.

The pipeline addresses common challenges in historical imagery processing, such as geometric distortions, by implementing advanced techniques like a 3-pass Bundle Adjustment (BA) strategy and automated dense Ground Control Point (GCP) generation. It supports both whole-mosaic and tile-based processing workflows, providing flexibility and precision for diverse application needs.

## Features
- **Modular Python Orchestration:** A `KH_pipeline.py` script manages the end-to-end workflow, making it extensible and easy to follow.
- **Advanced Bundle Adjustment:** Implements a 3-pass BA strategy (intrinsic discovery, global positioning, terrain-anchored refinement) for superior geometric accuracy.
- **Automated Dense GCPs:** Utilizes a "two-layer stereo" `dem2gcp` process to automatically generate thousands of GCPs for precise terrain registration.
- **Flexible Processing Modes:** Supports both full-strip mosaic processing and high-accuracy tile-based processing, especially beneficial for long, distorted image strips.
- **Conda Environment Setup:** Streamlined environment preparation using `conda` for consistent dependency management.
- **Quality Control:** Includes stages for intermediate mapprojected image validation and final ortho-image accuracy assessment.
- **NITF RPC Output:** Generates RPC-enabled NITF products compatible with various GIS and photogrammetry software.

## Project Structure
```
.
├── KH_pipeline.py            # Main pipeline orchestrator
├── KH_PROCESSING_PIPELINE.md # Detailed workflow documentation
├── README.md                 # Project overview (this file)
├── .gitignore                # Specifies intentionally untracked files
├── data/                     # Input imagery, DEMs, and auxiliary files
│   ├── aoi/                  # Area of Interest vector files
│   ├── aux_files/            # Metadata, footprints, GCPs, pair configurations
│   ├── Basemaps/             # Reference basemaps
│   ├── dem/                  # Digital Elevation Models
│   └── images/               # Raw, extracted, cropped, and mosaic imagery
├── env_preparation/          # Conda environment setup scripts
│   ├── check_env.sh
│   ├── environment.yml
│   ├── requirements.txt
│   └── setup_kh_env.sh
└── kh_modules/               # Core pipeline stages (preprocessing, processing, postprocessing)
    ├── kh_ortho_postprocessing/
    ├── kh_postprocessing_module/
    ├── kh_preprocessing_module/
    └── kh_processing_module/
```

## Getting Started

### 1. Environment Setup

The pipeline requires a Conda environment and several external tools (NASA Ames Stereo Pipeline - ASP, GDAL).

```bash
# First-time setup
# Replace /path/to/StereoPipeline-<version>-x86_64-Linux.tar.bz2 with the actual path to your ASP tarball.
bash env_preparation/setup_kh_env.sh --asp-tar /path/to/StereoPipeline-3.6.0-x86_64-Linux.tar.bz2

# Activate the environment before running any scripts
conda activate kh_processing_env

# Verify that all required tools are correctly installed and on PATH
bash env_preparation/check_env.sh
```
*Note: ImageMagick (for `magick` or `convert`) and `historical_helper.py` (from UW/NASA declass_stereo) are also required and will be resolved by the scripts if available in your system's PATH or provided explicitly.*

### 2. Running the Pipeline

For detailed instructions on running the pipeline, including various processing modes and example commands, please refer to the comprehensive documentation:

[KH-9 Imagery Processing Pipeline Guide (KH_PROCESSING_PIPELINE.md)](KH_PROCESSING_PIPELINE.md)

## Visual Example

![KH9 Mosaic Example](docs/KH9_Mosaic.png)

## Author
Panagiotis Fragkos, PhDc
NTUA/SRSE-GE/Photogrammetry Lab, 2026
