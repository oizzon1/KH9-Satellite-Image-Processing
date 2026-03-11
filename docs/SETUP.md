# declass_stereo setup (kh_processing_env)

This guide sets up a local environment for running the existing `declass_stereo` preprocessing and stereo workflow scripts.

## Quick setup (recommended)

Use the automation script to do everything (env creation/update, ASP extraction, PATH hook setup, executable permissions, verification):

```bash
bash scripts/setup_kh_env.sh
```

It will prompt you for the ASP tarball path. If you don't have one yet, download the Linux tarball from:

- https://github.com/NeoGeographyToolkit/StereoPipeline/releases

You can also pass it non-interactively:

```bash
bash scripts/setup_kh_env.sh \
  --asp-tar /absolute/path/to/StereoPipeline-<version>-x86_64-Linux.tar.bz2
```

Optional flags:

- `--env-name kh_processing_env`
- `--tools-dir /home/developer/tools`

## 1) Create and activate conda environment

From repo root:

```bash
conda env create -f environment.yml
conda activate kh_processing_env
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
conda activate kh_processing_env
```

## 2) Install NASA Ames Stereo Pipeline (ASP)

This repository depends on ASP command line tools such as:

- `stereo`
- `bundle_adjust`
- `cam_gen`
- `point2dem`
- `pc_align`
- `mapproject`
- `image_mosaic`
- `historical_helper.py`

Install ASP using your preferred method and ensure those commands are available on `PATH`.

## 3) Validate environment

```bash
bash scripts/check_env.sh
```

This prints `[OK]` / `[MISS]` for required tools.

## 4) Expected inputs (current scripts)

### Preprocessing script

`scripts/declass_preproc.sh` expects:

1. `img_dir`: directory with scanned strip pieces matching `*_[a-z].tif`
2. `sample_obc.tsai`: sample optical bar camera template (use `files/sample_obc.tsai`)
3. `reference_dem.tif`: reference DEM
4. `output_cropped_image.tif`: output image path

Example:

```bash
bash scripts/declass_preproc.sh \
  /path/to/scene_parts \
  files/sample_obc.tsai \
  /path/to/reference_dem.tif \
  /path/to/work/scene_left.tif
```

### Stereo script

`scripts/declass_stereo.sh` expects:

1. left image
2. right image
3. left camera (`.tsai`)
4. right camera (`.tsai`)
5. reference DEM
6. output directory
7. projection code, e.g. `EPSG:32610`

Example:

```bash
bash scripts/declass_stereo.sh \
  /path/to/left.tif \
  /path/to/right.tif \
  /path/to/left_init_obc.tsai \
  /path/to/right_init_obc.tsai \
  /path/to/reference_dem.tif \
  /path/to/work/stereo_pair_01 \
  EPSG:32610
```

## 5) Known limitations (prototype)

- Some values remain hardcoded in preprocessing (corner pixel coordinates and corner lon/lat coordinates).
- Scripts are still best suited for one stereo pair at a time.
- AOI-based scene search/download is not yet integrated (can be added next).
