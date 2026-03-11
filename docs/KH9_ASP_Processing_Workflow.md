# KH-9 (Hexagon) Processing Workflow — NASA Ames Stereo Pipeline (ASP)

> **Source:** ASP Documentation Section 8.28 (KH-9), with cross-references to Sections 8.26 (KH-4B), 8.27 (KH-7), 12.2.1.3, 16.5, 16.8, 16.18, 16.29, 16.39, 16.42, 16.52, 16.54, 16.57, 20.2, and the UW/NASA `declass_stereo` repository.  
> **Model version:** ASP 3.6.0+ (latest build required).  
> **Status:** ASP OpticalBar support is highly experimental and work-in-progress.

---

## Overview

The KH-9 (Hexagon) satellite carried:
- **One frame camera** — a regular pinhole model (handle like KH-7, SkySat, or SfM)
- **Two panoramic cameras** — one pitched **Forward (Fwd)** and one pitched **Aft** — these are the subject of this workflow

The panoramic cameras use the **Optical Bar** model (also called the "panoramic" model in ASP). The scan lines are parallel to image columns, so images are effectively rotated 90° relative to standard convention.

---

## Phase 0 — Data Acquisition

### Step 0.1 — Download images from USGS Earth Explorer

- URL: https://earthexplorer.usgs.gov/ (account required)
- Under **Data Sets**, select the three declassified data categories
- Under **Additional Criteria → Declass 3** (for KH-9)
- Example image IDs used in the ASP documentation:

```
DS1109-2056DF076   (Fwd camera)
DS1109-2056DA082   (Aft camera)
```

- Click **Show Metadata and Browse** for each image to obtain the metadata table, including NW/NE/SE/SW corner lat/lon values
- Paste the metadata table into a text file, e.g., `DS1109-2056DF076.txt`
- Click **Download Options** to download the GeoTIFF data

> **Note:** Each image is typically delivered as **2–4 sub-parts** due to the large film size. Record which corner corresponds to which compass direction.

---

## Phase 1 — Image Preprocessing

### Step 1.1 — Mosaic the sub-part images

Each KH-9 scan arrives in 2–4 pieces. Use `image_mosaic` to merge them:

```bash
image_mosaic DS1109-2056DF076_a.tif DS1109-2056DF076_b.tif \
  -o DS1109-2056DF076.tif \
  --ot byte \
  --blend-radius 2000 \
  --overlap-width 10000
```

```bash
image_mosaic DS1109-2056DA082_a.tif DS1109-2056DA082_b.tif \
  -o DS1109-2056DA082.tif \
  --ot byte \
  --blend-radius 2000 \
  --overlap-width 10000
```

> **Note:** The order of sub-parts (a before b or b before a) differs per image — check visually. Lower `--blend-radius` if running out of memory.

### Step 1.2 — Resize images to a manageable sub-resolution

The full-resolution images are extremely large. Start at **1/16th resolution** to avoid failures with ImageMagick and to speed up processing:

```bash
# Option A: via stereo_gui (creates sub2, sub4 ... sub16 pyramids automatically)
stereo_gui DS1109-2056DF076.tif

# Option B: explicit gdal_translate
gdal_translate -outsize 6.25% 6.25% -r average \
  DS1109-2056DF076.tif fwd_sub16.tif

gdal_translate -outsize 6.25% 6.25% -r average \
  DS1109-2056DA082.tif aft_sub16.tif
```

> Full-resolution GSD is ~0.75 m/pixel. At 1/16 scale: GSD ≈ 12 m/pixel.

### Step 1.3 — Crop and rotate images with `historical_helper.py`

The mosaiced images contain empty border area and are geometrically skewed. Use `historical_helper.py` to rotate so the top edge is horizontal and crop to valid image content.

**Prerequisites:** Install ImageMagick (see ASP Section 16.29).

First, identify the four corners of the valid image area by clicking in `stereo_gui`. Note the coordinates as (col, row) pairs, in the order: **top-left, top-right, bottom-right, bottom-left**.

```bash
historical_helper.py rotate-crop \
  --interest-points '1847 2656 61348 2599 61338 33523 1880 33567' \
  --input-path DS1109-2056DF076.tif \
  --output-path fwd_full.tif

historical_helper.py rotate-crop \
  --interest-points '566 26422 62417 26150 62422 58600 566 58823' \
  --input-path DS1109-2056DA082.tif \
  --output-path aft_full.tif
```

> **Note on edge artifacts:** Some input images have ambiguous corners due to film edge artifacts. Keep artifacts out; include all reasonable image area.

Then re-apply the 1/16th downsampling to the cropped images:

```bash
gdal_translate -outsize 6.25% 6.25% -r average fwd_full.tif fwd_sub16.tif
gdal_translate -outsize 6.25% 6.25% -r average aft_full.tif aft_sub16.tif
```

### Step 1.4 — Prepare and blur the reference DEM

Obtain SRTM or similar reference DEM tiles (e.g., from Earth Explorer):

```bash
dem_mosaic n60_w152_1arc_v3.tif n61_w152_1arc_v3.tif \
  n60_w151_1arc_v3.tif n61_w151_1arc_v3.tif \
  -o ref.tif
```

**Adjust for WGS84 ellipsoid** (SRTM heights are geoid-relative; stereo requires ellipsoid heights):

```bash
dem_geoid --reverse-adjustment ref.tif -o ref_wgs84.tif
```

Blur the DEM to reduce noise for use as a reference terrain:

```bash
dem_mosaic --blur-sigma 10 ref_wgs84.tif -o ref_blur.tif
```

---

## Phase 2 — Camera Model Initialization

### Step 2.1 — Create the sample camera file (`sample_sub16.tsai`)

Create an initial optical bar camera file with **nominal** parameter values. This sample file provides the intrinsics template; `cam_gen` will compute the extrinsics.

At 1/16th resolution the KH-9 Fwd image is approximately 21599 × 1363 pixels.

```
VERSION_4
OPTICAL_BAR
image_size = 21599 1363
image_center = 10799.5 681.5
pitch = 0.000112
f = 1.52
scan_time = 1
forward_tilt = 0
iC = 0 0 0
iR = 1 0 0 0 1 0 0 0 1
speed = 0
mean_earth_radius = 6371000
mean_surface_elevation = 0
motion_compensation_factor = 0
scan_dir = right
velocity = 0 0 0
```

Save as `sample_sub16.tsai`.

**Parameter notes:**
| Parameter | Value | Description |
|-----------|-------|-------------|
| `pitch` | 0.000112 m | Pixel pitch at 1/16th scale (7 µm scanner × 16) |
| `f` | 1.52 m | Focal length (KH-9 panoramic) |
| `scan_time` | 1 (nominal) | Will be refined by bundle_adjust |
| `forward_tilt` | 0 (nominal) | Camera tilt angle; will be refined |
| `speed` | 0 (nominal) | Satellite speed; will be refined |
| `mean_surface_elevation` | 0 (nominal) | Will be updated |
| `motion_compensation_factor` | 0 (nominal) | Will be refined |
| `scan_dir` | right | For Fwd camera; Aft camera uses `left` |
| `velocity` | 0 0 0 | 3D velocity vector (new model); enables updated OpticalBar logic |

> **Important:** The `velocity = 0 0 0` field activates the **updated (Ghuffar 2022) optical bar model** (Section 8.28.3). If absent, the older model is used.

### Step 2.2 — Parse corner coordinates from metadata

From the Earth Explorer metadata file for `DS1109-2056DF076`, extract the lat/lon corners:

```
NW Corner Lat dec  61.999    NW Corner Long dec -151.954
NE Corner Lat dec  61.186    NE Corner Long dec -145.237
SE Corner Lat dec  60.944    SE Corner Long dec -145.298
SW Corner Lat dec  61.771    SW Corner Long dec -152.149
```

These correspond to UL (0,0), UR (w,0), LR (w,h), LL (0,h) of the **raw image** in the standard traversal order expected by `cam_gen`.

### Step 2.3 — Generate initial camera models with `cam_gen`

```bash
# Forward camera
cam_gen \
  --sample-file sample_sub16.tsai \
  --camera-type opticalbar \
  --lon-lat-values \
  '-151.954 61.999 -145.237 61.186 -145.298 60.944 -152.149 61.771' \
  fwd_sub16.tif \
  --reference-dem ref.tif \
  --refine-camera \
  --gcp-file fwd_sub16.gcp \
  -o fwd_sub16.tsai
```

```bash
# Aft camera (use Aft image corners)
cam_gen \
  --sample-file sample_sub16.tsai \
  --camera-type opticalbar \
  --lon-lat-values \
  '<aft_NW_lon> <aft_NW_lat> <aft_NE_lon> <aft_NE_lat> <aft_SE_lon> <aft_SE_lat> <aft_SW_lon> <aft_SW_lat>' \
  aft_sub16.tif \
  --reference-dem ref.tif \
  --refine-camera \
  --gcp-file aft_sub16.gcp \
  -o aft_sub16.tsai
```

> `cam_gen` writes the correct `image_size` and sets `image_center` to half the image size; the values in `sample_sub16.tsai` for these fields are ignored.

---

## Phase 3 — Camera Validation (Initial)

### Step 3.1 — Validate by mapprojection

```bash
mapproject \
  --tr 12 \
  ref_blur.tif \
  fwd_sub16.tif \
  fwd_sub16.tsai \
  fwd_sub16.map.tif

mapproject \
  --tr 12 \
  ref_blur.tif \
  aft_sub16.tif \
  aft_sub16.tsai \
  aft_sub16.map.tif
```

> `--tr 12` sets the output resolution in meters (GSD at full resolution ~0.75 m × 16 = 12 m).

Overlay both mapprojected images on the reference DEM in `stereo_gui` or QGIS. **Expected result:** Correct general position and orientation, but significant warping due to unconstrained intrinsics.

---

## Phase 4 — Bundle Adjustment — Intrinsics Optimization

### Step 4.1 — Run bundle adjustment with mapprojected data

Following the approach in ASP Section 12.2.1.3, optimize extrinsics and `other_intrinsics` (motion compensation factor, velocity, ending orientation). Focal length and optical center are **not** optimized in this first pass.

```bash
bundle_adjust \
  fwd_sub16.tif aft_sub16.tif \
  fwd_sub16.tsai aft_sub16.tsai \
  --mapprojected-data \
    'fwd_sub16.map.tif aft_sub16.map.tif' \
  fwd_sub16.gcp aft_sub16.gcp \
  --inline-adjustments \
  --solve-intrinsics \
  --intrinsics-to-float other_intrinsics \
  --intrinsics-to-share none \
  --heights-from-dem ref.tif \
  --heights-from-dem-uncertainty 10000 \
  --ip-per-image 100000 \
  --ip-inlier-factor 1000 \
  --remove-outliers-params '75 3 1000 1000' \
  --num-iterations 250 \
  -o ba/run
```

**Key parameter explanations:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `--mapprojected-data` | map images | Allows IP matching even with large perspective differences |
| `--inline-adjustments` | — | Saves updated `.tsai` files with adjustments baked in |
| `--solve-intrinsics` | — | Enables intrinsic optimization |
| `--intrinsics-to-float` | `other_intrinsics` | Float: velocity, motion_compensation_factor, ending orientation |
| `--intrinsics-to-share` | `none` | No shared intrinsics — each image scanned and cropped differently |
| `--heights-from-dem-uncertainty` | 10000 | High uncertainty → relaxed DEM constraint |
| `--ip-per-image` | 100000 | Very large number to collect matches in corners |
| `--ip-inlier-factor` | 1000 | Relaxed inlier filter for large distortions |
| `--remove-outliers-params` | `75 3 1000 1000` | Aggressive outlier retention |
| `--num-iterations` | 250 | Many iterations for convergence |

### Step 4.2 — Verify match file quality

```bash
stereo_gui \
  --pairwise-matches ba/run-fwd_sub16__aft_sub16.clean.match \
  fwd_sub16.tif aft_sub16.tif
```

> **Critical:** Matches must be distributed in the image **corners** and **uniformly across the full extent**. Sparse corners indicate poor intrinsic solution. Consider adding `--ip-per-tile` and `--matches-per-tile` if needed.

### Step 4.3 — Validate updated cameras by mapprojection

```bash
mapproject \
  --tr 12 \
  ref_blur.tif \
  fwd_sub16.tif \
  ba/run-fwd_sub16.tsai \
  fwd_sub16_opt.map.tif

mapproject \
  --tr 12 \
  ref_blur.tif \
  aft_sub16.tif \
  ba/run-aft_sub16.tsai \
  aft_sub16_opt.map.tif
```

Compare with pre-optimization maps in `stereo_gui`. **Expected result:** Significantly reduced warping.

---

## Phase 5 — Initial Stereo Reconstruction

### Step 5.1 — Run stereo with optimized optical bar cameras

```bash
parallel_stereo \
  --stereo-algorithm asp_mgm \
  fwd_sub16.tif aft_sub16.tif \
  ba/run-fwd_sub16.tsai ba/run-aft_sub16.tsai \
  --subpixel-mode 9 \
  --alignment-method affineepipolar \
  -t opticalbar \
  --skip-rough-homography \
  --disable-tri-ip-filter \
  --ip-detect-method 1 \
  stereo_sub16/run
```

**Key parameter explanations:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `--stereo-algorithm` | `asp_mgm` | Best quality semi-global matching |
| `--subpixel-mode` | `9` | Fast MGM subpixel refinement |
| `-t opticalbar` | — | Optical bar camera session |
| `--skip-rough-homography` | — | Skip rough alignment (already aligned via cam_gen) |
| `--disable-tri-ip-filter` | — | Keep more IPs; optical bar images may fail strict filter |
| `--ip-detect-method` | `1` | SIFT-based IP detection (better for historical images) |

### Step 5.2 — Create initial DEM

```bash
point2dem \
  --auto-proj-center \
  --tr 30 \
  stereo_sub16/run-PC.tif
```

> `--tr 30` sets grid spacing in meters. The auto-proj-center selects a local UTM projection.

---

## Phase 6 — Point Cloud Alignment to Reference DEM

The initial DEM will typically have large offsets relative to the reference terrain. Use `pc_align` to co-register.

### Step 6.1 — Coarse alignment via hillshade matching

```bash
pc_align \
  --max-displacement -1 \
  --alignment-method similarity-point-to-point \
  ref_wgs84.tif \
  stereo_sub16/run-PC.tif \
  --save-transformed-source-points \
  -o align/run
```

> `--max-displacement -1` allows the solver to find the displacement automatically. Use hillshade-based alignment (Section 16.54.3.4) if point-to-point fails.

### Step 6.2 — Apply the transform and create aligned DEM

```bash
point2dem \
  --auto-proj-center \
  --tr 30 \
  align/run-trans_source.tif
```

---

## Phase 7 — Advanced: Converting to CSM Linescan for Jitter Correction

The OpticalBar model has a fixed number of degrees of freedom and may be insufficient to model **local warping** from film storage or digitization artifacts. Converting to a CSM linescan model and applying the jitter solver can address this.

### Step 7.1 — Rotate images 90° (required for CSM linescan)

KH-9 images are stored with scan lines parallel to columns. CSM linescan expects scan lines parallel to rows. Rotate each image 90°:

```bash
# Use gdal_translate or ImageMagick
convert fwd_sub16.tif -rotate 90 fwd_sub16_rot.tif
convert aft_sub16.tif -rotate 90 aft_sub16_rot.tif
```

### Step 7.2 — Fit CSM linescan model to the OpticalBar cameras

```bash
cam_gen \
  --camera-type linescan \
  fwd_sub16_rot.tif \
  --input-camera ba/run-fwd_sub16.tsai \
  -o fwd_sub16.json

cam_gen \
  --camera-type linescan \
  aft_sub16_rot.tif \
  --input-camera ba/run-aft_sub16.tsai \
  -o aft_sub16.json
```

> See ASP Section 16.8.1.6 for detailed instructions on fitting CSM linescan to OpticalBar.

### Step 7.3 — Run `jitter_solve`

Set `--num-lines-per-position` and `--num-lines-per-orientation` so there are approximately **10–40 position/orientation samples** along the scan direction. For ~1363 scan lines at sub-16: 1363/40 ≈ 34; 1363/10 ≈ 136. Use ~1000 for very large full-resolution images.

```bash
jitter_solve \
  fwd_sub16.tif aft_sub16.tif \
  fwd_sub16.json aft_sub16.json \
  fwd_sub16.gcp aft_sub16.gcp \
  --match-files-prefix ba/run \
  --num-lines-per-position 1000 \
  --num-lines-per-orientation 1000 \
  --heights-from-dem ref.tif \
  --heights-from-dem-uncertainty 500 \
  --max-initial-reprojection-error 100 \
  --num-iterations 100 \
  -o jitter_sub16/run
```

**Key parameter notes:**
- `--match-files-prefix ba/run` — reuse match files from the bundle adjustment step
- GCP sigma ~100 m → tighter constraint than `--heights-from-dem-uncertainty 500`
- `--max-initial-reprojection-error 100` — permissive initial filter

---

## Phase 8 — High-Resolution Stereo with Mapprojection

### Step 8.1 — Mapprojection at working resolution

Use the best available cameras (from `ba/` or `jitter_sub16/`):

```bash
mapproject \
  --tr 12 \
  ref_blur.tif \
  fwd_sub16.tif \
  ba/run-fwd_sub16.tsai \
  fwd_sub16_mapproj.tif

mapproject \
  --tr 12 \
  ref_blur.tif \
  aft_sub16.tif \
  ba/run-aft_sub16.tsai \
  aft_sub16_mapproj.tif
```

> Both images **must use the same `--tr` value**. Verify alignment by overlaying on the reference DEM before running stereo.

### Step 8.2 — Stereo with mapprojected images

```bash
parallel_stereo \
  --stereo-algorithm asp_mgm \
  --subpixel-mode 9 \
  --alignment-method none \
  -t opticalbar \
  fwd_sub16_mapproj.tif aft_sub16_mapproj.tif \
  ba/run-fwd_sub16.tsai ba/run-aft_sub16.tsai \
  stereo_map/run \
  ref_blur.tif
```

> When using mapprojected images with `--alignment-method none`, the last argument is the DEM used for mapprojection. The original (non-mapprojected) images are still needed as camera source.

### Step 8.3 — Create final DEM

```bash
point2dem \
  --auto-proj-center \
  --tr 12 \
  stereo_map/run-PC.tif
```

---

## Phase 9 — GCP-Based Refinement with `dem2gcp`

If the DEM still shows systematic misregistration relative to the reference terrain, use `dem2gcp` to create dense Ground Control Points (GCPs) and run another bundle adjustment pass.

### Step 9.1 — Generate GCPs from DEM disparity

```bash
dem2gcp \
  ref_wgs84.tif \
  stereo_map/run-PC.tif \
  stereo_map/run-D.tif \
  fwd_sub16.tif aft_sub16.tif \
  ba/run-fwd_sub16.tsai ba/run-aft_sub16.tsai \
  --max-disp <value> \
  -o gcp/run
```

> Use `--max-disp` if the disparity map is inaccurate in flat areas.

### Step 9.2 — Bundle adjustment with dense GCPs (all intrinsics)

```bash
bundle_adjust \
  fwd_sub16.tif aft_sub16.tif \
  ba/run-fwd_sub16.tsai ba/run-aft_sub16.tsai \
  gcp/run-*.gcp \
  --mapprojected-data \
    'fwd_sub16_mapproj.tif aft_sub16_mapproj.tif' \
  --inline-adjustments \
  --solve-intrinsics \
  --intrinsics-to-float 'focal_length optical_center other_intrinsics' \
  --intrinsics-to-share none \
  --heights-from-dem ref.tif \
  --heights-from-dem-uncertainty 10000 \
  --ip-per-image 100000 \
  --ip-inlier-factor 1000 \
  --remove-outliers-params '75 3 1000 1000' \
  --num-iterations 250 \
  -o ba2/run
```

> In this second pass, `focal_length` and `optical_center` are also floated. The optical center must remain **not shared** between cameras because each image is cropped differently during scanning.

### Step 9.3 — Re-run stereo and DEM creation

Repeat Steps 8.1–8.3 with cameras from `ba2/` instead of `ba/`.

---

## Phase 10 — Final DEM Products

### Step 10.1 — Orthorectified images

```bash
# Create orthoimages alongside DEM
point2dem \
  --auto-proj-center \
  --tr 12 \
  stereo_map/run-PC.tif \
  --orthoimage stereo_map/run-L.tif
```

### Step 10.2 — Hillshade visualization

```bash
hillshade stereo_map/run-DEM.tif -o run-HILLSHADE.tif
colormap stereo_map/run-DEM.tif -s run-HILLSHADE.tif -o run-COLORMAP.tif
```

### Step 10.3 — Mosaic multiple stereo pairs (if applicable)

```bash
dem_mosaic pair1/run-DEM.tif pair2/run-DEM.tif \
  -o mosaic/run.tif
```

---

## Appendix A — Sample Camera File Details

### KH-9 Fwd Camera (`sample_sub16.tsai`) — Updated Model

```
VERSION_4
OPTICAL_BAR
image_size = 21599 1363
image_center = 10799.5 681.5
pitch = 0.000112
f = 1.52
scan_time = 1
forward_tilt = 0
iC = 0 0 0
iR = 1 0 0 0 1 0 0 0 1
speed = 0
mean_earth_radius = 6371000
mean_surface_elevation = 0
motion_compensation_factor = 0
scan_dir = right
velocity = 0 0 0
```

### After `cam_gen` — `fwd_sub16.tsai` (example refined values)

After `cam_gen --refine-camera` the `iC` and `iR` fields are populated with actual ECEF position and rotation:

```
VERSION_4
OPTICAL_BAR
image_size = 21599 1363
image_center = 10799.5 681.5
pitch = 0.000112
f = 1.52
scan_time = 1
forward_tilt = 0
iC = -2504211.35 -4012876.51 4552423.78
iR = -0.723 0.481 0.496
      0.441 -0.252 0.862
      0.531 0.840 -0.109
speed = 0
mean_earth_radius = 6371000
mean_surface_elevation = 500
motion_compensation_factor = 0
scan_dir = right
velocity = 0 0 0
```

After bundle adjustment, `final_pose` will be appended:

```
final_pose = 0.66695010211673467 2.3625446924332656 1.5976801601116621
```

> `final_pose` is the ending camera pose in **axis-angle format** (unlike `iR` which is a rotation matrix).

### KH-4B Camera (older reference format — Section 20.2)

```
VERSION_4
OPTICAL_BAR
image_size = 13656 1033
image_center = 6828 517
pitch = 7.0e-06
f = 0.61000001430511475
scan_time = 0.5
forward_tilt = 0.2618
iC = -1030862.19 5468503.88 3407902.52
iR = -0.957 -0.275  0.091
     -0.263  0.693 -0.671
      0.121 -0.666 -0.736
speed = 7700
mean_earth_radius = 6371000
mean_surface_elevation = 4000
motion_compensation_factor = 1.0
scan_dir = right
```

> For KH-4B Aft camera: `forward_tilt = -0.2618`, `scan_dir = left`.

---

## Appendix B — Optical Bar Model Parameters (Section 20.2)

| Parameter | Description |
|-----------|-------------|
| `image_size` | Width × Height in pixels |
| `image_center` | Optical center (half of image_size) |
| `pitch` | Pixel pitch in meters (scanner resolution × scale factor) |
| `f` | Focal length in meters |
| `scan_time` | Total scan time in seconds (nominal 1.0, refined by BA) |
| `forward_tilt` | Camera tilt angle relative to satellite pose (radians) |
| `iC` | Starting camera center (ECEF/GCC coordinates) |
| `iR` | Starting camera rotation matrix (camera-to-world) |
| `speed` | Satellite ground speed in m/s (~7700) |
| `mean_earth_radius` | 6,371,000 m |
| `mean_surface_elevation` | Mean scene elevation (m above ellipsoid) |
| `motion_compensation_factor` | Compensation for film motion during scan |
| `scan_dir` | `right` or `left` (direction of film travel) |
| `velocity` | 3D velocity vector (updated model; zeros = nominal) |
| `final_pose` | Ending camera rotation in axis-angle (written by BA) |

---

## Appendix C — Key Differences: Updated vs. Legacy Optical Bar Model (Section 8.28.3)

The updated model (Ghuffar 2022, incorporated in ASP 3.4.0+) differs from the original in:

| Aspect | Legacy Model | Updated Model |
|--------|-------------|---------------|
| Camera pose | Fixed during scanning | Two poses (start + end) with SLERP interpolation |
| Satellite velocity | Derived from pose + tilt | Independent 3D vector (solved by BA) |
| `forward_tilt` | Modeled | Not modeled (set to 0; absorbed into pose) |
| Scan time × speed | Separate parameters | Absorbed into `motion_compensation_factor` |
| Activation | Default | Triggered by presence of `velocity` field in `.tsai` |

---

## Appendix D — Tool Reference Summary

| Tool | Purpose | Key Options |
|------|---------|-------------|
| `image_mosaic` | Merge image sub-parts | `--blend-radius`, `--overlap-width`, `--ot byte` |
| `gdal_translate` | Resize/resample images | `-outsize`, `-r average` |
| `historical_helper.py` | Rotate and crop historical images | `rotate-crop`, `--interest-points` |
| `dem_mosaic` | Merge DEM tiles or blur | `--blur-sigma` |
| `dem_geoid` | Adjust DEM from geoid to ellipsoid | `--reverse-adjustment` |
| `cam_gen` | Generate initial camera models | `--sample-file`, `--camera-type opticalbar`, `--refine-camera`, `--gcp-file` |
| `mapproject` | Project image onto DEM | `--tr`, `-t opticalbar` |
| `stereo_gui` | Visual inspection, IP examination | `--pairwise-matches` |
| `bundle_adjust` | Optimize cameras (extrinsics + intrinsics) | `--solve-intrinsics`, `--intrinsics-to-float`, `--inline-adjustments`, `--mapprojected-data` |
| `jitter_solve` | Fix local film warping via CSM | `--num-lines-per-position`, `--num-lines-per-orientation`, `--heights-from-dem` |
| `parallel_stereo` | Dense stereo matching | `-t opticalbar`, `--stereo-algorithm asp_mgm`, `--subpixel-mode 9` |
| `point2dem` | Point cloud → DEM | `--auto-proj-center`, `--tr` |
| `pc_align` | Align DEM to reference | `--max-displacement`, `--alignment-method` |
| `dem2gcp` | Create GCPs from DEM disparity | `--max-disp` |
| `hillshade`, `colormap` | Visualization | `-s` (colormap with hillshade overlay) |
| `dem_mosaic` | Merge multiple DEMs | — |

---

## Appendix E — Workflow Diagram

```
Download (Earth Explorer)
        │
        ▼
image_mosaic (merge sub-parts)
        │
        ▼
gdal_translate (sub-scale to 1/16)
        │
        ▼
historical_helper.py (rotate + crop)
        │
        ▼
Prepare reference DEM (dem_mosaic + dem_geoid + blur)
        │
        ▼
Create sample_sub16.tsai (nominal optical bar params)
        │
        ▼
cam_gen (→ fwd/aft .tsai + .gcp)
        │
        ▼
mapproject → visual validation (stereo_gui)
        │
        ▼
bundle_adjust (other_intrinsics, mapprojected data)
        │
        ▼
mapproject → re-validate
        │
        ▼
parallel_stereo (asp_mgm, subpixel-mode 9, -t opticalbar)
        │
        ▼
point2dem → initial DEM
        │
        ▼
pc_align → aligned DEM
        │
        ├── [Optional: jitter_solve with CSM linescan cameras]
        │
        ▼
mapproject with optimized cameras
        │
        ▼
parallel_stereo (with mapprojected images, --alignment-method none)
        │
        ▼
point2dem → refined DEM
        │
        ▼
[Optional: dem2gcp → bundle_adjust pass 2 (all intrinsics) → re-stereo]
        │
        ▼
Final DEM + Orthoimages + Hillshade
```

---

## References

- ASP Documentation Section 8.28: KH-9 panoramic camera workflow
- ASP Documentation Section 20.2: Optical Bar (panoramic) camera model
- ASP Documentation Section 12.2.1.3: Bundle adjustment with mapprojected data
- Ghuffar et al. (2022): *A pipeline for automated processing of declassified KH-9 Hexagon satellite images* — incorporated improvements to the OpticalBar model
- Schenk (2003), Sohn & Dowman (2004): Original OpticalBar camera model mathematical basis
- UW/NASA `declass_stereo` repository: https://github.com/uw-cryo/declass_stereo
