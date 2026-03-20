 Stage A — Preprocessing

  A1. Extract TGZ archives → data/images/extracted/
  A2. Crop & rotate subsets → data/images/cropped_rotated_subsets/
  A3. Build mosaics + sub16 → data/images/mosaics/<img_id>/

  Stage B1 — Pair Selection

  B1. Auto-pair by footprint overlap (F×A, never same frame)
      → pair_config.yaml (editable)
      OR manual: --img1 F027 --img2 A028

  Stage B2 — Pair Refinement (per pair)

  INPUT: sub16 mosaics, reference DEM, corner coordinates

   1. Prep pair DEM (clip to pair extent, project to UTM, convert to ellipsoidal heights)
   2. Resolve corners (from georef tiles > metadata > im_footprints_from_metadata)
   3. cam_gen → initial cameras (OpticalBar .tsai from corners)
   4. val0 — mapproject with initial cameras (visual check)
   5. BA pass1 — extrinsics-only bundle adjustment
   6. val1 — mapproject with pass1 cameras
   7. BA pass2 — extrinsics + optional intrinsics
   8. val2 — mapproject with pass2 cameras
   9. [Optional] Post-translate — shift cameras using measured GCPs
                                  (marker mapproject method)
  10. val_pt — mapproject with post-translated cameras
  11. [Optional] Stereo pass1 → point cloud → DEM
  12. [Optional] dem2gcp — extract dense GCPs from stereo DEM vs reference DEM
                            (2306 GCPs with sub16 pixel + ground coords)
  13. [Optional] BA pass3 — bundle adjustment constrained by dem2gcp GCPs
  14. val3 — mapproject with pass3 cameras

  OUTPUT: refined sub16 cameras (pass2 or pass3 .tsai)
          dem2gcp/dem2gcp.gcp (dense GCP file)

  Stage C1 — RPC/NITF Generation (per image)

  INPUT: refined sub16 camera, sub16 mosaic, full-res mosaic, DEM

   1. Infer full-res camera from sub16 (scale pitch, image_center; keep scan_time)
   2. Auto-tile if mosaic width/2 > 99999px (RPC00B offset limit)
   3. Per tile: infer tile camera (SLERP rotation, interpolate iC, scale scan_time)
   4. Per tile: cam2rpc → RPC XML + GeoTIFF (from OpticalBar .tsai)
   5. Per tile: compute IGEOLO corners via gdaltransform -rpc
   6. Per tile: gdal_translate → NITF with RPC00B (512×512 blocks, Byte)
   7. Write footprint shapefiles (EPSG:4326)

  OUTPUT: results_NITF-RPC/<pair>/NITF_Images/<img_id>/*_rpc00b.ntf
          (exported to /mnt/d/Work/.../NITFs/ for ERDAS)

  Stage C2 — RPC Refinement with GCPs ← THIS IS WHERE THE BUG IS

  INPUT: NITF with RPC00B (from C1), dem2gcp.gcp (from B2 step 12)

   1. Parse dem2gcp GCPs (ground coords + sub16 pixel coords)
   2. Convert sub16 pixel → NITF tile pixel (estimate tile_xoff from RPC)
   3. Evaluate current RPC at each GCP ground position → predicted pixel
   4. Compare predicted vs actual → compute residuals
   5. Outlier filter (MAD-based)
   6. Fit correction model (affine / 2nd-order / 3rd-order polynomial)
   7. Refit RPC numerator coefficients with correction absorbed
   8. Write refined NITF ← BUG HERE: VRT inherits corner GCPs from
                            source NITF IGEOLO, conflicts with new RPC,
                            produces rotated/warped garbage output

  OUTPUT (intended): *_rpc00b_refined.ntf with corrected RPC
                     *_rpc_residuals.csv (before/after per GCP)

  Stage D — Ortho Postprocessing

  D1. Ortho validation (QC raster coverage, metadata)
  D2. LSO tiling (clip to delivery grid, export JP2)

  ---
  Summary of where things stand:

  - B2 through C1 — working correctly. The cameras are refined, RPCs are generated, NITFs are valid.
  - C2 step 7 (refit) — now working correctly. The GCP residuals are excellent (median 7-55px improvement).
  - C2 step 8 (write NITF) — broken. The VRT created from the source NITF carries 4 corner GCPs from IGEOLO that define an affine georeference conflicting with
  the refined RPC. Fix: strip <GCPList> from VRT XML before writing.