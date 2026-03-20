#!/usr/bin/env bash

set -euo pipefail

echo "Checking kh_processing_env prerequisites..."

required_cmds=(
  python
  pip
  gdalinfo
  stereo
  bundle_adjust
  cam_gen
  point2dem
  pc_align
  mapproject
  image_mosaic
  historical_helper.py
)

missing=0
for cmd in "${required_cmds[@]}"; do
  if command -v "$cmd" >/dev/null 2>&1; then
    printf "[OK]   %s -> %s\n" "$cmd" "$(command -v "$cmd")"
  else
    printf "[MISS] %s\n" "$cmd"
    missing=1
  fi
done

echo
python --version || true
pip --version || true
gdalinfo --version || true
python -c "import matplotlib; print('matplotlib', matplotlib.__version__)" || true
python -c "import cv2; print('opencv', cv2.__version__)" || true
if gdalinfo --formats 2>/dev/null | grep -q "JP2OpenJPEG"; then
  echo "[OK]   GDAL JP2OpenJPEG driver is available"
else
  echo "[MISS] GDAL JP2OpenJPEG driver is not available"
  missing=1
fi

if [[ $missing -eq 1 ]]; then
  echo
  echo "One or more required tools are missing."
  echo "Install NASA Ames Stereo Pipeline (ASP) and ensure tools are on PATH."
  echo "Then re-run: bash scripts/check_env.sh"
  exit 1
fi

echo
echo "All required commands were found."
