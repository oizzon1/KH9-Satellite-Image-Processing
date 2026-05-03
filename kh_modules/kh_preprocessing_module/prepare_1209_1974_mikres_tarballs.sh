#!/usr/bin/env bash
# prepare_1209_1974_mikres_tarballs.sh
# Creates tgz archives for the 1209_1974_mikres Pella-Pieria-Imathia images,
# and adds symlinks to the project tgz dir.

set -euo pipefail

SRC_DIR="/mnt/d/Work/KH9_BaseMaps_GR/KH9_RAW_Images/IMAGES_PELLA_PIERIA_IMATHIA/1209_1974_mikres"
DEST_WIN="/mnt/d/Work/KH9_BaseMaps_GR/KH9_RAW_Images/IMAGES_PELLA_PIERIA_IMATHIA"
PROJECT_TGZ="/home/developer/KH_Sat_Imgery_Processing/data/images/tgz"

# Only the 12 images that need tarballing (A020-A025 already done)
IMAGES=(
    D3C1209-200292A017 D3C1209-200292A018 D3C1209-200292A019
    D3C1209-200292F016 D3C1209-200292F017 D3C1209-200292F018
    D3C1209-200292F019 D3C1209-200292F020 D3C1209-200292F021
    D3C1209-200292F022 D3C1209-200292F023 D3C1209-200292F024
)

ok=0
fail=0
skip=0

echo "=== Pella-Pieria-Imathia 1209/1974 mikres tarball preparation ==="
echo "Source :  $SRC_DIR"
echo "Windows:  $DEST_WIN"
echo "Project:  $PROJECT_TGZ"
echo ""

for img in "${IMAGES[@]}"; do
    tgz_path="$DEST_WIN/${img}.tgz"
    src_path="$SRC_DIR/$img"

    echo "────────────────────────────────────────"
    echo "▶  $img"

    if [[ -f "$tgz_path" ]]; then
        echo "   ⚠️  tgz already exists, skipping tar step"
        ((skip+=1)) || true
    else
        if [[ ! -d "$src_path" ]]; then
            echo "   ❌  Source dir not found: $src_path"
            ((fail+=1)) || true
            continue
        fi
        echo "   🗜  Creating ${img}.tgz (this takes a while)..."
        if tar -czf "$tgz_path" -C "$src_path" .; then
            SIZE=$(du -sh "$tgz_path" | cut -f1)
            echo "   ✅  Archive created: $SIZE"
            ((ok+=1)) || true
        else
            echo "   ❌  tar failed for $img"
            rm -f "$tgz_path"
            ((fail+=1)) || true
            continue
        fi
    fi

    # Create project symlink
    link="$PROJECT_TGZ/${img}.tgz"
    if [[ -L "$link" ]]; then
        echo "   --  Project symlink already exists"
    elif [[ -f "$link" ]]; then
        echo "   --  Project tgz file already exists (not a symlink)"
    else
        ln -s "$tgz_path" "$link"
        echo "   ✅  Symlink created in project tgz dir"
    fi
done

echo ""
echo "=== Done. ✅ created=$ok ⚠️ skipped=$skip ❌ failed=$fail ==="
