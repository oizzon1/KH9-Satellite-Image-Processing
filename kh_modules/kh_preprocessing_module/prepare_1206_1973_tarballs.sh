#!/usr/bin/env bash
# prepare_1206_1973_tarballs.sh
# Creates tgz archives for the 1206_1973 Pella-Pieria-Imathia images,
# copies metadata to the Windows parent dir, and adds symlinks to the project tgz dir.

set -euo pipefail

SRC_DIR="/mnt/d/Work/KH9_BaseMaps_GR/KH9_RAW_Images/IMAGES_PELLA_PIERIA_IMATHIA/1206_1973"
DEST_WIN="/mnt/d/Work/KH9_BaseMaps_GR/KH9_RAW_Images/IMAGES_PELLA_PIERIA_IMATHIA"
PROJECT_TGZ="/home/developer/KH_Sat_Imgery_Processing/data/images/tgz"
PROJECT_META="/home/developer/KH_Sat_Imgery_Processing/data/aux_files/metadata"

IMAGES=(
    D3C1206-400523A052 D3C1206-400523A053 D3C1206-400523A054
    D3C1206-400523A055 D3C1206-400523A056 D3C1206-400523A057
    D3C1206-400523A058 D3C1206-400523A059 D3C1206-400523A060
    D3C1206-400523F051 D3C1206-400523F052 D3C1206-400523F053
    D3C1206-400523F054 D3C1206-400523F055 D3C1206-400523F056
    D3C1206-400523F057 D3C1206-400523F058 D3C1206-400523F059
)

ok=0
fail=0
skip=0

echo "=== Pella-Pieria-Imathia 1206/1973 tarball preparation ==="
echo "Source :  $SRC_DIR"
echo "Windows:  $DEST_WIN"
echo "Project:  $PROJECT_TGZ"
echo ""

for img in "${IMAGES[@]}"; do
    tgz_path="$DEST_WIN/${img}.tgz"
    src_path="$SRC_DIR/$img"

    echo "────────────────────────────────────────"
    echo "▶  $img"

    # --- 1. Create tgz archive if not already present ---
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

    # --- 2. Copy metadata to Windows parent dir ---
    meta_src="$PROJECT_META/${img}.txt"
    meta_dst="$DEST_WIN/${img}.txt"
    if [[ -f "$meta_src" && ! -f "$meta_dst" ]]; then
        cp "$meta_src" "$meta_dst"
        echo "   ✅  Metadata copied to Windows"
    elif [[ -f "$meta_dst" ]]; then
        echo "   --  Metadata already in Windows dir"
    else
        echo "   ⚠️  Metadata not found: $meta_src"
    fi

    # --- 3. Create symlink in project tgz dir ---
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
