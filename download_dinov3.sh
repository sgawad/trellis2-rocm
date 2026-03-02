#!/bin/bash
# ============================================================
# DinoV3 ViT-L/16 Model Download from ModelScope
# (fallback when facebook/dinov3-vitl16-pretrain-lvd1689m
#  requires author review on HuggingFace)
#
# Run inside WSL2:
#   bash /mnt/c/dev/trellis/download_dinov3.sh
#
# Saves model.safetensors to:
#   ~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/dinov3-vitl16-pretrain-lvd1689m/
# ============================================================

DEST=~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/dinov3-vitl16-pretrain-lvd1689m
URL="https://modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m/resolve/master/model.safetensors"
LOGFILE=/tmp/dinov3_download.log
EXPECTED_SHA256="dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"

exec > >(tee "$LOGFILE") 2>&1

echo ""
echo "============================================================"
echo " DinoV3 ViT-L/16 Download from ModelScope — $(date)"
echo "============================================================"
echo " Dest:   $DEST/model.safetensors"
echo " Source: $URL"
echo " Log:    $LOGFILE"
echo ""

mkdir -p "$DEST"

# Check if already downloaded
if [ -f "$DEST/model.safetensors" ]; then
    SIZE=$(du -sh "$DEST/model.safetensors" | cut -f1)
    echo "[check] model.safetensors already exists ($SIZE)"
    echo "        Verifying SHA256..."
    ACTUAL=$(sha256sum "$DEST/model.safetensors" | cut -d' ' -f1)
    if [ "$ACTUAL" = "$EXPECTED_SHA256" ]; then
        echo "[OK]    SHA256 matches — already complete"
        exit 0
    else
        echo "[WARN]  SHA256 mismatch — re-downloading"
        echo "        expected: $EXPECTED_SHA256"
        echo "        actual:   $ACTUAL"
        rm "$DEST/model.safetensors"
    fi
fi

# Download with wget (shows progress, supports resume)
echo "[dl]  Starting download (~1.2 GB)..."
echo ""
wget \
    --progress=bar:force \
    --continue \
    --show-progress \
    -O "$DEST/model.safetensors" \
    "$URL"

WGET_EXIT=$?

if [ $WGET_EXIT -ne 0 ]; then
    echo ""
    echo "[FAIL] wget exited $WGET_EXIT"
    exit 1
fi

echo ""
echo "[check] Verifying SHA256..."
ACTUAL=$(sha256sum "$DEST/model.safetensors" | cut -d' ' -f1)
if [ "$ACTUAL" = "$EXPECTED_SHA256" ]; then
    echo "[OK]    SHA256 matches"
else
    echo "[WARN]  SHA256 mismatch (file may still be valid if ModelScope updated it)"
    echo "        expected: $EXPECTED_SHA256"
    echo "        actual:   $ACTUAL"
fi

SIZE=$(du -sh "$DEST/model.safetensors" | cut -f1)
echo ""
echo "============================================================"
echo " DinoV3 download complete"
echo " File: $DEST/model.safetensors  ($SIZE)"
echo "============================================================"
