#!/bin/bash
# ============================================================
# TRELLIS2 Model Downloader
# Run inside WSL2:
#   bash /mnt/c/dev/trellis/download_models.sh
#
# Prerequisites:
#   1. Accept DinoV3 license at:
#      https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
#   2. Log in: huggingface-cli login
#
# Downloads:
#   - microsoft/TRELLIS.2-4B     (~16 GB) → ~/ComfyUI/models/TRELLIS.2-4B
#   - facebook/dinov3-vitl16-... (~1.1GB) → facebookresearch/dinov3-vitl16.../
#   - briaai/RMBG-2.0            (~180MB) → facebookresearch/RMBG/
# ============================================================

COMFYUI=~/ComfyUI
TRELLIS_NODE="$COMFYUI/custom_nodes/ComfyUI_TRELLIS2_SM"
LOG=/tmp/model_download.log

exec > >(tee "$LOG") 2>&1

echo ""
echo "============================================================"
echo " TRELLIS2 Model Download  —  $(date)"
echo "============================================================"
echo ""

# ── Check HF login ───────────────────────────────────────────
echo "[check] Verifying HuggingFace login..."
HF_USER=$(python3 -c "from huggingface_hub import whoami; print(whoami()['name'])" 2>/dev/null)
if [ -z "$HF_USER" ]; then
    echo ""
    echo "[FAIL] Not logged in to HuggingFace."
    echo "       Run:  python3 -c \"from huggingface_hub import login; login()\""
    echo "       Then re-run this script."
    exit 1
fi
echo "       Logged in as: $HF_USER"
echo ""

# ── Downloader function ──────────────────────────────────────
download_model() {
    local repo_id="$1"
    local local_dir="$2"
    local ignore_patterns="${3:-}"   # optional space-separated patterns to exclude

    echo "------------------------------------------------------------"
    echo "[download] $repo_id"
    echo "        -> $local_dir"
    echo ""

    mkdir -p "$local_dir"

    python3 - "$repo_id" "$local_dir" "$ignore_patterns" << 'PYEOF'
import sys
from huggingface_hub import snapshot_download

repo_id   = sys.argv[1]
local_dir = sys.argv[2]
ignore_raw = sys.argv[3] if len(sys.argv) > 3 else ""
ignore = [p for p in ignore_raw.split() if p]

try:
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=ignore if ignore else None,
    )
    print(f"  Done: {path}")
except Exception as e:
    print(f"  ERROR: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF

    if [ $? -ne 0 ]; then
        echo "[FAIL] Download failed for $repo_id"
        echo "       If gated: accept license at https://huggingface.co/$repo_id"
        return 1
    fi
    echo ""
}

# ── 1. TRELLIS.2-4B ─────────────────────────────────────────
# Not gated. ~16GB (8 × safetensors + pipeline.json files)
download_model \
    "microsoft/TRELLIS.2-4B" \
    "$COMFYUI/models/TRELLIS.2-4B" \
    "*.onnx *.bin"   # skip onnx/bin variants, keep .safetensors

# ── 2. DinoV3 ───────────────────────────────────────────────
# gated=manual — MUST accept license first at:
#   https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
# Downloads model.safetensors + config files to the facebookresearch dir
# (node auto-detects this local path when a dino ckpt is selected in ComfyUI)
download_model \
    "facebook/dinov3-vitl16-pretrain-lvd1689m" \
    "$TRELLIS_NODE/facebookresearch/dinov3-vitl16-pretrain-lvd1689m" \
    "*.bin"   # skip pytorch_model.bin, keep .safetensors

# ── 3. RMBG-2.0 ─────────────────────────────────────────────
# gated=auto. Downloads model.safetensors (~180MB).
# BiRefNet_config.py / birefnet.py / config.json already present in node.
download_model \
    "briaai/RMBG-2.0" \
    "$TRELLIS_NODE/facebookresearch/RMBG" \
    "*.onnx *.bin *.png"   # skip onnx variants and images, keep .safetensors

# ── Summary ──────────────────────────────────────────────────
echo "============================================================"
echo " Download complete. Verifying..."
echo ""

check_file() {
    local path="$1"
    local label="$2"
    if ls "$path" 2>/dev/null | grep -q '.'; then
        echo "  [OK] $label"
        du -sh "$path" 2>/dev/null | awk '{print "       size:", $1}'
    else
        echo "  [!!] $label — MISSING: $path"
    fi
}

check_file "$COMFYUI/models/TRELLIS.2-4B/ckpts/*.safetensors"         "TRELLIS.2-4B weights"
check_file "$TRELLIS_NODE/facebookresearch/dinov3-vitl16-pretrain-lvd1689m/model.safetensors" "DinoV3 weights"
check_file "$TRELLIS_NODE/facebookresearch/RMBG/model.safetensors"    "RMBG-2.0 weights"

echo ""
echo " In ComfyUI, set the TRELLIS model repo field to:"
echo "   $COMFYUI/models/TRELLIS.2-4B"
echo ""
echo " Log: $LOG"
echo "============================================================"
