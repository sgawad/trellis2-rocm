#!/bin/bash
# ============================================================
# TRELLIS2 Gradio Web Demo Launcher
# Run inside WSL2:
#   bash /mnt/c/dev/trellis/launch_demo.sh
#
# Opens a local Gradio web UI at http://localhost:7860
# Uses the same models/extensions as ComfyUI — no duplication.
# ============================================================
set -euo pipefail

export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100
export HIPCC_COMPILE_FLAGS_APPEND="--offload-arch=gfx1100"
export HIP_AMDGCN_TARGET=gfx1100
export GPU_ARCHS=gfx1100
export LIBRARY_PATH=/opt/rocm-7.2.0/lib
export LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib
export PATH=/opt/rocm-7.2.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export ATTN_BACKEND=sdpa
export SPARSE_ATTN_BACKEND=sdpa

echo ""
echo "============================================================"
echo " TRELLIS2 Gradio Demo — $(date)"
echo "============================================================"
echo ""

# ── Install gradio if missing ────────────────────────────────
if ! python3 -c "import gradio" 2>/dev/null; then
    echo "[setup] Installing Gradio..."
    pip install --break-system-packages "gradio>=5.0"
fi
GRADIO_VER=$(python3 -c "import gradio; print(gradio.__version__)")
echo "[OK]    gradio $GRADIO_VER"

# ── Check openexr runtime lib ────────────────────────────────
if ! python3 -c "import cv2; assert cv2.imread.__module__" 2>/dev/null; then
    echo "[setup] Installing OpenEXR libs..."
    sudo apt-get install -y libopenexr-dev
fi

# ── Launch ───────────────────────────────────────────────────
echo ""
echo "[demo]  Open http://localhost:7860 in your browser"
echo "[demo]  Ctrl+C to stop"
echo ""
python3 /mnt/c/dev/trellis/start_demo.py
