#!/bin/bash
# ============================================================
# o-voxel ROCm Build Script
# Run inside WSL2:
#   bash /mnt/c/dev/trellis/build_ovoxel.sh
#
# Prerequisites (already built):
#   - cumesh   (built from /tmp/trellis2_build/CuMesh)
#   - flex_gemm (built from /tmp/trellis2_build/FlexGEMM)
#
# Log: /tmp/ovoxel_build.log
# ============================================================

LOG=/tmp/ovoxel_build.log
OVOXEL=~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/o-voxel

exec > >(tee "$LOG") 2>&1

echo ""
echo "============================================================"
echo " o-voxel ROCm Build  —  $(date)"
echo "============================================================"
echo "Log: $LOG"
echo ""

# ── Environment ─────────────────────────────────────────────
export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100
export HIPCC_COMPILE_FLAGS_APPEND="--offload-arch=gfx1100"
export HIP_AMDGCN_TARGET=gfx1100
export GPU_ARCHS=gfx1100
export LIBRARY_PATH=/opt/rocm-7.2.0/lib
export LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib
export PATH=/opt/rocm-7.2.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# ── Step 1: Install Eigen via apt ───────────────────────────
echo "[1/3] Installing Eigen3..."
if dpkg -l libeigen3-dev 2>/dev/null | grep -q '^ii'; then
    echo "      already installed — skipping"
else
    sudo apt-get install -y libeigen3-dev
fi
# Verify
if [ ! -f /usr/include/eigen3/Eigen/Dense ]; then
    echo "[FAIL] Eigen3 not found at /usr/include/eigen3/Eigen/Dense"
    exit 1
fi
echo "      Eigen3 at /usr/include/eigen3"

# ── Step 2: Patch setup.py ──────────────────────────────────
echo ""
echo "[2/3] Patching o-voxel setup.py..."
cd "$OVOXEL"

# Backup on first run only
[ ! -f setup.py.orig ] && cp setup.py setup.py.orig

# Fix Eigen include path (third_party/eigen is wrong — it contains pybind11 stubs)
sed -i 's|os.path.join(ROOT, "third_party/eigen")|"/usr/include/eigen3"|g' setup.py

# Verify patch
if grep -q '/usr/include/eigen3' setup.py; then
    echo "      Eigen path fixed -> /usr/include/eigen3"
else
    echo "[FAIL] Eigen path patch failed"
    cat setup.py | grep -A2 'include_dirs'
    exit 1
fi

# Note: .cu -> .hip conversion is handled automatically by ROCm's CUDAExtension.
# No sources patch needed.

# ── Step 3: Build ───────────────────────────────────────────
echo ""
echo "[3/3] Building o_voxel (may take a few minutes)..."
echo ""

# --no-deps: skip rebuilding cumesh/flex_gemm from upstream git URLs.
#            Both are already installed with ROCm patches applied.
pip install -e . \
    --no-build-isolation \
    --break-system-packages \
    --no-deps

BUILD_EXIT=$?

echo ""
if [ $BUILD_EXIT -eq 0 ]; then
    echo "============================================================"
    echo " BUILD SUCCEEDED"
    echo ""
    echo " Note: 'import o_voxel' requires an active GPU session"
    echo " (HSA_ENABLE_DXG_DETECTION=1 + HSA_OVERRIDE_GFX_VERSION=11.0.0)"
    echo " because flex_gemm calls torch.cuda.get_device_name() at import."
    echo "============================================================"
else
    echo "[FAIL] pip install exited $BUILD_EXIT"
    echo "Last 30 lines:"
    tail -30 "$LOG"
    exit 1
fi
