#!/bin/bash
# ============================================================
# TRELLIS2 ROCm Extension Builder
# Run this inside WSL2 Ubuntu 24.04
# Usage: bash build_extensions.sh [cumesh|flexgemm|ovoxel|all]
# ============================================================
set -euo pipefail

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

BUILD_DIR=~/trellis2_build
TRELLIS_NODE=~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2

PIP="pip install --no-build-isolation --break-system-packages"

# ── Helper ───────────────────────────────────────────────────
info()  { echo "[INFO]  $*"; }
ok()    { echo "[OK]    $*"; }
fail()  { echo "[FAIL]  $*"; exit 1; }

# ============================================================
# CuMesh
# ============================================================
build_cumesh() {
    info "=== Building CuMesh ==="
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    rm -rf CuMesh
    git clone --recursive https://github.com/JeffreyXiang/CuMesh.git
    cd CuMesh

    # ── Patch 1: dtypes.cuh — add __host__ to all device methods ──
    # hipcub::DeviceSegmentedReduce needs to construct Vec3f on host
    sed -i 's/__device__ __forceinline__/__host__ __device__ __forceinline__/g' src/dtypes.cuh
    info "dtypes.cuh: __device__ → __host__ __device__ ($(grep -c '__host__ __device__' src/dtypes.cuh) occurrences)"

    # ── Patch 2: clean_up.cu — thrust::sort_by_key instead of
    #    cub::DeviceRadixSort::SortPairs with int3_decomposer
    #    (hipcub does not support custom decomposers)
    python3 - << 'PYEOF'
with open('src/clean_up.cu', 'r') as f:
    content = f.read()

# Add thrust includes
content = content.replace(
    '#include <cub/cub.cuh>',
    '#include <cub/cub.cuh>\n#include <thrust/device_ptr.h>\n#include <thrust/sort.h>'
)

# Replace int3_decomposer struct
old_struct = '''struct int3_decomposer
{
    __host__ __device__ ::cuda::std::tuple<int&, int&, int&> operator()(int3& key) const
    {
        return {key.x, key.y, key.z};
    }
};'''
new_struct = '''struct int3_comparator
{
    __host__ __device__ bool operator()(const int3& a, const int3& b) const
    {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.z < b.z;
    }
};'''
content = content.replace(old_struct, new_struct)

# Replace SortPairs with thrust::sort_by_key
old_sort = '''    // Sort all faces globally by their sorted vertex indices
    size_t temp_storage_bytes = 0;
    int *cu_sorted_face_indices;
    CUDA_CHECK(cudaMalloc(&cu_sorted_face_indices, F * sizeof(int)));
    arange_kernel<<<(F+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE>>>(cu_sorted_face_indices, F);
    CUDA_CHECK(cudaGetLastError());

    int *cu_sorted_indices_output;
    int3 *cu_sorted_faces_output;
    CUDA_CHECK(cudaMalloc(&cu_sorted_indices_output, F * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&cu_sorted_faces_output, F * sizeof(int3)));

    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, temp_storage_bytes,
        cu_sorted_faces, cu_sorted_faces_output,
        cu_sorted_face_indices, cu_sorted_indices_output,
        F,
        int3_decomposer{}
    ));
    this->cub_temp_storage.resize(temp_storage_bytes);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        this->cub_temp_storage.ptr, temp_storage_bytes,
        cu_sorted_faces, cu_sorted_faces_output,
        cu_sorted_face_indices, cu_sorted_indices_output,
        F,
        int3_decomposer{}
    ));
    CUDA_CHECK(cudaFree(cu_sorted_faces));
    CUDA_CHECK(cudaFree(cu_sorted_face_indices));'''

new_sort = '''    // Sort all faces globally by their sorted vertex indices
    // Note: thrust::sort_by_key used instead of cub::DeviceRadixSort::SortPairs
    // because hipcub does not support custom decomposers (ROCm limitation)
    int *cu_sorted_face_indices;
    CUDA_CHECK(cudaMalloc(&cu_sorted_face_indices, F * sizeof(int)));
    arange_kernel<<<(F+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE>>>(cu_sorted_face_indices, F);
    CUDA_CHECK(cudaGetLastError());

    int3 *cu_sorted_faces_output;
    int  *cu_sorted_indices_output;
    CUDA_CHECK(cudaMalloc(&cu_sorted_faces_output,   F * sizeof(int3)));
    CUDA_CHECK(cudaMalloc(&cu_sorted_indices_output, F * sizeof(int)));

    // Sort in-place using thrust, then copy to output buffers
    thrust::sort_by_key(
        thrust::device,
        thrust::device_ptr<int3>(cu_sorted_faces),
        thrust::device_ptr<int3>(cu_sorted_faces + F),
        thrust::device_ptr<int>(cu_sorted_face_indices),
        int3_comparator{}
    );
    CUDA_CHECK(cudaMemcpy(cu_sorted_faces_output,   cu_sorted_faces,        F * sizeof(int3), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(cu_sorted_indices_output, cu_sorted_face_indices, F * sizeof(int),  cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(cu_sorted_faces));
    CUDA_CHECK(cudaFree(cu_sorted_face_indices));'''

assert old_sort in content, "SortPairs pattern not found — check CuMesh version"
content = content.replace(old_sort, new_sort)

with open('src/clean_up.cu', 'w') as f:
    f.write(content)
print("clean_up.cu patched: int3_decomposer -> thrust::sort_by_key")
PYEOF

    # ── Patch 3: setup.py — remove --extended-lambda from cubvh HIP build ──
    # --extended-lambda is nvcc-only; hipcc/clang++ rejects it
    python3 - << 'PYEOF'
with open('setup.py', 'r') as f:
    content = f.read()

old = '''            "nvcc": nvcc_flags + [
                # The following definitions must be undefined
                # since we need half-precision operation.
                "--extended-lambda",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],'''

new = '''            "nvcc": nvcc_flags + ([] if IS_HIP else ["--extended-lambda"]) + [
                # The following definitions must be undefined
                # since we need half-precision operation.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],'''

assert old in content, "--extended-lambda pattern not found in setup.py — check CuMesh version"
content = content.replace(old, new)

with open('setup.py', 'w') as f:
    f.write(content)
print("setup.py patched: --extended-lambda guarded by IS_HIP")
PYEOF

    # ── Build ──────────────────────────────────────────────────
    $PIP . 2>&1 | tee ~/trellis2_build/cumesh_build.log
    # Test from ~ to avoid local source dir shadowing the installed package
    cd ~ && python3 -c "import cumesh; print('[OK] cumesh:', cumesh.__file__)"
    ok "CuMesh installed successfully"
}

# ============================================================
# FlexGEMM
# ============================================================
build_flexgemm() {
    info "=== Building FlexGEMM ==="
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    rm -rf FlexGEMM
    git clone https://github.com/JeffreyXiang/FlexGEMM.git
    cd FlexGEMM

    # ── Patch 1: tl.dot input_precision='tf32' → 'ieee' (ROCm Triton only supports 'ieee') ──
    find . -path '*/triton/spconv/*.py' | xargs grep -l 'input_precision' | \
        xargs sed -i "s/input_precision='tf32' if allow_tf32 else 'ieee'/input_precision='ieee'/g"
    info "FlexGEMM: patched tl.dot tf32→ieee in $(find . -path '*/triton/spconv/*.py' | xargs grep -l 'input_precision' 2>/dev/null | wc -l) files"

    # ── Patch 2: grid_sample/config.py — add AMD hip platform section with num_stages=1 ──
    # Without this, the default NVIDIA configs (implicit num_stages=3) cause
    # hipErrorInvalidConfiguration when the autotuner benchmarks them on AMD.
    cat > flex_gemm/kernels/triton/grid_sample/config.py << 'PEOF'
import triton
from ..utils import get_autotune_config


autotune_config = get_autotune_config(
    platform={
        'hip': [
            triton.Config({'BM': 4,  'BK': 32, 'waves_per_eu': 2}, num_warps=2, num_stages=1),
            triton.Config({'BM': 2,  'BK': 64, 'waves_per_eu': 2}, num_warps=2, num_stages=1),
            triton.Config({'BM': 8,  'BK': 16, 'waves_per_eu': 2}, num_warps=2, num_stages=1),
            triton.Config({'BM': 16, 'BK': 8,  'waves_per_eu': 2}, num_warps=2, num_stages=1),
            triton.Config({'BM': 4,  'BK': 16, 'waves_per_eu': 2}, num_warps=2, num_stages=1),
            triton.Config({'BM': 8,  'BK': 8,  'waves_per_eu': 2}, num_warps=2, num_stages=1),
        ],
    },
    default=[
        triton.Config({'BM': 4,   'BK': 64}, num_warps=2),
        triton.Config({'BM': 2,   'BK': 64}, num_warps=2),
        triton.Config({'BM': 1,   'BK': 64}, num_warps=2),
        triton.Config({'BM': 8,   'BK': 32}, num_warps=2),
        triton.Config({'BM': 4,   'BK': 32}, num_warps=2),
        triton.Config({'BM': 2,   'BK': 32}, num_warps=2),
        triton.Config({'BM': 16,  'BK': 16}, num_warps=2),
        triton.Config({'BM': 8,   'BK': 16}, num_warps=2),
        triton.Config({'BM': 4,   'BK': 16}, num_warps=2),
        triton.Config({'BM': 32,  'BK': 8 }, num_warps=2),
        triton.Config({'BM': 16,  'BK': 8 }, num_warps=2),
        triton.Config({'BM': 8,   'BK': 8 }, num_warps=2),
    ]
)
PEOF
    info "FlexGEMM: patched grid_sample/config.py with AMD hip section (num_stages=1)"

    # ── Patch 3: grid_sample indice_weighed_sum_fwd — PyTorch fallback for HIP ──
    # Even with num_stages=1, Triton still raises hipErrorInvalidConfiguration on
    # RDNA3 (gfx1100/gfx1151). The function is also called from pbr_mesh_renderer
    # (preview) and postprocess (GLB export). Replace with pure PyTorch:
    # indices is torch.uint32 with 0xffffffff sentinel; cast to int64 first because
    # torch.uint32 does not support clamp() on HIP. 0xffffffff -> 4294967295 in int64
    # which is always >= N, so the mask correctly excludes all invalid neighbors.
    cat >> flex_gemm/kernels/triton/grid_sample/indice_weighed_sum_fwd.py << 'PEOF'


# HIP/ROCm: pure PyTorch fallback — Triton hipErrorInvalidConfiguration on RDNA3.
# indices is torch.uint32; 0xffffffff sentinel. Cast to int64 (uint32 clamp not in HIP).
if getattr(torch.version, 'hip', None) is not None:
    def indice_weighed_sum_fwd(input, indices, weight):  # noqa: F811
        N, C = input.shape
        M, V = indices.shape
        idx  = indices.long()                # uint32->int64; 0xffffffff->4294967295
        mask = (idx < N)                     # valid neighbor mask [M,V]
        safe = idx.clamp(0, N - 1)          # safe gather indices
        gathered = input[safe.view(-1)].view(M, V, C)
        w = weight.float().unsqueeze(-1) * mask.float().unsqueeze(-1)
        return (gathered.float() * w).sum(dim=1).to(input.dtype)
PEOF
    info "FlexGEMM: patched indice_weighed_sum_fwd.py with PyTorch HIP fallback (int64 cast)"

    # ── Patch 4: grid_sample.py — manual trilinear for HIP (no compiled kernels) ──
    # All HIP compiled grid_sample kernels (hashmap_build/lookup) fail with
    # hipErrorInvalidConfiguration on RDNA3. Replace with pure PyTorch manual
    # trilinear interpolation (8-corner gather + weighted sum).
    # Note: F.grid_sample was tried first but hangs on HIP with large L (2M+ points).
    python3 - << 'PYEOF'
path = 'flex_gemm/ops/grid_sample/grid_sample.py'
with open(path, 'r') as f:
    content = f.read()
old = '    return GridSample3dFunction.apply(feats, coords, shape, grid, mode)'
new = '''    if getattr(torch.version, 'hip', None) is not None:
        # Manual trilinear interpolation — avoids all HIP compiled kernels.
        # F.grid_sample was tried but hangs on HIP with large L (2M+ sample points).
        # Uses 8-corner advanced-index lookups + weighted sum instead.
        _C, _W, _H, _D = shape[-4:]
        _B, _L = grid.shape[:2]
        _dense = feats.new_zeros(_B, _C, _W, _H, _D)
        _bi = coords[:, 0].long().clamp(0, _B - 1)
        _xi = coords[:, 1].long().clamp(0, _W - 1)
        _yi = coords[:, 2].long().clamp(0, _H - 1)
        _zi = coords[:, 3].long().clamp(0, _D - 1)
        _dense[_bi, :, _xi, _yi, _zi] = feats.float()
        _gx = grid[0, :, 0].float().clamp(0, _W - 1 - 1e-6)
        _gy = grid[0, :, 1].float().clamp(0, _H - 1 - 1e-6)
        _gz = grid[0, :, 2].float().clamp(0, _D - 1 - 1e-6)
        _x0 = _gx.floor().long()
        _y0 = _gy.floor().long()
        _z0 = _gz.floor().long()
        _x1 = (_x0 + 1).clamp(max=_W - 1)
        _y1 = (_y0 + 1).clamp(max=_H - 1)
        _z1 = (_z0 + 1).clamp(max=_D - 1)
        _fx = (_gx - _x0.float()).unsqueeze(0)
        _fy = (_gy - _y0.float()).unsqueeze(0)
        _fz = (_gz - _z0.float()).unsqueeze(0)
        _d = _dense[0].float()
        _c000 = _d[:, _x0, _y0, _z0]
        _c001 = _d[:, _x0, _y0, _z1]
        _c010 = _d[:, _x0, _y1, _z0]
        _c011 = _d[:, _x0, _y1, _z1]
        _c100 = _d[:, _x1, _y0, _z0]
        _c101 = _d[:, _x1, _y0, _z1]
        _c110 = _d[:, _x1, _y1, _z0]
        _c111 = _d[:, _x1, _y1, _z1]
        _out = (_c000 * (1-_fx) * (1-_fy) * (1-_fz) +
                _c001 * (1-_fx) * (1-_fy) * _fz +
                _c010 * (1-_fx) * _fy * (1-_fz) +
                _c011 * (1-_fx) * _fy * _fz +
                _c100 * _fx * (1-_fy) * (1-_fz) +
                _c101 * _fx * (1-_fy) * _fz +
                _c110 * _fx * _fy * (1-_fz) +
                _c111 * _fx * _fy * _fz)
        return _out.t().unsqueeze(0).to(feats.dtype)
    return GridSample3dFunction.apply(feats, coords, shape, grid, mode)'''
if old not in content:
    print('WARNING: grid_sample.py patch target not found — skipping')
elif new in content:
    print('grid_sample.py already patched')
else:
    with open(path, 'w') as f:
        f.write(content.replace(old, new))
    print('grid_sample.py patched OK')
PYEOF
    info "FlexGEMM: patched grid_sample.py — HIP uses manual trilinear (no compiled kernels)"

    $PIP . 2>&1 | tee ~/trellis2_build/flexgemm_build.log
    ok "FlexGEMM installed successfully"
    # Note: 'import flex_gemm' at module level calls torch.cuda.get_device_name()
    # which requires HSA_ENABLE_DXG_DETECTION=1 and an active GPU.
    # The import will fail without GPU access, which is expected in a build-only context.
}

# ============================================================
# o-voxel
# ============================================================
build_ovoxel() {
    info "=== Building o-voxel ==="
    OVOXEL_SRC="$TRELLIS_NODE/o-voxel"
    if [ ! -d "$OVOXEL_SRC" ]; then
        fail "o-voxel source not found at $OVOXEL_SRC"
    fi

    # ── Patch 1: install real Eigen3 ───────────────────────────
    # third_party/eigen contains pybind11 stubs, NOT the Eigen math library
    if ! dpkg -l libeigen3-dev 2>/dev/null | grep -q '^ii'; then
        info "Installing libeigen3-dev..."
        sudo apt-get install -y libeigen3-dev
    fi

    # ── Patch 2: fix Eigen include path in setup.py ────────────
    cd "$OVOXEL_SRC"
    [ ! -f setup.py.orig ] && cp setup.py setup.py.orig
    sed -i 's|os.path.join(ROOT, "third_party/eigen")|"/usr/include/eigen3"|g' setup.py
    grep -q '/usr/include/eigen3' setup.py || fail "Eigen path patch failed"

    # ── Build ──────────────────────────────────────────────────
    # --no-deps: pyproject.toml lists cumesh/flex_gemm as git deps; skip
    #            rebuilding them — both are already installed with ROCm patches.
    # .cu -> .hip conversion is handled automatically by ROCm's CUDAExtension.
    $PIP . --no-deps 2>&1 | tee ~/trellis2_build/ovoxel_build.log
    ok "o-voxel installed successfully"
    info "Note: 'import o_voxel' requires GPU (HSA_ENABLE_DXG_DETECTION=1)"
    info "      flex_gemm calls torch.cuda.get_device_name() at import time."
}

# ============================================================
# Main
# ============================================================
TARGET="${1:-all}"
case "$TARGET" in
    cumesh)   build_cumesh   ;;
    flexgemm) build_flexgemm ;;
    ovoxel)   build_ovoxel   ;;
    all)
        build_cumesh
        build_flexgemm
        build_ovoxel
        ok "=== All extensions built ==="
        ;;
    *)
        echo "Usage: $0 [cumesh|flexgemm|ovoxel|all]"
        exit 1
        ;;
esac
