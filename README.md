# TRELLIS2 ROCm — AMD Strix Halo / WSL2

Get Microsoft [TRELLIS2](https://github.com/microsoft/TRELLIS) (image-to-3D AI) running on an
**AMD Ryzen AI Max+ 395 (Strix Halo / gfx1151)** under Windows 11 + WSL2, using ROCm 7.2.

This repo collects every patch, workaround, and build script needed to make it work.
It is based on the excellent prior work by
[Mateusz-Dera/TRELLIS.2-ROCm](https://github.com/Mateusz-Dera/TRELLIS.2-ROCm) and
[CalebisGross/TRELLIS-AMD](https://github.com/CalebisGross/TRELLIS-AMD).

---

## Hardware / Software

| | |
|---|---|
| CPU/GPU | AMD Ryzen AI Max+ 395 (Strix Halo) |
| GPU ID | gfx1151 (Radeon 8060S) — iGPU, unified 128 GB |
| OS | Windows 11 + WSL2 Ubuntu 24.04 |
| ROCm | 7.2 userspace (no DKMS — WSL2 uses Windows kernel) |
| PyTorch | 2.9.1+rocm7.2 (AMD official wheels, **not** pytorch.org) |

> **gfx1151 is not on ROCm's official support list.**
> We use `HSA_OVERRIDE_GFX_VERSION=11.0.0` at runtime to treat it as gfx1100 (RDNA3).

---

## Prerequisites

These steps must be completed before using this repo:

1. **WSL2 + Ubuntu 24.04** installed and working
2. **ROCm 7.2 userspace** installed in WSL2:
   ```bash
   # Add AMD ROCm repo and install
   sudo apt install rocm-hip-sdk rocm-dev
   ```
3. **librocdxg** built and installed (WSL2 GPU bridge for Strix Halo):
   ```bash
   git clone https://github.com/ROCm/librocdxg
   cd librocdxg && mkdir build && cd build
   cmake .. && make -j$(nproc) && sudo make install
   ```
4. **PyTorch 2.9.1+rocm7.2** from AMD wheels:
   ```bash
   pip install torch torchvision --index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/ --break-system-packages
   ```
5. **ComfyUI** installed at `~/ComfyUI`
6. **ComfyUI_TRELLIS2_SM** node cloned into `~/ComfyUI/custom_nodes/`

---

## Quick Start

```bash
# 1. Clone this repo to Windows (accessible from WSL2 as /mnt/c/dev/trellis)
git clone <this-repo> C:\dev\trellis

# 2. Build all C++ extensions (CuMesh, FlexGEMM, o-voxel, nvdiffrec)
wsl -e bash -c "bash /mnt/c/dev/trellis/build_extensions.sh all"

# 3. Download models (~18 GB total)
wsl -e bash -c "bash /mnt/c/dev/trellis/download_models.sh"
# DinoV3 requires separate download (gated on HuggingFace — use ModelScope mirror):
wsl -e bash -c "bash /mnt/c/dev/trellis/download_dinov3.sh"

# 4. Apply all runtime patches to the installed packages
wsl -e bash -c "python3 /mnt/c/dev/trellis/apply_patches.sh"

# 5. Launch the Gradio demo
wsl -e bash -c "bash /mnt/c/dev/trellis/launch_demo.sh"
# Opens at http://localhost:7860
```

---

## What the Patches Fix

### Build-time patches (in `build_extensions.sh`)

| # | Problem | Fix |
|---|---------|-----|
| 1 | `--offload-arch=native` fails in WSL2 subprocess | Force `--offload-arch=gfx1100` |
| 2 | `-lamdhip64` not found by linker | Add `/opt/rocm-7.2.0/lib` to ldconfig |
| 3 | `c10/cuda/impl/cuda_cmake_macros.h` missing from ROCm wheel | Create stub header |
| 4 | Warp sync masks must be 64-bit in ROCm 7.2 | Replace `0xFFFFFFFF` → `0xFFFFFFFFFFFFFFFFULL` |
| 5 | `CUDAExtension` unavailable on ROCm | Replace with `CppExtension` |
| 6 | `hipcub::DeviceRadixSort` with decomposer not in ROCm | Replace with `thrust::sort_by_key` + comparator struct |
| 7 | nvdiffrast v0.4.0 HIP branch has unfixed bugs | Use CalebisGross/TRELLIS-AMD fork instead |
| 7b | FlexGEMM Triton uses `input_precision='tf32'` (NVIDIA-only) | Replace with `'ieee'` in all spconv kernels |
| 8 | Flash attention not available on ROCm | Set `ATTN_BACKEND=sdpa` + `SPARSE_ATTN_BACKEND=sdpa` |
| 9 | `transformers 4.56+` breaks RMBG-2.0 (3 API changes) | Patch `birefnet.py`; load locally via `LocalBiRefNet` |
| 10 | Pipeline `run()` expects feature dict, not PIL Image | Add `isinstance(image, dict)` check |
| FlexGEMM-1 | `num_stages=3` causes `hipErrorInvalidConfiguration` on RDNA3 | Add AMD hip section with `num_stages=1` to `grid_sample/config.py` |
| FlexGEMM-2 | Triton `indice_weighed_sum_fwd` fails on HIP (UInt32 + kernel error) | Replace Triton launcher with pure PyTorch gather+weighted sum |
| FlexGEMM-3 | `grid_sample_3d` (hashmap kernels) fail with `hipErrorInvalidConfiguration` | Replace with manual 8-corner trilinear interpolation |
| CuMesh-1 | `__device__` only on Vec3f/QEM methods (fails hipcc) | Add `__host__ __device__` |
| CuMesh-2 | `cub::DeviceRadixSort` with decomposer missing in ROCm | Replace with `thrust::sort_by_key` |
| CuMesh-3 | `--extended-lambda` breaks HIP builds | Guard with `if not IS_HIP` |

### Runtime patches (in `apply_patches.sh`)

| Patch script | What it fixes |
|---|---|
| `patch_postprocess_rast.py` | nvdiffrast `fineRasterKernel` outputs all-zero on RDNA3 → replaced with `uv_rasterizer.py` (pure PyTorch UV-space rasterizer) |
| `patch_postprocess_logging.py` | `to_glb()` ran silently with no feedback → adds real-time sub-step logging streamed to Gradio status log via thread+queue |
| `patch_glb_restart.py` | No way to retry GLB with different params → adds mesh caching (skip `decode_latent` on re-run) + Stop GLB button + Re-extract GLB button |
| `alpha_mode` fix (inline) | Glass/transparent objects render black → `alpha_mode='OPAQUE'` changed to auto-detect transparency and use `'BLEND'` |

---

## Gradio Demo

```
http://localhost:7860
```

**Workflow:**
1. Upload an image → **Preprocess** (background removal via RMBG-2.0)
2. Click **Generate** (DinoV3 features → TRELLIS inference → preview)
3. Click **Extract GLB** → downloads a textured `.glb` file

**Tips:**
- Start with **512** resolution for speed (~3 min generate + ~1 min GLB)
- **1024** uses cascade (2× shape sampling passes) — much slower
- After Extract GLB completes, use **Re-extract GLB** to retry with different Texture Size or Decimation Target — the mesh is cached so it's fast
- **Stop GLB** cancels a running extraction at the next checkpoint

---

## Model Paths (all local, no HuggingFace at runtime)

| Model | Size | Path |
|---|---|---|
| TRELLIS.2-4B | ~16 GB | `~/ComfyUI/models/TRELLIS.2-4B/` |
| RMBG-2.0 | ~180 MB | `~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/RMBG/` |
| DinoV3 ViT-L/16 | ~1.1 GB | `~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/dinov3-vitl16-pretrain-lvd1689m/` |

---

## Key Scripts

| File | Purpose |
|---|---|
| `build_extensions.sh` | Build CuMesh, FlexGEMM, o-voxel, nvdiffrec with all ROCm patches |
| `apply_patches.sh` | Apply all runtime patches to installed packages |
| `launch_demo.sh` | Launch the Gradio demo (sets env vars, installs gradio) |
| `start_demo.py` | Demo launcher — patches pipeline for local models + correct backends |
| `download_dinov3.sh` | Download DinoV3 from ModelScope mirror (SHA256 verified) |
| `download_models.sh` | Download TRELLIS.2-4B + RMBG-2.0 via huggingface-cli |
| `uv_rasterizer.py` | Pure-PyTorch UV-space rasterizer (nvdiffrast replacement) |
| `patch_postprocess_rast.py` | Installs UV rasterizer into o_voxel package |
| `patch_postprocess_logging.py` | Adds real-time sub-step logging to GLB extraction |
| `patch_glb_restart.py` | Adds mesh caching + Stop/Re-extract GLB buttons |

---

## Environment Variables

```bash
# Required for GPU access (WSL2 + Strix Halo)
export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# Required for builds
export PYTORCH_ROCM_ARCH=gfx1100
export HIPCC_COMPILE_FLAGS_APPEND="--offload-arch=gfx1100"
export GPU_ARCHS=gfx1100
export LIBRARY_PATH=/opt/rocm-7.2.0/lib
export LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib

# Required for runtime (set automatically by launch_demo.sh)
export ATTN_BACKEND=sdpa
export SPARSE_ATTN_BACKEND=sdpa
export MIOPEN_FIND_MODE=2
```

---

## References

- [Mateusz-Dera/TRELLIS.2-ROCm](https://github.com/Mateusz-Dera/TRELLIS.2-ROCm) — original ROCm port
- [CalebisGross/TRELLIS-AMD](https://github.com/CalebisGross/TRELLIS-AMD) — HIP nvdiffrast fork
- [smthemex/ComfyUI_TRELLIS2_SM](https://github.com/smthemex/ComfyUI_TRELLIS2_SM) — ComfyUI node
- [ROCm/librocdxg](https://github.com/ROCm/librocdxg) — WSL2 GPU bridge for Strix Halo
- [AMD PyTorch wheels](https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/)
- [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) — original TRELLIS2 repo
