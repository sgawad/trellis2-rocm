# TRELLIS2 ROCm — Claude Code Project Context

## Goal
Get TRELLIS2 (Microsoft's image-to-3D AI model) running on AMD Strix Halo
via ComfyUI and standalone Gradio demo, using ROCm 7.2 on WSL2 Ubuntu 24.04.

## Hardware
- CPU/GPU: AMD Ryzen AI Max+ 395 (Strix Halo)
- GPU ID:  gfx1151 (Radeon 8060S) — iGPU, unified 128GB memory
- OS:      Windows 11 + WSL2 Ubuntu 24.04
- ROCm:    7.2 userspace (no DKMS — WSL2 uses Windows kernel)

## Key Architecture Decisions
- gfx1151 is NOT on ROCm's official support list
- We override: HSA_OVERRIDE_GFX_VERSION=11.0.0 → treated as gfx1100 at runtime
- Compile target: gfx1100 (RDNA3, closest supported arch)
- PyTorch: AMD official wheels (repo.radeon.com), NOT pytorch.org
- No venv — install to system pip so ComfyUI finds everything
- WSL2 GPU bridge: librocdxg (AMD preview, not in official docs)

## Current Status
- [x] librocdxg built and installed
- [x] ROCm 7.2 userspace installed
- [x] PyTorch 2.9.1+rocm7.2 installed (AMD wheels)
- [x] ComfyUI installed at ~/ComfyUI
- [x] ComfyUI_TRELLIS2_SM node cloned
- [x] nvdiffrast-hip installed (CalebisGross/TRELLIS-AMD fork)
- [x] nvdiffrec_render installed (renderutils branch, hipified)
- [x] CuMesh built (3 patches: __host__ __device__, thrust::sort_by_key, --extended-lambda guard)
- [x] FlexGEMM built (no patches needed)
- [x] o-voxel built (libeigen3-dev, Eigen path fix, --no-deps)
- [x] Models downloaded:
  - TRELLIS.2-4B (16GB) → ~/ComfyUI/models/TRELLIS.2-4B/ckpts/
  - RMBG-2.0 (~180MB) → ComfyUI_TRELLIS2_SM/facebookresearch/RMBG/
  - DinoV3 (~1.1GB) → ComfyUI_TRELLIS2_SM/facebookresearch/dinov3-vitl16-pretrain-lvd1689m/
- [x] Gradio standalone demo working (start_demo.py / launch_demo.sh)
- [ ] Test ComfyUI launch with TRELLIS2 node

## Extension Build Strategy
From Mateusz-Dera/TRELLIS.2-ROCm (https://github.com/Mateusz-Dera/TRELLIS.2-ROCm):
- nvdiffrast  → CalebisGross/TRELLIS-AMD @ 2ccf54e (pre-patched, do NOT use NVLabs v0.4.0)
- nvdiffrec   → JeffreyXiang/nvdiffrec (renderutils branch) + hipify + patches
- CuMesh      → JeffreyXiang/CuMesh --recursive + hipify + patches
- FlexGEMM    → JeffreyXiang/FlexGEMM + hipify + patches
- o-voxel     → from TRELLIS2 node dir + hipify + patches

Build script: `c:\dev\trellis\build_extensions.sh`
Usage: `bash /mnt/c/dev/trellis/build_extensions.sh [cumesh|flexgemm|ovoxel|all]`

## Critical WSL2 / ROCm 7.2 Bugs & Fixes

### 1. --offload-arch=native fails
hipcc tries to detect GPU at compile time, fails in WSL2 subprocess.
Fix: export HIPCC_COMPILE_FLAGS_APPEND="--offload-arch=gfx1100"
     sed -i 's/--offload-arch=native/--offload-arch=gfx1100/g' setup.py

### 2. -lamdhip64 not found
Linker doesn't find libamdhip64.so by default.
Fix: echo "/opt/rocm-7.2.0/lib" | sudo tee /etc/ld.so.conf.d/rocm.conf && sudo ldconfig
     export LIBRARY_PATH=/opt/rocm-7.2.0/lib:$LIBRARY_PATH

### 3. c10/cuda/impl/cuda_cmake_macros.h missing
cmake-generated file missing from ROCm torch wheel.
Fix: mkdir -p ~/.local/lib/python3.12/site-packages/torch/include/c10/cuda/impl
     echo "#pragma once" > ...cuda_cmake_macros.h

### 4. Warp sync masks must be 64-bit (ROCm 7.2 enforces sizeof(mask)==8)
Fix: sed 's/0xFFFFFFFF,/0xFFFFFFFFFFFFFFFFULL,/g'

### 5. CUDAExtension → CppExtension for all extensions
ROCm torch uses CppExtension with hipcc compiler, not CUDAExtension.

### 6. CuMesh: hipcub DeviceRadixSort with decomposer not in ROCm
Fix: replace with thrust::sort_by_key + custom int3_comparator struct

### 7. nvdiffrast v0.4.0 HIP branch has too many unfixed bugs

### 7b. FlexGEMM Triton kernels use input_precision='tf32' (NVIDIA-only)
ROCm Triton only accepts 'ieee'. Kernels use `input_precision='tf32' if allow_tf32 else 'ieee'`.
Fix: sed replace to always use 'ieee' in all spconv Triton kernel .py files.
Files: ~/.local/lib/python3.12/site-packages/flex_gemm/kernels/triton/spconv/*.py
Already in build_extensions.sh as a pre-install patch.
(missing .inl files, PTX asm, __frcp_rz, etc.) — use CalebisGross fork instead.

### 11. FlexGEMM grid_sample/indice_weighed_sum_fwd → hipErrorInvalidConfiguration + UInt32 clamp
grid_sample_3d is called in TWO places:
- pbr_mesh_renderer.py:320 (render_snapshot → preview images — causes black preview)
- o_voxel/postprocess.py:260 (to_glb → GLB export)
Both fail on the same Triton kernel. The "black preview" was NOT a viewer problem — it was this error.
Root cause: Triton hipErrorInvalidConfiguration on RDNA3 even with AMD hip configs (num_stages=1).
Secondary: indices tensor is torch.uint32; HIP doesn't support clamp() on uint32.
Fix (build_extensions.sh Patch 3): append `if torch.version.hip:` block to indice_weighed_sum_fwd.py
  idx  = indices.long()       # uint32->int64; 0xffffffff->4294967295 (always out-of-range)
  mask = (idx < N)             # valid neighbor mask
  safe = idx.clamp(0, N-1)   # now safe to clamp (int64)
  out  = (input[safe.view(-1)].view(M,V,C) * weights * mask).sum(dim=1)
File patched: ~/.local/lib/python3.12/site-packages/flex_gemm/kernels/triton/grid_sample/indice_weighed_sum_fwd.py
Source patched: ~/trellis2_build/FlexGEMM/flex_gemm/kernels/triton/grid_sample/indice_weighed_sum_fwd.py

### 12. nvdiffrast fineRasterKernel outputs all-zero on RDNA3 (gfx1100/gfx1151)
The CalebisGross/TRELLIS-AMD HIP fork's fineRasterKernel runs without error but writes
all-zero output. Affects both RasterizeCudaContext and RasterizeGLContext (alias in fork).
Fix: pure-PyTorch UV-space rasterizer in uv_rasterizer.py
  - Vectorized path (default): enumerates (pixel, face) pairs via bounding boxes, batched
    barycentric test, scatter to output buffers. ~0.3s for 460K faces at 2048px.
  - Loop fallback: used when total bbox pairs > 150M (degenerate UV layouts).
Applied via: patch_postprocess_rast.py
  - Copies uv_rasterizer.py into the o_voxel package
  - Replaces dr.RasterizeCudaContext() + dr.rasterize() + dr.interpolate() block

### 13. F.grid_sample hangs on HIP with large L (2M+ sample points)
After replacing the Triton grid_sample kernels with a pure-PyTorch approach, the next
attempt used torch.nn.functional.grid_sample with a 5D grid [1, 1, 1, L, 3] where L=2.5M.
This call hangs indefinitely on HIP/ROCm (aten::grid_sampler_3d kernel issue on RDNA3).
Fix (build_extensions.sh Patch 4, updated): replace F.grid_sample with manual trilinear:
  - Build dense feature volume [B, C, W, H, D] from sparse coords (scatter)
  - 8-corner advanced-index lookups: dense[0, :, x0, y0, z0] etc. → [C, L]
  - Weighted trilinear sum → [1, L, C]
  Uses only standard tensor indexing and arithmetic — no custom kernels.
Applied via: apply_patches.sh (also in build_extensions.sh Patch 4 for rebuilds)

### 14. GLB export: glass/transparent objects render black (alpha_mode='OPAQUE')
TRELLIS2 encodes glass/transparent materials with near-zero base color + low alpha.
The original postprocess.py hardcodes alpha_mode='OPAQUE' which ignores the alpha channel,
causing transparent objects (glass bowls, water) to render as solid black.
Fix: check minimum alpha value across the masked texture region:
  _alpha_min = int(alpha[mask].min()) if mask.any() else 255
  alpha_mode = 'BLEND' if _alpha_min < 200 else 'OPAQUE'
Applied via: apply_patches.sh (inline patch to postprocess.py)

### 8. flash_attn not available on ROCm (two separate attention systems)
TRELLIS2 has two independent attention configs, both default to flash_attn:
- Regular attention:  trellis2/modules/attention/config.py      → env ATTN_BACKEND
- Sparse attention:   trellis2/modules/sparse/config.py         → env SPARSE_ATTN_BACKEND
  (sparse config falls back to ATTN_BACKEND if SPARSE_ATTN_BACKEND not set, but
   only accepts xformers/flash_attn/flash_attn_3 — 'sdpa' must be added explicitly)
Fix: export ATTN_BACKEND=sdpa && export SPARSE_ATTN_BACKEND=sdpa
The sparse sdpa path uses a batched loop over window/sequence elements calling
torch.nn.functional.scaled_dot_product_attention — no external library needed.
Files patched: sparse/config.py, sparse/attention/full_attn.py, sparse/attention/windowed_attn.py
Already set in start_demo.py and launch_demo.sh.

### 9. transformers 4.56+ breaks RMBG-2.0 (briaai/RMBG)
Three incompatibilities — ALL fixed in local birefnet.py source:
a) meta tensor .item() calls in SwinTransformer.__init__:
   Replace `[x.item() for x in torch.linspace(...)]` with pure-Python linspace
   File: ComfyUI_TRELLIS2_SM/facebookresearch/RMBG/birefnet.py (lines ~383, 442, 1131)
b) all_tied_weights_keys must be a dict (not list):
   Added `all_tied_weights_keys = {}` to BiRefNet class
c) Relative import breaks direct file loading:
   `from .BiRefNet_config import BiRefNetConfig` → `from BiRefNet_config import BiRefNetConfig`
Fix: LocalBiRefNet class in start_demo.py bypasses AutoModelForImageSegmentation entirely.
     Loads birefnet.py and BiRefNet_config.py directly via sys.path + importlib.

### 10. Pipeline run() expects feature dict, not PIL Image (Gradio vs ComfyUI)
ComfyUI passes image as {512: cond_dict, 1024: cond_dict} (pre-computed DinoV3 features).
Gradio app.py passes a raw PIL Image.
Fix in trellis2_image_to_3d.py (line ~583):
   if isinstance(image, dict): cond_512 = image[512]
   else: cond_512 = self.get_cond([image], 512)
Backup at trellis2_image_to_3d.py.bak

## Gradio Demo

### Launch
```bash
bash /mnt/c/dev/trellis/launch_demo.sh
# OR directly:
python3 /mnt/c/dev/trellis/start_demo.py
```
Opens at http://localhost:7860

### How it works (start_demo.py)
1. Sets ROCm env vars + ATTN_BACKEND=sdpa
2. Patches Trellis2ImageTo3DPipeline.from_pretrained to redirect
   'microsoft/TRELLIS.2-4B' → local ~/ComfyUI/models/TRELLIS.2-4B
3. Injects DinoV3 model: pipeline.image_cond_model = DinoV3FeatureExtractor(DINO_DIR)
4. Injects RMBG model: pipeline.rembg_model = LocalBiRefNet(RMBG_DIR)
5. exec()s app.py as __main__

### Model paths (all local, no HuggingFace download at runtime)
- TRELLIS.2-4B: ~/ComfyUI/models/TRELLIS.2-4B
- DinoV3:       ~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/dinov3-vitl16-pretrain-lvd1689m
- RMBG-2.0:     ~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/facebookresearch/RMBG

### Gradio workflow
1. Upload image → "Preprocess Image" (runs background removal via RMBG-2.0)
2. Click "Generate" (runs DinoV3 + TRELLIS inference)
3. Click "Extract GLB" to download the 3D mesh

### Download time (~3-5 min model load after reboot)
Models are ~17GB total. First load after reboot: 3-5 min (OS file cache fills).
Subsequent loads within the same session: near-instant (already cached).

### Gradio UI improvements (applied via apply_patches.sh)
- Status Log textbox shows real-time sub-step progress from to_glb() via thread+queue
- Sub-steps logged with elapsed time: UV raster, BVH projection, grid_sample, finalize
- Mesh cached after first Extract GLB — Re-extract skips decode_latent (~20s saved)
- "Stop GLB" button: cancels running extraction at next _cb() checkpoint
- "Re-extract GLB" button: visible in Extract step, reruns to_glb with new params
- to_glb() runs in background thread; generator polls queue and yields updates to UI

## Model Downloads

### TRELLIS.2-4B
```bash
# Via huggingface-cli (requires HF account):
huggingface-cli download microsoft/TRELLIS.2-4B --local-dir ~/ComfyUI/models/TRELLIS.2-4B
```

### RMBG-2.0
Already included in ComfyUI_TRELLIS2_SM node at facebookresearch/RMBG/

### DinoV3 (gated on HuggingFace — use ModelScope mirror)
```bash
bash /mnt/c/dev/trellis/download_dinov3.sh
# SHA256: dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179
```

## Environment Variables (must be set before any build or run)
```bash
export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100
export HIPCC_COMPILE_FLAGS_APPEND="--offload-arch=gfx1100"
export HIP_AMDGCN_TARGET="gfx1100"
export LIBRARY_PATH=/opt/rocm-7.2.0/lib
export LD_LIBRARY_PATH=/opt/rocm-7.2.0/lib
# For runtime only (not needed for builds):
export ATTN_BACKEND=sdpa
```

## Key Paths (WSL2)
- ROCm:        /opt/rocm-7.2.0
- hipify-perl: /opt/rocm-7.2.0/bin/hipify-perl
- ComfyUI:     ~/ComfyUI
- TRELLIS2:    ~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM
- TRELLIS_2:   ~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2
- Build tmp:   /tmp/trellis2_build
- PyTorch inc: ~/.local/lib/python3.12/site-packages/torch/include

## Key Scripts (c:\dev\trellis\)
- build_extensions.sh          — builds all C++ extensions (nvdiffrec, CuMesh, FlexGEMM, o-voxel)
- apply_patches.sh             — applies all runtime patches to installed packages (run after build)
- build_ovoxel.sh              — builds o-voxel standalone
- download_dinov3.sh           — downloads DinoV3 from ModelScope (SHA256 verified)
- download_models.sh           — downloads TRELLIS.2-4B + RMBG-2.0 via huggingface-cli
- start_demo.py                — standalone Gradio demo launcher
- launch_demo.sh               — shell wrapper for start_demo.py (sets env vars, installs gradio)
- uv_rasterizer.py             — pure-PyTorch UV-space rasterizer (nvdiffrast replacement)
- patch_postprocess_rast.py    — installs uv_rasterizer into o_voxel (called by apply_patches.sh)
- patch_postprocess_logging.py — adds real-time logging to to_glb() (called by apply_patches.sh)
- patch_glb_restart.py         — mesh caching + Stop/Re-extract GLB (called by apply_patches.sh)

## References
- Mateusz-Dera ROCm fork:  https://github.com/Mateusz-Dera/TRELLIS.2-ROCm
- CalebisGross AMD fork:    https://github.com/CalebisGross/TRELLIS-AMD
- TRELLIS2 ComfyUI node:   https://github.com/smthemex/ComfyUI_TRELLIS2_SM
- librocdxg:               https://github.com/ROCm/librocdxg
- AMD PyTorch wheels:      https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/
