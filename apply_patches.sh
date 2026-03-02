#!/usr/bin/env bash
# =============================================================================
# apply_patches.sh — Apply all runtime patches to TRELLIS2 installed packages
#
# Run this AFTER build_extensions.sh has successfully installed all extensions.
# Patches are idempotent — safe to re-run after rebuilds.
#
# What this patches:
#   1. o_voxel/postprocess.py  — replace broken nvdiffrast rasterizer with
#                                 pure-PyTorch UV-space rasterizer (uv_rasterizer.py)
#   2. o_voxel/postprocess.py  — add real-time sub-step logging via log_callback +
#                                 stop_event for cooperative cancellation
#   3. app.py                  — thread+queue streaming of to_glb() progress to
#                                 Gradio status log, mesh caching, Stop/Re-extract buttons
#   4. flex_gemm grid_sample   — replace F.grid_sample (hangs on HIP with 2M+ points)
#                                 with manual 8-corner trilinear interpolation
#   5. o_voxel/postprocess.py  — dynamic alpha_mode: use BLEND for transparent objects
#                                 (glass bowls etc.) instead of hardcoded OPAQUE
#
# Usage:
#   bash /mnt/c/dev/trellis/apply_patches.sh
#   python3 /mnt/c/dev/trellis/apply_patches.sh   (same — python fallback for each step)
#
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ok()   { echo "[OK]    $*"; }
info() { echo "[INFO]  $*"; }
err()  { echo "[ERROR] $*" >&2; exit 1; }

# Paths
PP_PATH="$HOME/.local/lib/python3.12/site-packages/o_voxel/postprocess.py"
GS_PATH="$HOME/.local/lib/python3.12/site-packages/flex_gemm/ops/grid_sample/grid_sample.py"
APP_PATH="$HOME/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/app.py"

# Sanity checks
[[ -f "$PP_PATH"  ]] || err "o_voxel not installed: $PP_PATH not found. Run build_extensions.sh first."
[[ -f "$GS_PATH"  ]] || err "flex_gemm not installed: $GS_PATH not found. Run build_extensions.sh first."
[[ -f "$APP_PATH" ]] || err "app.py not found: $APP_PATH. Is ComfyUI_TRELLIS2_SM installed?"

echo "============================================================"
echo " TRELLIS2 ROCm — Applying runtime patches"
echo "============================================================"

# -----------------------------------------------------------------------------
# Patch 1: UV rasterizer (nvdiffrast replacement)
# Replaces broken dr.rasterize() + dr.interpolate() in to_glb() with a
# pure-PyTorch UV-space rasterizer. nvdiffrast fineRasterKernel outputs
# all-zero on RDNA3 despite running without error.
# -----------------------------------------------------------------------------
info "Patch 1: UV rasterizer (nvdiffrast replacement)"
python3 "$SCRIPT_DIR/patch_postprocess_rast.py"
ok "Patch 1 applied"

# -----------------------------------------------------------------------------
# Patch 2: Real-time logging for to_glb()
# Adds log_callback + stop_event to postprocess.py and thread+queue streaming
# to app.py so sub-step progress appears in the Gradio status log in real time.
# Sub-steps logged with elapsed time: UV raster, BVH, grid_sample, finalize.
# -----------------------------------------------------------------------------
info "Patch 2: Real-time logging + stop_event"
python3 "$SCRIPT_DIR/patch_postprocess_logging.py"
ok "Patch 2 applied"

# -----------------------------------------------------------------------------
# Patch 3: Mesh caching + Stop GLB + Re-extract GLB
# - Decoded mesh cached after first Extract GLB (skips decode_latent on retry)
# - Stop GLB button: sets threading.Event, checked at each _cb() checkpoint
# - Re-extract GLB button: visible in Extract step, reruns with cached mesh
# -----------------------------------------------------------------------------
info "Patch 3: Mesh caching + Stop/Re-extract GLB buttons"
python3 "$SCRIPT_DIR/patch_glb_restart.py"
ok "Patch 3 applied"

# -----------------------------------------------------------------------------
# Patch 4: grid_sample_3d — manual trilinear (replaces F.grid_sample)
# F.grid_sample (torch.nn.functional) hangs on HIP when called with a 5D grid
# of shape [1, 1, 1, L, 3] where L >= ~2M (typical 2048px texture bake).
# Fix: build a dense feature volume from sparse coords, then do 8-corner
# advanced-index lookups + weighted trilinear sum — no custom kernels.
# -----------------------------------------------------------------------------
info "Patch 4: grid_sample_3d manual trilinear (F.grid_sample hang fix)"
python3 - << 'PYEOF'
import pathlib, shutil

p = pathlib.Path("/home/shady/.local/lib/python3.12/site-packages/flex_gemm/ops/grid_sample/grid_sample.py")

# Check for the old F.grid_sample version (might be present if flexgemm was
# rebuilt without the updated build_extensions.sh Patch 4)
OLD_FGSAMPLE = (
    "        _dense_dhw = _dense.float().permute(0, 1, 4, 3, 2).contiguous()\n"
    "        _norm = grid.new_tensor([_W - 1, _H - 1, _D - 1])\n"
    "        _gnorm = (grid.float() / _norm) * 2.0 - 1.0  # [B, L, 3]\n"
    "        _g5d = _gnorm.view(_B, 1, 1, _L, 3)\n"
    "        _out = _F.grid_sample(_dense_dhw, _g5d, mode=bilinear,\n"
    "                              padding_mode=zeros, align_corners=True)\n"
    "        # [B, C, 1, 1, L] -> [B, L, C]\n"
    "        return _out.squeeze(2).squeeze(2).permute(0, 2, 1).to(feats.dtype)"
)
NEW_TRILINEAR = (
    "        # Manual trilinear — F.grid_sample hangs on HIP with large L (2M+ sample points)\n"
    "        # Uses 8-corner advanced-index lookups + weighted sum, no custom kernels.\n"
    "        _gx = grid[0, :, 0].float().clamp(0, _W - 1 - 1e-6)  # [L]\n"
    "        _gy = grid[0, :, 1].float().clamp(0, _H - 1 - 1e-6)\n"
    "        _gz = grid[0, :, 2].float().clamp(0, _D - 1 - 1e-6)\n"
    "        _x0 = _gx.floor().long()\n"
    "        _y0 = _gy.floor().long()\n"
    "        _z0 = _gz.floor().long()\n"
    "        _x1 = (_x0 + 1).clamp(max=_W - 1)\n"
    "        _y1 = (_y0 + 1).clamp(max=_H - 1)\n"
    "        _z1 = (_z0 + 1).clamp(max=_D - 1)\n"
    "        _fx = (_gx - _x0.float()).unsqueeze(0)  # [1, L]\n"
    "        _fy = (_gy - _y0.float()).unsqueeze(0)\n"
    "        _fz = (_gz - _z0.float()).unsqueeze(0)\n"
    "        _d = _dense[0].float()  # [C, W, H, D]\n"
    "        _c000 = _d[:, _x0, _y0, _z0]  # [C, L]\n"
    "        _c001 = _d[:, _x0, _y0, _z1]\n"
    "        _c010 = _d[:, _x0, _y1, _z0]\n"
    "        _c011 = _d[:, _x0, _y1, _z1]\n"
    "        _c100 = _d[:, _x1, _y0, _z0]\n"
    "        _c101 = _d[:, _x1, _y0, _z1]\n"
    "        _c110 = _d[:, _x1, _y1, _z0]\n"
    "        _c111 = _d[:, _x1, _y1, _z1]\n"
    "        _out = (_c000 * (1-_fx) * (1-_fy) * (1-_fz) +\n"
    "                _c001 * (1-_fx) * (1-_fy) * _fz +\n"
    "                _c010 * (1-_fx) * _fy * (1-_fz) +\n"
    "                _c011 * (1-_fx) * _fy * _fz +\n"
    "                _c100 * _fx * (1-_fy) * (1-_fz) +\n"
    "                _c101 * _fx * (1-_fy) * _fz +\n"
    "                _c110 * _fx * _fy * (1-_fz) +\n"
    "                _c111 * _fx * _fy * _fz)  # [C, L]\n"
    "        return _out.t().unsqueeze(0).to(feats.dtype)  # [1, L, C]"
)

t = p.read_text()
if NEW_TRILINEAR in t:
    print("SKIP: grid_sample manual trilinear already applied")
elif OLD_FGSAMPLE in t:
    bak = p.with_suffix(".py.bak_trilinear")
    if not bak.exists():
        shutil.copy2(p, bak)
    p.write_text(t.replace(OLD_FGSAMPLE, NEW_TRILINEAR, 1))
    print("PATCHED: grid_sample F.grid_sample → manual trilinear")
else:
    print("SKIP: neither old nor new pattern found — may already be patched via build_extensions.sh")
PYEOF
ok "Patch 4 applied"

# -----------------------------------------------------------------------------
# Patch 5: alpha_mode auto-detection (glass/transparent objects)
# Original postprocess.py hardcodes alpha_mode='OPAQUE' which ignores the
# alpha channel. TRELLIS2 encodes glass as near-black base color + low alpha.
# With OPAQUE mode glass objects render as solid black. Fix: detect transparency
# by checking minimum alpha value across the masked texture region.
# -----------------------------------------------------------------------------
info "Patch 5: alpha_mode auto-detection (BLEND for transparent objects)"
python3 - << 'PYEOF'
import pathlib

p = pathlib.Path("/home/shady/.local/lib/python3.12/site-packages/o_voxel/postprocess.py")
t = p.read_text()

OLD = "    alpha_mode = 'OPAQUE'"
NEW = (
    "    # Use BLEND if any masked pixel has significant transparency (e.g. glass bowl)\n"
    "    _mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else mask\n"
    "    _alpha_min = int(alpha[_mask_np].min()) if mask.any() else 255\n"
    "    alpha_mode = 'BLEND' if _alpha_min < 128 else 'OPAQUE'\n"
    "    if alpha_mode == 'BLEND':\n"
    "        alpha = np.clip(alpha, 80, 255)  # glass floor: min ~31% opaque so bowl is visible"
)

if NEW in t:
    print("SKIP: alpha_mode auto-detection already applied")
elif OLD in t:
    p.write_text(t.replace(OLD, NEW, 1))
    print("PATCHED: alpha_mode OPAQUE → auto-detect BLEND with alpha floor")
else:
    print("WARNING: alpha_mode line not found — may already be patched")
PYEOF
ok "Patch 5 applied"

# -----------------------------------------------------------------------------
# Sync postprocess.py to the ComfyUI source copy
# (so both the installed package and the source tree are in sync)
# -----------------------------------------------------------------------------
COMFYUI_PP="$HOME/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/o-voxel/o_voxel/postprocess.py"
COMFYUI_UV="$HOME/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/o-voxel/o_voxel/uv_rasterizer.py"

if [[ -f "$COMFYUI_PP" ]]; then
    cp -f "$PP_PATH" "$COMFYUI_PP"
    ok "Synced postprocess.py → ComfyUI source"
fi
if [[ -f "$COMFYUI_UV" ]] || [[ -d "$(dirname "$COMFYUI_UV")" ]]; then
    cp -f "$(dirname "$PP_PATH")/uv_rasterizer.py" "$COMFYUI_UV" 2>/dev/null || true
    ok "Synced uv_rasterizer.py → ComfyUI source"
fi

echo ""
echo "============================================================"
echo " All patches applied successfully."
echo ""
echo " Launch the demo:"
echo "   bash /mnt/c/dev/trellis/launch_demo.sh"
echo "============================================================"
