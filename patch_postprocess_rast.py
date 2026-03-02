"""
Patch postprocess.py to replace broken nvdiffrast rasterize+interpolate calls
with pure-PyTorch UV-space rasterizer.

The nvdiffrast HIP fork (CalebisGross/TRELLIS-AMD) has a bug where
fineRasterKernel runs but outputs all-zero on RDNA3 (gfx1100/gfx1151).
This patch replaces the affected block with a pure-PyTorch implementation.

Usage:
    python3 /mnt/c/dev/trellis/patch_postprocess_rast.py
"""

import shutil
import pathlib
import sys

POSTPROCESS_PATH = pathlib.Path("/home/shady/.local/lib/python3.12/site-packages/o_voxel/postprocess.py")
UV_RAST_SRC = pathlib.Path("/mnt/c/dev/trellis/uv_rasterizer.py")
UV_RAST_DST = POSTPROCESS_PATH.parent / "uv_rasterizer.py"

def main():
    if not POSTPROCESS_PATH.exists():
        print(f"ERROR: {POSTPROCESS_PATH} not found")
        sys.exit(1)

    # 1. Copy uv_rasterizer.py into the o_voxel package
    shutil.copy2(UV_RAST_SRC, UV_RAST_DST)
    print(f"Copied uv_rasterizer.py -> {UV_RAST_DST}")

    # 2. Make backup
    bak = POSTPROCESS_PATH.with_suffix(".py.bak_rast")
    if not bak.exists():
        shutil.copy2(POSTPROCESS_PATH, bak)
        print(f"Backup: {bak}")
    else:
        print(f"Backup already exists: {bak}")

    content = POSTPROCESS_PATH.read_text()

    # 3. Add import after existing imports
    OLD_IMPORT = "import nvdiffrast.torch as dr"
    NEW_IMPORT = (
        "import nvdiffrast.torch as dr\n"
        "from o_voxel.uv_rasterizer import rasterize_uv, interpolate_uv as _interp_uv"
    )
    if "from o_voxel.uv_rasterizer import" in content:
        print("Import already patched, skipping import patch.")
    else:
        assert OLD_IMPORT in content, f"Could not find '{OLD_IMPORT}' in postprocess.py"
        content = content.replace(OLD_IMPORT, NEW_IMPORT, 1)
        print("Patched import section.")

    # 4. Replace the nvdiffrast rasterize block
    # The original block (lines 229-249):
    OLD_RAST = """\
    # Setup differentiable rasterizer context
    ctx = dr.RasterizeCudaContext()
    # Prepare UV coordinates for rasterization (rendering in UV space)
    uvs_rast = torch.cat([out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])], dim=-1).unsqueeze(0)
    rast = torch.zeros((1, texture_size, texture_size, 4), device='cuda', dtype=torch.float32)

    # Rasterize in chunks to save memory
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(
            ctx, uvs_rast, out_faces[i:i+100000],
            resolution=[texture_size, texture_size],
        )
        mask_chunk = rast_chunk[..., 3:4] > 0
        rast_chunk[..., 3:4] += i # Store face ID in alpha channel
        rast = torch.where(mask_chunk, rast_chunk, rast)

    # Mask of valid pixels in texture
    mask = rast[0, ..., 3] > 0

    # Interpolate 3D positions in UV space (finding 3D coord for every texel)
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]"""

    NEW_RAST = """\
    # AMD ROCm fix: use pure-PyTorch UV rasterizer instead of nvdiffrast
    # (CalebisGross HIP fork fineRasterKernel outputs all-zero on RDNA3/gfx1100)
    print("[postprocess] Using pure-PyTorch UV rasterizer (AMD ROCm fix)")
    _rast_face_id, _rast_bary = rasterize_uv(out_uvs, out_faces, texture_size)

    # Mask of valid pixels in texture
    mask = _rast_face_id > 0

    # Interpolate 3D positions in UV space (finding 3D coord for every texel)
    pos = _interp_uv(out_vertices, _rast_face_id, _rast_bary, out_faces)"""

    if "rasterize_uv(" in content:
        print("Rasterize block already patched, skipping.")
    else:
        if OLD_RAST not in content:
            print("ERROR: Could not find the rasterize block to patch.")
            print("The file may have been changed. Please apply the patch manually.")
            print("\n--- Expected OLD block ---")
            print(OLD_RAST)
            print("\n--- Replacement NEW block ---")
            print(NEW_RAST)
            sys.exit(1)
        content = content.replace(OLD_RAST, NEW_RAST, 1)
        print("Patched rasterize block.")

    # 5. Replace dr.interpolate usage after the rasterize block
    # (In the original, pos is already defined by dr.interpolate above.
    #  The patch above changes that assignment, so valid_pos is now derived
    #  directly from pos[mask]. The remaining code uses valid_pos correctly.)
    # No further changes needed — valid_pos = pos[mask] still works since
    # pos is now (H, W, 3) instead of (H, W, 3) after [0][0] unwrap.

    POSTPROCESS_PATH.write_text(content)
    print(f"\nPatched: {POSTPROCESS_PATH}")
    print("\nTo also patch the source copy in ComfyUI_TRELLIS2_SM, run:")
    print("  cp -f /home/shady/.local/lib/python3.12/site-packages/o_voxel/postprocess.py \\")
    print("       /home/shady/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/o-voxel/o_voxel/postprocess.py")
    print("  cp -f /home/shady/.local/lib/python3.12/site-packages/o_voxel/uv_rasterizer.py \\")
    print("       /home/shady/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/o-voxel/o_voxel/uv_rasterizer.py")


if __name__ == "__main__":
    main()
