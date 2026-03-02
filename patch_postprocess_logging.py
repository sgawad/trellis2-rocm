"""
Patch postprocess.py and app.py to add real-time sub-step logging to the Gradio status log.

Changes:
  postprocess.py:
    - Add log_callback=None parameter to to_glb()
    - Add _cb() helper that prints with elapsed time and calls log_callback
    - Add _cb() calls at each of the 6 tqdm steps
    - Add timing + _cb() calls inside sampling section (rasterize_uv, bvh, grid_sample)

  app.py:
    - Run to_glb() in a background thread
    - Stream log_callback messages into the Gradio status log via a queue
    - Pass verbose=True so all existing verbose prints also fire

Usage:
    python3 /mnt/c/dev/trellis/patch_postprocess_logging.py
"""

import pathlib, shutil, sys

PP_PATH  = pathlib.Path("/home/shady/.local/lib/python3.12/site-packages/o_voxel/postprocess.py")
APP_PATH = pathlib.Path("/home/shady/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/app.py")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def patch(content, old, new, label):
    if old not in content:
        print(f"SKIP (not found): {label}")
        return content
    if new in content:
        print(f"SKIP (already applied): {label}")
        return content
    print(f"Patching: {label}")
    return content.replace(old, new, 1)


# ---------------------------------------------------------------------------
# postprocess.py patches
# ---------------------------------------------------------------------------

def patch_postprocess(path):
    bak = path.with_suffix(".py.bak_logging")
    text = path.read_text()

    # 1. Add log_callback parameter
    text = patch(text,
        "    use_tqdm: bool = False,\n):",
        "    use_tqdm: bool = False,\n    log_callback=None,\n):",
        "add log_callback param")

    # 2. Add _cb helper after aabb normalisation, before pbar setup
    text = patch(text,
        "    if use_tqdm:\n        pbar = tqdm(total=6, desc=\"Extracting GLB\")\n    if verbose:\n        print(f\"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces\")",
        "    # Elapsed-time logging helper (prints to stdout + calls log_callback)\n"
        "    import time as _time\n"
        "    _t_start = _time.time()\n"
        "    def _cb(msg):\n"
        "        _elapsed = _time.time() - _t_start\n"
        "        full = f'[+{_elapsed:.1f}s] {msg}'\n"
        "        print(full, flush=True)\n"
        "        if log_callback:\n"
        "            log_callback(full)\n"
        "\n"
        "    if use_tqdm:\n        pbar = tqdm(total=6, desc=\"Extracting GLB\")\n    if verbose:\n        print(f\"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces\")\n    _cb(f\"Starting: {vertices.shape[0]:,} verts, {faces.shape[0]:,} faces\")",
        "add _cb helper + start message")

    # 3. Step 1/6 — after fill_holes pbar.update(1)
    text = patch(text,
        "    vertices, faces = mesh.read()\n    if use_tqdm:\n        pbar.update(1)\n        \n    # Build BVH",
        "    vertices, faces = mesh.read()\n    if use_tqdm:\n        pbar.update(1)\n    _cb(f\"1/6 Holes filled: {mesh.num_vertices:,} verts, {mesh.num_faces:,} faces\")\n        \n    # Build BVH",
        "step 1/6 callback")

    # 4. Step 2/6 — after BVH pbar.update(1)
    text = patch(text,
        "    bvh = cumesh.cuBVH(vertices, faces)\n    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")\n        \n    if use_tqdm:\n        pbar.set_description(\"Cleaning mesh\")",
        "    bvh = cumesh.cuBVH(vertices, faces)\n    if use_tqdm:\n        pbar.update(1)\n    _cb(\"2/6 BVH built\")\n    if verbose:\n        print(\"Done\")\n        \n    if use_tqdm:\n        pbar.set_description(\"Cleaning mesh\")",
        "step 2/6 callback")

    # 5. Step 3/6 — after clean/remesh branch pbar.update(1), before UV section
    text = patch(text,
        "    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")\n    \n    \n    # --- UV Parameterization ---",
        "    if use_tqdm:\n        pbar.update(1)\n    _cb(f\"3/6 Mesh cleaned: {mesh.num_vertices:,} verts, {mesh.num_faces:,} faces\")\n    if verbose:\n        print(\"Done\")\n    \n    \n    # --- UV Parameterization ---",
        "step 3/6 callback")

    # 6. Step 4/6 — after UV parameterization pbar.update(1), before Texture Baking
    text = patch(text,
        "    if use_tqdm:\n        pbar.update(1)\n    if verbose:\n        print(\"Done\")\n    \n    # --- Texture Baking (Attribute Sampling) ---",
        "    if use_tqdm:\n        pbar.update(1)\n    _cb(f\"4/6 UV done: {out_faces.shape[0]:,} faces\")\n    if verbose:\n        print(\"Done\")\n    \n    # --- Texture Baking (Attribute Sampling) ---",
        "step 4/6 callback")

    # 7. Sampling section — add timing around rasterize_uv, bvh, grid_sample
    OLD_SAMPLING = (
        "    # AMD ROCm fix: pure-PyTorch UV rasterizer (nvdiffrast fineRasterKernel broken on RDNA3)\n"
        "    print('[postprocess] Using pure-PyTorch UV rasterizer (AMD ROCm fix)')\n"
        "    _rast_face_id, _rast_bary = rasterize_uv(out_uvs, out_faces, texture_size)\n"
        "    mask = _rast_face_id > 0\n"
        "    pos = _interp_uv(out_vertices, _rast_face_id, _rast_bary, out_faces)\n"
        "    valid_pos = pos[mask]\n"
        "    \n"
        "    # Map these positions back to the *original* high-res mesh to get accurate attributes\n"
        "    # This corrects geometric errors introduced by simplification/remeshing\n"
        "    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)\n"
        "    orig_tri_verts = vertices[faces[face_id.long()]] # (N_new, 3, 3)\n"
        "    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)\n"
        "    \n"
        "    # Trilinear sampling from the attribute volume (Color, Material props)\n"
        "    torch.cuda.synchronize()  # flush any async HIP errors from rasterize/bvh before grid_sample\n"
        "    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device='cuda')\n"
        "    attrs[mask] = grid_sample_3d(\n"
        "        attr_volume,\n"
        "        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),\n"
        "        shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),\n"
        "        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),\n"
        "        mode='trilinear',\n"
        "    )\n"
        "    if use_tqdm:\n"
        "        pbar.update(1)\n"
        "    if verbose:\n"
        "        print(\"Done\")"
    )
    NEW_SAMPLING = (
        "    # AMD ROCm fix: pure-PyTorch UV rasterizer (nvdiffrast fineRasterKernel broken on RDNA3)\n"
        "    _t0 = _time.time()\n"
        "    _cb(f\"5a/6 UV rasterizing ({out_faces.shape[0]:,} faces, {texture_size}px)...\")\n"
        "    _rast_face_id, _rast_bary = rasterize_uv(out_uvs, out_faces, texture_size)\n"
        "    mask = _rast_face_id > 0\n"
        "    _cb(f\"5a/6 UV rasterized: {mask.sum().item():,} px covered ({_time.time()-_t0:.1f}s)\")\n"
        "\n"
        "    _t0 = _time.time()\n"
        "    _cb(\"5b/6 Interpolating positions...\")\n"
        "    pos = _interp_uv(out_vertices, _rast_face_id, _rast_bary, out_faces)\n"
        "    valid_pos = pos[mask]\n"
        "    \n"
        "    # Map these positions back to the *original* high-res mesh to get accurate attributes\n"
        "    # This corrects geometric errors introduced by simplification/remeshing\n"
        "    _cb(\"5c/6 BVH position projection...\")\n"
        "    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)\n"
        "    orig_tri_verts = vertices[faces[face_id.long()]] # (N_new, 3, 3)\n"
        "    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)\n"
        "    _cb(f\"5c/6 BVH done ({_time.time()-_t0:.1f}s)\")\n"
        "    \n"
        "    # Trilinear sampling from the attribute volume (Color, Material props)\n"
        "    _t0 = _time.time()\n"
        "    _cb(\"5d/6 grid_sample_3d (attribute volume lookup)...\")\n"
        "    torch.cuda.synchronize()  # flush any async HIP errors from rasterize/bvh before grid_sample\n"
        "    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device='cuda')\n"
        "    attrs[mask] = grid_sample_3d(\n"
        "        attr_volume,\n"
        "        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),\n"
        "        shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),\n"
        "        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),\n"
        "        mode='trilinear',\n"
        "    )\n"
        "    _cb(f\"5d/6 grid_sample done ({_time.time()-_t0:.1f}s)\")\n"
        "    if use_tqdm:\n"
        "        pbar.update(1)\n"
        "    _cb(\"5/6 Attribute sampling complete\")\n"
        "    if verbose:\n"
        "        print(\"Done\")"
    )
    text = patch(text, OLD_SAMPLING, NEW_SAMPLING, "sampling section timing")

    # 8. Step 6/6 — after finalizing pbar.update(1) + pbar.close()
    text = patch(text,
        "    if use_tqdm:\n        pbar.update(1)\n        pbar.close()\n    if verbose:\n        print(\"Done\")",
        "    if use_tqdm:\n        pbar.update(1)\n        pbar.close()\n    _cb(\"6/6 Finalized — GLB ready\")\n    if verbose:\n        print(\"Done\")",
        "step 6/6 callback")

    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"Backup: {bak}")
    path.write_text(text)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# app.py patch — thread + queue around to_glb
# ---------------------------------------------------------------------------

def patch_app(path):
    bak = path.with_suffix(".py.bak_logging")
    text = path.read_text()

    OLD_TOGLB = (
        "    glb = o_voxel.postprocess.to_glb(\n"
        "        vertices=mesh.vertices,\n"
        "        faces=mesh.faces,\n"
        "        attr_volume=mesh.attrs,\n"
        "        coords=mesh.coords,\n"
        "        attr_layout=pipeline.pbr_attr_layout,\n"
        "        grid_size=res,\n"
        "        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],\n"
        "        decimation_target=decimation_target,\n"
        "        texture_size=texture_size,\n"
        "        remesh=True,\n"
        "        remesh_band=1,\n"
        "        remesh_project=0,\n"
        "        use_tqdm=True,\n"
        "    )"
    )
    NEW_TOGLB = (
        "    # Run to_glb in a thread so we can stream log_callback messages\n"
        "    # into the Gradio status log while it processes.\n"
        "    import queue as _queue, threading as _threading\n"
        "    _glb_result = [None]\n"
        "    _glb_exc    = [None]\n"
        "    _log_queue  = _queue.Queue()\n"
        "    def _log_cb(msg):\n"
        "        _log_queue.put(msg)\n"
        "    def _run_to_glb():\n"
        "        try:\n"
        "            _glb_result[0] = o_voxel.postprocess.to_glb(\n"
        "                vertices=mesh.vertices,\n"
        "                faces=mesh.faces,\n"
        "                attr_volume=mesh.attrs,\n"
        "                coords=mesh.coords,\n"
        "                attr_layout=pipeline.pbr_attr_layout,\n"
        "                grid_size=res,\n"
        "                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],\n"
        "                decimation_target=decimation_target,\n"
        "                texture_size=texture_size,\n"
        "                remesh=True,\n"
        "                remesh_band=1,\n"
        "                remesh_project=0,\n"
        "                use_tqdm=True,\n"
        "                verbose=True,\n"
        "                log_callback=_log_cb,\n"
        "            )\n"
        "        except Exception as _e:\n"
        "            _glb_exc[0] = _e\n"
        "        finally:\n"
        "            _log_queue.put(None)  # sentinel: signals completion\n"
        "    _t = _threading.Thread(target=_run_to_glb, daemon=True)\n"
        "    _t.start()\n"
        "    while True:\n"
        "        try:\n"
        "            _item = _log_queue.get(timeout=0.5)\n"
        "            if _item is None:\n"
        "                break\n"
        "            yield gr.update(), gr.update(), log(_item)\n"
        "        except _queue.Empty:\n"
        "            yield gr.update(), gr.update(), \"\\n\".join(log_lines)\n"
        "    _t.join()\n"
        "    if _glb_exc[0] is not None:\n"
        "        raise _glb_exc[0]\n"
        "    glb = _glb_result[0]"
    )
    text = patch(text, OLD_TOGLB, NEW_TOGLB, "to_glb threading + queue")

    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"Backup: {bak}")
    path.write_text(text)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Patching postprocess.py ===")
    if not PP_PATH.exists():
        print(f"ERROR: {PP_PATH} not found"); sys.exit(1)
    patch_postprocess(PP_PATH)

    print("\n=== Patching app.py ===")
    if not APP_PATH.exists():
        print(f"ERROR: {APP_PATH} not found"); sys.exit(1)
    patch_app(APP_PATH)

    print("\nDone. Restart the demo to apply changes.")
