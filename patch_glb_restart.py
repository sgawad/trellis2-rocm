"""
Patch app.py and postprocess.py to support:
  1. Mesh caching — re-running Extract GLB skips decode_latent (reuses cached mesh)
  2. Stop GLB button — cancels a running extraction at the next _cb() checkpoint
  3. Cooperative cancellation — postprocess.py checks stop_event in _cb()

Usage:
    python3 /mnt/c/dev/trellis/patch_glb_restart.py
"""

import pathlib, shutil, sys

PP_PATH  = pathlib.Path("/home/shady/.local/lib/python3.12/site-packages/o_voxel/postprocess.py")
APP_PATH = pathlib.Path("/home/shady/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2/app.py")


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
# postprocess.py — add stop_event parameter + check in _cb
# ---------------------------------------------------------------------------

def patch_postprocess(path):
    bak = path.with_suffix(".py.bak_restart")
    text = path.read_text()

    # 1. Add stop_event parameter
    text = patch(text,
        "    use_tqdm: bool = False,\n    log_callback=None,\n):",
        "    use_tqdm: bool = False,\n    log_callback=None,\n    stop_event=None,\n):",
        "add stop_event param")

    # 2. Check stop_event in _cb before doing anything else
    text = patch(text,
        "    def _cb(msg):\n"
        "        _elapsed = _time.time() - _t_start\n"
        "        full = f'[+{_elapsed:.1f}s] {msg}'\n"
        "        print(full, flush=True)\n"
        "        if log_callback:\n"
        "            log_callback(full)",
        "    def _cb(msg):\n"
        "        if stop_event is not None and stop_event.is_set():\n"
        "            raise InterruptedError('GLB extraction cancelled by user')\n"
        "        _elapsed = _time.time() - _t_start\n"
        "        full = f'[+{_elapsed:.1f}s] {msg}'\n"
        "        print(full, flush=True)\n"
        "        if log_callback:\n"
        "            log_callback(full)",
        "stop_event check in _cb")

    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"Backup: {bak}")
    path.write_text(text)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# app.py patches
# ---------------------------------------------------------------------------

def patch_app(path):
    bak = path.with_suffix(".py.bak_restart")
    text = path.read_text()

    # 1. Add module-level caches after MAX_SEED
    text = patch(text,
        "MAX_SEED = np.iinfo(np.int32).max",
        "MAX_SEED = np.iinfo(np.int32).max\n"
        "_mesh_cache  = {}  # session_hash -> {vertices, faces, attrs, coords} on CPU\n"
        "_stop_events = {}  # session_hash -> threading.Event for cancelling GLB",
        "add module-level caches")

    # 2. Clear mesh cache at start of image_to_3d (new Generate invalidates cached mesh)
    text = patch(text,
        '    pipeline_type = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}[resolution]',
        '    _mesh_cache.pop(req.session_hash, None)  # new generation invalidates cached mesh\n'
        '    pipeline_type = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}[resolution]',
        "clear mesh cache on new generation")

    # 3. Replace extract_glb body: add caching + stop_event
    OLD_BODY = (
        "    user_dir = os.path.join(TMP_DIR, str(req.session_hash))\n"
        "    shape_slat, tex_slat, res = unpack_state(state)\n"
        "\n"
        "    progress(0.05, desc=\"Decoding mesh for GLB export...\")\n"
        "    yield gr.update(), gr.update(), log(\"Decoding mesh for GLB export...\")\n"
        "    mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]\n"
        "\n"
        "    progress(0.25, desc=\"Building GLB (decimation + texture bake)...\")\n"
        "    yield gr.update(), gr.update(), log(\n"
        "        f\"Building GLB (decimation target={decimation_target:,}, texture={texture_size}px)...\"\n"
        "    )\n"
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
    NEW_BODY = (
        "    import queue as _queue, threading as _threading\n"
        "\n"
        "    user_dir = os.path.join(TMP_DIR, str(req.session_hash))\n"
        "    shape_slat, tex_slat, res = unpack_state(state)\n"
        "\n"
        "    # Create a fresh stop event for this extraction run\n"
        "    _stop_ev = _threading.Event()\n"
        "    _stop_events[req.session_hash] = _stop_ev\n"
        "\n"
        "    # --- Mesh decode (cached after first run) ---\n"
        "    _cache_key = req.session_hash\n"
        "    if _cache_key in _mesh_cache:\n"
        "        yield gr.update(), gr.update(), log(\"Using cached mesh (skipping decode_latent)\")\n"
        "        _c = _mesh_cache[_cache_key]\n"
        "        class _Mesh:\n"
        "            vertices = _c['vertices'].cuda()\n"
        "            faces    = _c['faces'].cuda()\n"
        "            attrs    = _c['attrs'].cuda()\n"
        "            coords   = _c['coords'].cuda()\n"
        "        mesh = _Mesh()\n"
        "    else:\n"
        "        progress(0.05, desc=\"Decoding mesh for GLB export...\")\n"
        "        yield gr.update(), gr.update(), log(\"Decoding mesh for GLB export...\")\n"
        "        mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]\n"
        "        _mesh_cache[_cache_key] = {\n"
        "            'vertices': mesh.vertices.cpu(),\n"
        "            'faces':    mesh.faces.cpu(),\n"
        "            'attrs':    mesh.attrs.cpu(),\n"
        "            'coords':   mesh.coords.cpu(),\n"
        "        }\n"
        "        yield gr.update(), gr.update(), log(\"Mesh decoded and cached for re-runs\")\n"
        "\n"
        "    progress(0.25, desc=\"Building GLB (decimation + texture bake)...\")\n"
        "    yield gr.update(), gr.update(), log(\n"
        "        f\"Building GLB (decimation target={decimation_target:,}, texture={texture_size}px)...\"\n"
        "    )\n"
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
        "                stop_event=_stop_ev,\n"
        "            )\n"
        "        except InterruptedError:\n"
        "            _log_queue.put(\"[STOPPED] GLB extraction cancelled — mesh still cached, safe to retry\")\n"
        "        except Exception as _e:\n"
        "            _glb_exc[0] = _e\n"
        "        finally:\n"
        "            _log_queue.put(None)  # sentinel\n"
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
        "    _stop_events.pop(req.session_hash, None)\n"
        "    if _glb_exc[0] is not None:\n"
        "        raise _glb_exc[0]\n"
        "    if _glb_result[0] is None:\n"
        "        return  # cancelled — no GLB to export\n"
        "    glb = _glb_result[0]"
    )
    text = patch(text, OLD_BODY, NEW_BODY, "extract_glb caching + stop_event")

    # 4. Add stop_glb_extraction function before the gr.Blocks block
    text = patch(text,
        "with gr.Blocks(delete_cache=(600, 600)) as demo:",
        "def stop_glb_extraction(req: gr.Request):\n"
        "    \"\"\"Cancel a running GLB extraction for this session.\"\"\"\n"
        "    ev = _stop_events.get(req.session_hash)\n"
        "    if ev is not None:\n"
        "        ev.set()\n"
        "        return \"Cancelling GLB extraction...\"\n"
        "    return \"No active GLB extraction to cancel.\"\n"
        "\n"
        "\n"
        "with gr.Blocks(delete_cache=(600, 600)) as demo:",
        "add stop_glb_extraction function")

    # 5. Add Stop button after extract_btn in the layout
    text = patch(text,
        "                    extract_btn = gr.Button(\"Extract GLB\")",
        "                    extract_btn  = gr.Button(\"Extract GLB\")\n"
        "                    stop_glb_btn = gr.Button(\"Stop GLB\", variant=\"secondary\")",
        "add Stop GLB button to layout")

    # 6. Wire the Stop button handler (add after extract_btn.click block)
    text = patch(text,
        "    extract_btn.click(\n"
        "        lambda: (gr.Walkthrough(selected=1), \"Starting GLB export...\"),\n"
        "        outputs=[walkthrough, log_output],\n"
        "    ).then(\n"
        "        extract_glb,\n"
        "        inputs=[output_buf, decimation_target, texture_size],\n"
        "        outputs=[glb_output, download_btn, log_output],\n"
        "    )",
        "    extract_btn.click(\n"
        "        lambda: (gr.Walkthrough(selected=1), \"Starting GLB export...\"),\n"
        "        outputs=[walkthrough, log_output],\n"
        "    ).then(\n"
        "        extract_glb,\n"
        "        inputs=[output_buf, decimation_target, texture_size],\n"
        "        outputs=[glb_output, download_btn, log_output],\n"
        "    )\n"
        "\n"
        "    stop_glb_btn.click(\n"
        "        stop_glb_extraction,\n"
        "        inputs=[],\n"
        "        outputs=[log_output],\n"
        "    )",
        "wire Stop GLB button")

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
    print("  - 'Stop GLB' button cancels the running extraction at the next step checkpoint")
    print("  - Mesh is cached after first Extract GLB — re-runs skip decode_latent")
    print("  - New Generate always clears the mesh cache")
