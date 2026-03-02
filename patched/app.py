import gradio as gr

import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from datetime import datetime
import shutil
import cv2
from typing import *
import torch
import numpy as np
from PIL import Image
import base64
import io
from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.renderers import EnvMap
from trellis2.utils import render_utils
import o_voxel


MAX_SEED = np.iinfo(np.int32).max
_mesh_cache  = {}  # session_hash -> {vertices, faces, attrs, coords} on CPU
_stop_events = {}  # session_hash -> threading.Event for cancelling GLB
TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp')
MODES = [
    {"name": "Normal", "icon": "assets/app/normal.png", "render_key": "normal"},
    {"name": "Clay render", "icon": "assets/app/clay.png", "render_key": "clay"},
    {"name": "Base color", "icon": "assets/app/basecolor.png", "render_key": "base_color"},
    {"name": "HDRI forest", "icon": "assets/app/hdri_forest.png", "render_key": "shaded_forest"},
    {"name": "HDRI sunset", "icon": "assets/app/hdri_sunset.png", "render_key": "shaded_sunset"},
    {"name": "HDRI courtyard", "icon": "assets/app/hdri_courtyard.png", "render_key": "shaded_courtyard"},
]
STEPS = 8
DEFAULT_MODE = 3
DEFAULT_STEP = 3


css = """
/* Overwrite Gradio Default Style */
.stepper-wrapper {
    padding: 0;
}

.stepper-container {
    padding: 0;
    align-items: center;
}

.step-button {
    flex-direction: row;
}

.step-connector {
    transform: none;
}

.step-number {
    width: 16px;
    height: 16px;
}

.step-label {
    position: relative;
    bottom: 0;
}

.wrap.center.full {
    inset: 0;
    height: 100%;
}

.wrap.center.full.translucent {
    background: var(--block-background-fill);
}

.meta-text-center {
    display: block !important;
    position: absolute !important;
    top: unset !important;
    bottom: 0 !important;
    right: 0 !important;
    transform: unset !important;
}

/* Previewer */
.previewer-container {
    position: relative;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    width: 100%;
    height: 722px;
    margin: 0 auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.previewer-container .tips-icon {
    position: absolute;
    right: 10px;
    top: 10px;
    z-index: 10;
    border-radius: 10px;
    color: #fff;
    background-color: var(--color-accent);
    padding: 3px 6px;
    user-select: none;
}

.previewer-container .tips-text {
    position: absolute;
    right: 10px;
    top: 50px;
    color: #fff;
    background-color: var(--color-accent);
    border-radius: 10px;
    padding: 6px;
    text-align: left;
    max-width: 300px;
    z-index: 10;
    transition: all 0.3s;
    opacity: 0%;
    user-select: none;
}

.previewer-container .tips-text p {
    font-size: 14px;
    line-height: 1.2;
}

.tips-icon:hover + .tips-text { 
    display: block;
    opacity: 100%;
}

/* Row 1: Display Modes */
.previewer-container .mode-row {
    width: 100%;
    display: flex;
    gap: 8px;
    justify-content: center;
    margin-bottom: 20px;
    flex-wrap: wrap;
}
.previewer-container .mode-btn {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    cursor: pointer;
    opacity: 0.5;
    transition: all 0.2s;
    border: 2px solid #ddd;
    object-fit: cover;
}
.previewer-container .mode-btn:hover { opacity: 0.9; transform: scale(1.1); }
.previewer-container .mode-btn.active {
    opacity: 1;
    border-color: var(--color-accent);
    transform: scale(1.1);
}

/* Row 2: Display Image */
.previewer-container .display-row {
    margin-bottom: 20px;
    min-height: 400px;
    width: 100%;
    flex-grow: 1;
    display: flex;
    justify-content: center;
    align-items: center;
}
.previewer-container .previewer-main-image {
    max-width: 100%;
    max-height: 100%;
    flex-grow: 1;
    object-fit: contain;
    display: none;
}
.previewer-container .previewer-main-image.visible {
    display: block;
}

/* Row 3: Custom HTML Slider */
.previewer-container .slider-row {
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding: 0 10px;
}

.previewer-container input[type=range] {
    -webkit-appearance: none;
    width: 100%;
    max-width: 400px;
    background: transparent;
}
.previewer-container input[type=range]::-webkit-slider-runnable-track {
    width: 100%;
    height: 8px;
    cursor: pointer;
    background: #ddd;
    border-radius: 5px;
}
.previewer-container input[type=range]::-webkit-slider-thumb {
    height: 20px;
    width: 20px;
    border-radius: 50%;
    background: var(--color-accent);
    cursor: pointer;
    -webkit-appearance: none;
    margin-top: -6px;
    box-shadow: 0 2px 5px rgba(0,0,0,0.2);
    transition: transform 0.1s;
}
.previewer-container input[type=range]::-webkit-slider-thumb:hover {
    transform: scale(1.2);
}

/* Overwrite Previewer Block Style */
.gradio-container .padded:has(.previewer-container) {
    padding: 0 !important;
}

.gradio-container:has(.previewer-container) [data-testid="block-label"] {
    position: absolute;
    top: 0;
    left: 0;
}
"""


head = """
<script>
    function refreshView(mode, step) {
        // 1. Find current mode and step
        const allImgs = document.querySelectorAll('.previewer-main-image');
        for (let i = 0; i < allImgs.length; i++) {
            const img = allImgs[i];
            if (img.classList.contains('visible')) {
                const id = img.id;
                const [_, m, s] = id.split('-');
                if (mode === -1) mode = parseInt(m.slice(1));
                if (step === -1) step = parseInt(s.slice(1));
                break;
            }
        }
        
        // 2. Hide ALL images
        // We select all elements with class 'previewer-main-image'
        allImgs.forEach(img => img.classList.remove('visible'));

        // 3. Construct the specific ID for the current state
        // Format: view-m{mode}-s{step}
        const targetId = 'view-m' + mode + '-s' + step;
        const targetImg = document.getElementById(targetId);

        // 4. Show ONLY the target
        if (targetImg) {
            targetImg.classList.add('visible');
        }

        // 5. Update Button Highlights
        const allBtns = document.querySelectorAll('.mode-btn');
        allBtns.forEach((btn, idx) => {
            if (idx === mode) btn.classList.add('active');
            else btn.classList.remove('active');
        });
    }
    
    // --- Action: Switch Mode ---
    function selectMode(mode) {
        refreshView(mode, -1);
    }
    
    // --- Action: Slider Change ---
    function onSliderChange(val) {
        refreshView(-1, parseInt(val));
    }
</script>
"""


empty_html = f"""
<div class="previewer-container">
    <svg style=" opacity: .5; height: var(--size-5); color: var(--body-text-color);"
    xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" class="feather feather-image"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
</div>
"""


def image_to_base64(image):
    buffered = io.BytesIO()
    image = image.convert("RGB")
    image.save(buffered, format="jpeg", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"


def start_session(req: gr.Request):
    user_dir = os.path.join(TMP_DIR, str(req.session_hash))
    os.makedirs(user_dir, exist_ok=True)
    
    
def end_session(req: gr.Request):
    user_dir = os.path.join(TMP_DIR, str(req.session_hash))
    shutil.rmtree(user_dir)


def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Preprocess the input image.

    Args:
        image (Image.Image): The input image.

    Returns:
        Image.Image: The preprocessed image.
    """
    processed_image = pipeline.preprocess_image(image)
    return processed_image


def pack_state(latents: Tuple[SparseTensor, SparseTensor, int]) -> dict:
    shape_slat, tex_slat, res = latents
    return {
        'shape_slat_feats': shape_slat.feats.cpu().numpy(),
        'tex_slat_feats': tex_slat.feats.cpu().numpy(),
        'coords': shape_slat.coords.cpu().numpy(),
        'res': res,
    }
    
    
def unpack_state(state: dict) -> Tuple[SparseTensor, SparseTensor, int]:
    shape_slat = SparseTensor(
        feats=torch.from_numpy(state['shape_slat_feats']).cuda(),
        coords=torch.from_numpy(state['coords']).cuda(),
    )
    tex_slat = shape_slat.replace(torch.from_numpy(state['tex_slat_feats']).cuda())
    return shape_slat, tex_slat, state['res']


def get_seed(randomize_seed: bool, seed: int) -> int:
    """
    Get the random seed.
    """
    return np.random.randint(0, MAX_SEED) if randomize_seed else seed


def image_to_3d(
    image: Image.Image,
    seed: int,
    resolution: str,
    ss_guidance_strength: float,
    ss_guidance_rescale: float,
    ss_sampling_steps: int,
    ss_rescale_t: float,
    shape_slat_guidance_strength: float,
    shape_slat_guidance_rescale: float,
    shape_slat_sampling_steps: int,
    shape_slat_rescale_t: float,
    tex_slat_guidance_strength: float,
    tex_slat_guidance_rescale: float,
    tex_slat_sampling_steps: int,
    tex_slat_rescale_t: float,
    req: gr.Request,
    progress=gr.Progress(track_tqdm=True),
):
    """Generator: yields (state, html, log_text) with progress updates between stages."""
    log_lines = []
    def ts():
        return datetime.now().strftime("%H:%M:%S")
    def log(msg):
        log_lines.append(f"[{ts()}] {msg}")
        return "\n".join(log_lines)

    _mesh_cache.pop(req.session_hash, None)  # new generation invalidates cached mesh
    pipeline_type = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}[resolution]

    # ── Stage 0: Extract image features ─────────────────────────────────────
    progress(0, desc="Extracting image features...")
    yield gr.update(), empty_html, log("Extracting image features...")
    torch.manual_seed(seed)
    cond_512 = pipeline.get_cond([image], 512)
    cond_1024 = pipeline.get_cond([image], 1024) if pipeline_type != "512" else None

    # ── Stage 1: Sparse structure sampling ──────────────────────────────────
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[pipeline_type]
    progress(0.05, desc=f"Stage 1/3: Sparse structure ({ss_sampling_steps} steps)...")
    yield gr.update(), empty_html, log(
        f"Stage 1/3: Sampling sparse structure ({ss_sampling_steps} steps)..."
    )
    coords = pipeline.sample_sparse_structure(
        cond_512, ss_res, 1,
        {
            "steps": ss_sampling_steps,
            "guidance_strength": ss_guidance_strength,
            "guidance_rescale": ss_guidance_rescale,
            "rescale_t": ss_rescale_t,
        },
    )

    # ── Stage 2: Shape SLat sampling ────────────────────────────────────────
    if pipeline_type == "512":
        progress(0.35, desc=f"Stage 2/3: Shape SLat ({shape_slat_sampling_steps} steps)...")
        yield gr.update(), empty_html, log(
            f"Stage 2/3: Sampling shape SLat ({shape_slat_sampling_steps} steps)..."
        )
        shape_slat = pipeline.sample_shape_slat(
            cond_512, pipeline.models["shape_slat_flow_model_512"], coords,
            {
                "steps": shape_slat_sampling_steps,
                "guidance_strength": shape_slat_guidance_strength,
                "guidance_rescale": shape_slat_guidance_rescale,
                "rescale_t": shape_slat_rescale_t,
            },
        )
        res = 512
    elif pipeline_type == "1024":
        progress(0.35, desc=f"Stage 2/3: Shape SLat ({shape_slat_sampling_steps} steps)...")
        yield gr.update(), empty_html, log(
            f"Stage 2/3: Sampling shape SLat ({shape_slat_sampling_steps} steps)..."
        )
        shape_slat = pipeline.sample_shape_slat(
            cond_1024, pipeline.models["shape_slat_flow_model_1024"], coords,
            {
                "steps": shape_slat_sampling_steps,
                "guidance_strength": shape_slat_guidance_strength,
                "guidance_rescale": shape_slat_guidance_rescale,
                "rescale_t": shape_slat_rescale_t,
            },
        )
        res = 1024
    else:  # 1024_cascade or 1536_cascade
        target_res = 1024 if pipeline_type == "1024_cascade" else 1536
        progress(0.35, desc=f"Stage 2/3: Shape SLat cascade 512→{target_res} ({shape_slat_sampling_steps}×2 steps)...")
        yield gr.update(), empty_html, log(
            f"Stage 2/3: Sampling shape SLat cascade 512→{target_res} ({shape_slat_sampling_steps}×2 steps)..."
        )
        shape_slat, res = pipeline.sample_shape_slat_cascade(
            cond_512, cond_1024,
            pipeline.models["shape_slat_flow_model_512"],
            pipeline.models["shape_slat_flow_model_1024"],
            512, target_res,
            coords,
            {
                "steps": shape_slat_sampling_steps,
                "guidance_strength": shape_slat_guidance_strength,
                "guidance_rescale": shape_slat_guidance_rescale,
                "rescale_t": shape_slat_rescale_t,
            },
            49152,
        )

    # ── Stage 3: Texture SLat sampling ──────────────────────────────────────
    if pipeline_type == "512":
        tex_cond  = cond_512
        tex_model = pipeline.models["tex_slat_flow_model_512"]
    else:
        tex_cond  = cond_1024
        tex_model = pipeline.models["tex_slat_flow_model_1024"]
    progress(0.65, desc=f"Stage 3/3: Texture SLat ({tex_slat_sampling_steps} steps)...")
    yield gr.update(), empty_html, log(
        f"Stage 3/3: Sampling texture SLat ({tex_slat_sampling_steps} steps)..."
    )
    tex_slat = pipeline.sample_tex_slat(
        tex_cond, tex_model, shape_slat,
        {
            "steps": tex_slat_sampling_steps,
            "guidance_strength": tex_slat_guidance_strength,
            "guidance_rescale": tex_slat_guidance_rescale,
            "rescale_t": tex_slat_rescale_t,
        },
    )
    torch.cuda.empty_cache()

    # ── Decode & render ──────────────────────────────────────────────────────
    progress(0.88, desc="Decoding mesh...")
    yield gr.update(), empty_html, log("Decoding mesh...")
    out_mesh = pipeline.decode_latent(shape_slat, tex_slat, res)
    mesh = out_mesh[0]
    mesh.simplify(300000)

    # Skip rendering - save raw OBJ for Blender inspection
    obj_path = "/mnt/c/Users/shady/Downloads/trellis_mesh_" + str(seed) + ".obj"
    verts = mesh.vertices.cpu().float().numpy()
    faces = mesh.faces.cpu().numpy()
    with open(obj_path, "w") as _f:
        for v in verts:
            _f.write("v " + " ".join("{:.6f}".format(x) for x in v) + "\n")
        for tri in faces:
            _f.write("f " + " ".join(str(int(x)+1) for x in tri) + "\n")

    latents = (shape_slat, tex_slat, res)
    state = pack_state(latents)
    torch.cuda.empty_cache()

    done_html = (
        '<div class="previewer-container" style="padding:40px;text-align:center;">'
        '<h2>&#10003; Mesh decoded!</h2>'
        + "<p><b>Vertices:</b> {:,} &nbsp;&nbsp; <b>Faces:</b> {:,}</p>".format(len(verts), len(faces))
        + "<p><b>OBJ:</b> <code>" + obj_path + "</code></p>"
        + "<p>Blender: File &rarr; Import &rarr; Wavefront (.obj)</p>"
        + "<p>Click <b>Extract GLB</b> for the full textured model.</p>"
        + "</div>"
    )
    yield state, done_html, log(
        "Done! {:,} verts, {:,} faces saved to ".format(len(verts), len(faces)) + obj_path
    )


def extract_glb(
    state: dict,
    decimation_target: int,
    texture_size: int,
    req: gr.Request,
    progress=gr.Progress(track_tqdm=True),
):
    """Generator: yields (glb_output, download_btn, log_text) with progress updates."""
    log_lines = []
    def ts():
        return datetime.now().strftime("%H:%M:%S")
    def log(msg):
        log_lines.append(f"[{ts()}] {msg}")
        return "\n".join(log_lines)

    import queue as _queue, threading as _threading

    user_dir = os.path.join(TMP_DIR, str(req.session_hash))
    shape_slat, tex_slat, res = unpack_state(state)

    # Create a fresh stop event for this extraction run
    _stop_ev = _threading.Event()
    _stop_events[req.session_hash] = _stop_ev

    # --- Mesh decode (cached after first run) ---
    _cache_key = req.session_hash
    if _cache_key in _mesh_cache:
        yield gr.update(), gr.update(), log("Using cached mesh (skipping decode_latent)")
        _c = _mesh_cache[_cache_key]
        class _Mesh:
            vertices = _c['vertices'].cuda()
            faces    = _c['faces'].cuda()
            attrs    = _c['attrs'].cuda()
            coords   = _c['coords'].cuda()
        mesh = _Mesh()
    else:
        progress(0.05, desc="Decoding mesh for GLB export...")
        yield gr.update(), gr.update(), log("Decoding mesh for GLB export...")
        mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]
        _mesh_cache[_cache_key] = {
            'vertices': mesh.vertices.cpu(),
            'faces':    mesh.faces.cpu(),
            'attrs':    mesh.attrs.cpu(),
            'coords':   mesh.coords.cpu(),
        }
        yield gr.update(), gr.update(), log("Mesh decoded and cached for re-runs")

    progress(0.25, desc="Building GLB (decimation + texture bake)...")
    yield gr.update(), gr.update(), log(
        f"Building GLB (decimation target={decimation_target:,}, texture={texture_size}px)..."
    )
    _glb_result = [None]
    _glb_exc    = [None]
    _log_queue  = _queue.Queue()
    def _log_cb(msg):
        _log_queue.put(msg)
    def _run_to_glb():
        try:
            _glb_result[0] = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=pipeline.pbr_attr_layout,
                grid_size=res,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=decimation_target,
                texture_size=texture_size,
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                use_tqdm=True,
                verbose=True,
                log_callback=_log_cb,
                stop_event=_stop_ev,
            )
        except InterruptedError:
            _log_queue.put("[STOPPED] GLB extraction cancelled — mesh still cached, safe to retry")
        except Exception as _e:
            _glb_exc[0] = _e
        finally:
            _log_queue.put(None)  # sentinel
    _t = _threading.Thread(target=_run_to_glb, daemon=True)
    _t.start()
    while True:
        try:
            _item = _log_queue.get(timeout=0.5)
            if _item is None:
                break
            yield gr.update(), gr.update(), log(_item)
        except _queue.Empty:
            yield gr.update(), gr.update(), "\n".join(log_lines)
    _t.join()
    _stop_events.pop(req.session_hash, None)
    if _glb_exc[0] is not None:
        raise _glb_exc[0]
    if _glb_result[0] is None:
        return  # cancelled — no GLB to export
    glb = _glb_result[0]
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%dT%H%M%S") + f".{now.microsecond // 1000:03d}"
    os.makedirs(user_dir, exist_ok=True)
    glb_path = os.path.join(user_dir, f'sample_{timestamp}.glb')
    glb.export(glb_path, extension_webp=True)
    torch.cuda.empty_cache()

    progress(1.0, desc="GLB export complete!")
    yield glb_path, glb_path, log("GLB export complete!")


def stop_glb_extraction(req: gr.Request):
    """Cancel a running GLB extraction for this session."""
    ev = _stop_events.get(req.session_hash)
    if ev is not None:
        ev.set()
        return "Cancelling GLB extraction..."
    return "No active GLB extraction to cancel."


with gr.Blocks(delete_cache=(600, 600)) as demo:
    gr.Markdown("""
    ## Image to 3D Asset with [TRELLIS.2](https://microsoft.github.io/TRELLIS.2)
    * Upload an image (preferably with an alpha-masked foreground object) and click Generate to create a 3D asset.
    * Click Extract GLB to export and download the generated GLB file if you're satisfied with the result. Otherwise, try another time.
    """)
    
    with gr.Row():
        with gr.Column(scale=1, min_width=360):
            image_prompt = gr.Image(label="Image Prompt", format="png", image_mode="RGBA", type="pil", height=400)
            
            resolution = gr.Radio(["512", "1024", "1536"], label="Resolution", value="1024")
            seed = gr.Slider(0, MAX_SEED, label="Seed", value=0, step=1)
            randomize_seed = gr.Checkbox(label="Randomize Seed", value=True)
            decimation_target = gr.Slider(100000, 1000000, label="Decimation Target", value=500000, step=10000)
            texture_size = gr.Slider(1024, 4096, label="Texture Size", value=2048, step=1024)
            
            generate_btn = gr.Button("Generate")
            log_output = gr.Textbox(
                label="Status Log",
                lines=6,
                max_lines=10,
                interactive=False,
                autoscroll=True,
                
                value="Ready. Upload an image and click Generate.",
            )
                
            with gr.Accordion(label="Advanced Settings", open=False):                
                gr.Markdown("Stage 1: Sparse Structure Generation")
                with gr.Row():
                    ss_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=7.5, step=0.1)
                    ss_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=0.7, step=0.01)
                    ss_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=12, step=1)
                    ss_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=5.0, step=0.1)
                gr.Markdown("Stage 2: Shape Generation")
                with gr.Row():
                    shape_slat_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=7.5, step=0.1)
                    shape_slat_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=0.5, step=0.01)
                    shape_slat_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=12, step=1)
                    shape_slat_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=3.0, step=0.1)
                gr.Markdown("Stage 3: Material Generation")
                with gr.Row():
                    tex_slat_guidance_strength = gr.Slider(1.0, 10.0, label="Guidance Strength", value=1.0, step=0.1)
                    tex_slat_guidance_rescale = gr.Slider(0.0, 1.0, label="Guidance Rescale", value=0.0, step=0.01)
                    tex_slat_sampling_steps = gr.Slider(1, 50, label="Sampling Steps", value=12, step=1)
                    tex_slat_rescale_t = gr.Slider(1.0, 6.0, label="Rescale T", value=3.0, step=0.1)                

        with gr.Column(scale=10):
            with gr.Walkthrough(selected=0) as walkthrough:
                with gr.Step("Preview", id=0):
                    preview_output = gr.HTML(empty_html, label="3D Asset Preview", show_label=True, container=True)
                    extract_btn  = gr.Button("Extract GLB")
                    stop_glb_btn = gr.Button("Stop GLB", variant="secondary")
                with gr.Step("Extract", id=1):
                    glb_output = gr.Model3D(label="Extracted GLB", height=724, show_label=True, display_mode="solid", clear_color=(0.25, 0.25, 0.25, 1.0))
                    with gr.Row():
                        reextract_btn = gr.Button("Re-extract GLB")
                        stop_glb_btn2 = gr.Button("Stop GLB", variant="secondary")
                    download_btn = gr.DownloadButton(label="Download GLB")
                    
        with gr.Column(scale=1, min_width=172):
            examples = gr.Examples(
                examples=[
                    f'assets/example_image/{image}'
                    for image in os.listdir("assets/example_image")
                ],
                inputs=[image_prompt],
                fn=preprocess_image,
                outputs=[image_prompt],
                run_on_click=True,
                examples_per_page=18,
            )
                    
    output_buf = gr.State()
    

    # Handlers
    demo.load(start_session)
    demo.unload(end_session)
    
    image_prompt.upload(
        preprocess_image,
        inputs=[image_prompt],
        outputs=[image_prompt],
    )

    generate_btn.click(
        get_seed,
        inputs=[randomize_seed, seed],
        outputs=[seed],
    ).then(
        lambda: (gr.Walkthrough(selected=0), "Starting generation..."),
        outputs=[walkthrough, log_output],
    ).then(
        image_to_3d,
        inputs=[
            image_prompt, seed, resolution,
            ss_guidance_strength, ss_guidance_rescale, ss_sampling_steps, ss_rescale_t,
            shape_slat_guidance_strength, shape_slat_guidance_rescale, shape_slat_sampling_steps, shape_slat_rescale_t,
            tex_slat_guidance_strength, tex_slat_guidance_rescale, tex_slat_sampling_steps, tex_slat_rescale_t,
        ],
        outputs=[output_buf, preview_output, log_output],
    )
    
    extract_btn.click(
        lambda: (gr.Walkthrough(selected=1), "Starting GLB export..."),
        outputs=[walkthrough, log_output],
    ).then(
        extract_glb,
        inputs=[output_buf, decimation_target, texture_size],
        outputs=[glb_output, download_btn, log_output],
    )

    stop_glb_btn.click(
        stop_glb_extraction,
        inputs=[],
        outputs=[log_output],
    )

    reextract_btn.click(
        lambda: "Starting GLB export...",
        outputs=[log_output],
    ).then(
        extract_glb,
        inputs=[output_buf, decimation_target, texture_size],
        outputs=[glb_output, download_btn, log_output],
    )

    stop_glb_btn2.click(
        stop_glb_extraction,
        inputs=[],
        outputs=[log_output],
    )
        

# Launch the Gradio app
if __name__ == "__main__":
    os.makedirs(TMP_DIR, exist_ok=True)

    # Construct ui components
    btn_img_base64_strs = {}
    for i in range(len(MODES)):
        icon = Image.open(MODES[i]['icon'])
        MODES[i]['icon_base64'] = image_to_base64(icon)

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
    pipeline.cuda()
    
    envmap = {
        'forest': EnvMap(torch.tensor(
            cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'
        )),
        'sunset': EnvMap(torch.tensor(
            cv2.cvtColor(cv2.imread('assets/hdri/sunset.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'
        )),
        'courtyard': EnvMap(torch.tensor(
            cv2.cvtColor(cv2.imread('assets/hdri/courtyard.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
            dtype=torch.float32, device='cuda'
        )),
    }
    
    demo.launch(css=css, head=head)
