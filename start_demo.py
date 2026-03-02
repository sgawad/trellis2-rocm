#!/usr/bin/env python3
"""
TRELLIS2 Gradio Demo Launcher — Local Model Edition
Shares the same extensions and model weights as ComfyUI.

Copy to WSL and run:
    python3 /mnt/c/dev/trellis/start_demo.py
OR use launch_demo.sh which handles env vars + gradio install.
"""
import os
import sys

# ── ROCm env (must be set BEFORE importing torch) ────────────────────────────
os.environ.setdefault('HSA_ENABLE_DXG_DETECTION', '1')
os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', '11.0.0')
os.environ.setdefault('PYTORCH_ROCM_ARCH', 'gfx1100')
os.environ.setdefault('LIBRARY_PATH', '/opt/rocm-7.2.0/lib')
os.environ.setdefault('LD_LIBRARY_PATH', '/opt/rocm-7.2.0/lib')
# Required by app.py
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# flash_attn not available on ROCm — use PyTorch built-in SDPA for both attention systems
os.environ.setdefault('ATTN_BACKEND', 'sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND', 'sdpa')
# Skip exhaustive MIOpen kernel benchmarking (use fast heuristic selection)
os.environ.setdefault('MIOPEN_FIND_MODE', '2')

# ── Paths ─────────────────────────────────────────────────────────────────────
APP_DIR      = os.path.expanduser('~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM/TRELLIS_2')
NODE_DIR     = os.path.expanduser('~/ComfyUI/custom_nodes/ComfyUI_TRELLIS2_SM')
TRELLIS_MODEL = os.path.expanduser('~/ComfyUI/models/TRELLIS.2-4B')
DINO_DIR     = os.path.join(NODE_DIR, 'facebookresearch/dinov3-vitl16-pretrain-lvd1689m')
RMBG_DIR     = os.path.join(NODE_DIR, 'facebookresearch/RMBG')

# app.py uses relative paths for assets/hdri/ and assets/app/ icons
os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)

# ── Sanity check ──────────────────────────────────────────────────────────────
for label, path in [
    ('TRELLIS model', TRELLIS_MODEL),
    ('DinoV3 dir',    DINO_DIR),
    ('RMBG dir',      RMBG_DIR),
]:
    if not os.path.exists(path):
        print(f'[ERROR] {label} not found: {path}')
        sys.exit(1)
    print(f'[OK]    {label}: {path}')

# ── Direct RMBG loader (bypasses AutoModelForImageSegmentation) ──────────────
# briaai/RMBG-2.0's birefnet.py is incompatible with transformers 4.53+ API
# (all_tied_weights_keys must be a dict, SwinTransformer uses .item() in init).
# Load the model class directly from local files instead.
class LocalBiRefNet:
    """Thin wrapper that loads RMBG-2.0 directly from local files.
    Bypasses AutoModelForImageSegmentation to avoid transformers 4.53+ API breakage.
    birefnet.py must use absolute imports (from .X → from X).
    """
    def __init__(self, rmbg_dir: str):
        from safetensors.torch import load_file
        import importlib

        # Add RMBG dir to path so 'from BiRefNet_config import ...' works
        if rmbg_dir not in sys.path:
            sys.path.insert(0, rmbg_dir)

        # Import fresh (don't use any cached module)
        for mod_name in list(sys.modules.keys()):
            if mod_name in ('birefnet', 'BiRefNet_config'):
                del sys.modules[mod_name]

        import BiRefNet_config as config_module
        import birefnet as birefnet_module

        config = config_module.BiRefNetConfig()
        self.model = birefnet_module.BiRefNet(config=config)
        state_dict = load_file(os.path.join(rmbg_dir, 'model.safetensors'))
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        from torchvision import transforms
        self.transform_image = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def to(self, device): self.model.to(device)
    def cuda(self):       self.model.cuda()
    def cpu(self):        self.model.cpu()

    def __call__(self, image):
        from PIL import Image as PILImage
        import torch
        from torchvision import transforms
        image_size = image.size
        input_images = self.transform_image(image).unsqueeze(0).to('cuda')
        with torch.no_grad():
            preds = self.model(input_images)[-1].sigmoid().cpu()
        pred = preds[0].squeeze()
        mask = transforms.ToPILImage()(pred).resize(image_size)
        image.putalpha(mask)
        return image


# ── Patch pipeline to use local models ───────────────────────────────────────
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor

_orig_from_pretrained = Trellis2ImageTo3DPipeline.from_pretrained

@classmethod
def _from_pretrained_local(cls, path, config_file='pipeline.json'):
    # Redirect HF repo ID → local model directory
    if path == 'microsoft/TRELLIS.2-4B':
        path = TRELLIS_MODEL
    pipeline = _orig_from_pretrained(path, config_file)

    print(f'[demo] Loading DinoV3 from {DINO_DIR}')
    pipeline.image_cond_model = DinoV3FeatureExtractor(DINO_DIR)

    print(f'[demo] Loading RMBG-2.0 from {RMBG_DIR}')
    pipeline.rembg_model = LocalBiRefNet(RMBG_DIR)

    return pipeline

Trellis2ImageTo3DPipeline.from_pretrained = _from_pretrained_local

# ── Run app.py as __main__ ────────────────────────────────────────────────────
print('[demo] Launching Gradio app...')
app_path = os.path.join(APP_DIR, 'app.py')
with open(app_path) as f:
    code = compile(f.read(), app_path, 'exec')

exec(code, {'__name__': '__main__', '__file__': app_path})
