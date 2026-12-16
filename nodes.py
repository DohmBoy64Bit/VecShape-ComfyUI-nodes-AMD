"""ComfyUI nodes for VecShape (single image -> 3D mesh), INT8 DiT, 8 GB VRAM friendly.

Pipeline:  VecShape Model Loader -> VecShape Sampler (image [+ mask]) -> VecShape Decode -> MESH
The MESH output is ComfyUI's core MESH type, so SaveGLB / Preview3D / other mesh nodes work.
The mesh is the raw marching-cubes surface of the model's field: no decimation, no smoothing,
no cleanup. Only the triangle winding is made outward-facing.
"""

import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .vecshape.models import ShapeVAEDecoder, VecSetDiT
from .vecshape.models import attention as attn
from .vecshape.models.checkpoint import load_model, read_config
from .vecshape.models.quant import quantize_linears, set_matmul_mode
from .vecshape.schedulers import sample_velocity
from .vecshape.utils.mesh import SurfaceGrid

log = logging.getLogger("VecShape")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_DINO = "facebook/dinov2-large"
# int8 (W8A8) matmul is implemented in vecshape/models/quant.py but wrecked the DiT output in tests.
UI_MATMUL_MODES = ["fp16_accum", "fp16"]
MASK_MODES = ["foreground is white (RemoveBackground)", "inverted (LoadImage alpha mask)", "ignore mask"]


# ----------------------------------------------------------------------------- helpers

def _model_dirs():
    """Folders under ComfyUI/models that contain a VecShape model_index.json."""
    found = []
    roots = {folder_paths.models_dir}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.isfile(os.path.join(path, "model_index.json")):
                found.append(name)
    return found or ["VecShape_int8"]


def _log_time(label, start):
    elapsed = time.perf_counter() - start
    used = ""
    if torch.cuda.is_available():
        used = f", peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        torch.cuda.reset_peak_memory_stats()
    print(f"[VecShape] {label}: {elapsed:.2f}s{used}; attention kernels {attn.stats()}", flush=True)


def _free_vram():
    mm.unload_all_models()
    mm.soft_empty_cache()


def _check_interrupt(*_):
    mm.throw_exception_if_processing_interrupted()


class VecShapeModel:
    """Holds the CPU-resident networks; each phase moves what it needs to the GPU."""

    def __init__(self, root, dit_attention, decoder_attention, dino_source, dit_matmul="fp16_accum",
                 decoder_matmul="fp16_accum"):
        self.root = Path(root)
        config = {}
        if (self.root / "config.json").is_file():
            config = read_config(self.root / "config.json")
        index = read_config(self.root / config.get("model_index", "model_index.json"))
        dit_dir, vae_dir = index["dit"], index["vae_decoder"]
        if not (self.root / vae_dir).is_dir() and (self.root / "vea").is_dir():
            vae_dir = "vea"  # the released folder name
        vae = read_config(self.root / vae_dir / "config.json")

        start = time.perf_counter()
        self.dit = load_model(VecSetDiT, read_config(self.root / dit_dir / "config.json"),
                              self.root / dit_dir / "model.safetensors")
        # Same precision policy as upstream: remaining nn.Linear in fp16, norms stay fp32 (autocast).
        for module in self.dit.modules():
            if isinstance(module, nn.Linear):
                module.half()
        self.decoder = load_model(ShapeVAEDecoder, vae["architecture"], self.root / vae_dir / "model.safetensors")
        if dit_attention == "sage" and not attn.is_rocm():
            # Upstream CUDA tests hit NaN in the DiT at head_dim 128; the ROCm SageAttention port
            # was validated on this fork's gfx1101 test stack, so allow sage there.
            log.warning("VecShape: sage attention gives NaN in the DiT (head_dim 128) on CUDA; using auto")
            dit_attention = "auto"
        set_matmul_mode(self.dit, dit_matmul)
        if decoder_matmul == "int8":
            # The per-point layers of the field decoder dominate decode time.
            quantize_linears(self.decoder, ["field.query", "field.output", "field.ff.0", "field.ff.2"])
            set_matmul_mode(self.decoder, "int8")
        self.dit_matmul, self.decoder_matmul = dit_matmul, decoder_matmul
        print(f"[VecShape] loaded {self.root.name} in {time.perf_counter() - start:.1f}s", flush=True)

        self.mesh_config = dict(vae["mesh"])
        self.latent_scale = vae["latent_scale"]
        self.latent_shift = vae["latent_shift"]
        self.sampling = index["sampling"]
        self.vision = index["conditioning"]
        self.dit_attention = dit_attention
        self.decoder_attention = decoder_attention
        self.dino_source = dino_source.strip() or self.vision.get("model", DEFAULT_DINO)
        self.dino = None

    # -- DINOv2 -------------------------------------------------------------------------
    def _resolve_dino(self):
        source = self.dino_source
        if os.path.isdir(source):
            return source
        name = source.split("/")[-1]
        candidates = [
            os.path.join(folder_paths.models_dir, *source.split("/")),
            os.path.join(folder_paths.models_dir, "facebook", name),
            str(self.root / name),
        ]
        for path in candidates:
            if os.path.isfile(os.path.join(path, "config.json")):
                return path
        # Not on disk yet: download once into ComfyUI/models/<org>/<name> (about 1.2 GB).
        from huggingface_hub import snapshot_download

        target = candidates[0]
        print(f"[VecShape] downloading {source} to {target} (first run only)", flush=True)
        snapshot_download(source, local_dir=target,
                          allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
        return target

    def image_encoder(self):
        if self.dino is None:
            from transformers import AutoModel

            path = self._resolve_dino()
            self.dino = AutoModel.from_pretrained(path).eval().requires_grad_(False)
        return self.dino


# ----------------------------------------------------------------------------- image prep

def _prepare_condition(image, mask, mask_mode, canvas_size):
    """Faithful port of upstream prepare_image (RGBA path) for ComfyUI tensors.

    image: (H, W, 3) float in [0, 1]; mask: (H', W') float or None.
    Crops to the alpha bounding box, composites on white, pads to a centred square,
    resizes to canvas_size (bilinear). Returns (1, 3, S, S) float tensor in [0, 1].
    """
    rgb = (image[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    height, width = rgb.shape[:2]
    if mask is None or mask_mode == MASK_MODES[2]:
        alpha = np.full((height, width), 255, dtype=np.uint8)
    else:
        m = mask.float()
        if m.shape[-2:] != (height, width):
            m = torch.nn.functional.interpolate(m[None, None], size=(height, width), mode="bilinear",
                                                align_corners=False)[0, 0]
        if mask_mode == MASK_MODES[1]:
            m = 1.0 - m
        alpha = (m.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    rows, cols = np.nonzero(alpha)
    if rows.size >= 0.001 * alpha.size:
        rgb = rgb[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        alpha = alpha[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    coverage = alpha[..., None] / 255.0
    composite = (255 * (1 - coverage) + rgb * coverage).astype(np.uint8)
    picture = Image.fromarray(composite)
    side = max(picture.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    canvas = canvas.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    return TF.to_tensor(canvas).unsqueeze(0)


# ----------------------------------------------------------------------------- nodes

class VecShapeModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (_model_dirs(), {"tooltip": "Folder in ComfyUI/models with model_index.json, dit/ and vea/"}),
                "dit_attention": (attn.BACKENDS, {"default": "auto", "tooltip":
                    "Attention for the diffusion transformer. auto = exact SDPA on CUDA (cuDNN), or "
                    "SageAttention2 when installed on ROCm, else portable PyTorch SDPA. sage is strict "
                    "(no silent fallback) and stays blocked for the DiT on CUDA (NaN at head_dim 128)."}),
                "decoder_attention": (attn.BACKENDS, {"default": "auto", "tooltip":
                    "Attention for the field decoder (head_dim 64). auto = SageAttention2 when installed "
                    "on ROCm, else PyTorch SDPA (cuDNN SDPA on CUDA). sage = SageAttention2, strict "
                    "(raises if the package or configuration is unavailable)."}),
                "dit_matmul": (UI_MATMUL_MODES, {"default": "fp16_accum", "tooltip":
                    "fp16_accum = fp16-accumulate GEMMs, ~27% faster sampling, mesh practically identical "
                    "in tests. fp16 = exact (fp32 accumulate)."}),
                "decoder_matmul": (UI_MATMUL_MODES, {"default": "fp16_accum", "tooltip":
                    "Same choice for the field decoder."}),
                "dinov2": ("STRING", {"default": DEFAULT_DINO, "tooltip":
                    "HF id or local folder of the image encoder. Looked up in ComfyUI/models/facebook/ first; "
                    "downloaded there once if missing."}),
            }
        }

    RETURN_TYPES = ("VECSHAPE_MODEL",)
    RETURN_NAMES = ("vecshape_model",)
    FUNCTION = "load"
    CATEGORY = "VecShape"

    def load(self, model, dit_attention, decoder_attention, dit_matmul, decoder_matmul, dinov2):
        root = os.path.join(folder_paths.models_dir, model)
        return (VecShapeModel(root, dit_attention, decoder_attention, dinov2, dit_matmul, decoder_matmul),)


class VecShapeSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vecshape_model": ("VECSHAPE_MODEL",),
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 50, "min": 2, "max": 200,
                                  "tooltip": "Euler steps (upstream default 50). The last, zero-length step is skipped."}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "num_latents": ("INT", {"default": 4096, "min": 256, "max": 16384, "step": 256,
                                        "tooltip": "Shape tokens. The model was released with 4096."}),
                "mask_mode": (MASK_MODES, {"default": MASK_MODES[0]}),
                "keep_on_gpu": ("BOOLEAN", {"default": False, "tooltip":
                    "Keep DINOv2 + DiT in VRAM between runs (faster reruns, ~5 GB held)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Foreground mask. Connect RemoveBackground's mask."}),
            },
        }

    RETURN_TYPES = ("VECSHAPE_LATENTS", "IMAGE")
    RETURN_NAMES = ("latents", "condition_image")
    FUNCTION = "sample"
    CATEGORY = "VecShape"

    @torch.no_grad()
    def sample(self, vecshape_model, image, seed, steps, guidance_scale, num_latents, mask_mode, keep_on_gpu,
               mask=None):
        model = vecshape_model
        device = mm.get_torch_device()
        if image.shape[0] > 1:
            log.warning("VecShape: image batch of %d, using the first image", image.shape[0])
        _free_vram()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        pixels = _prepare_condition(image[0], None if mask is None else mask[0], mask_mode,
                                    model.vision.get("canvas_size", 1024)).to(device)
        encoder = model.image_encoder().to(device)
        with torch.autocast("cuda", torch.float16, cache_enabled=False):
            size = model.vision["image_size"]
            dino_in = TF.resize(pixels, [size, size], antialias=True)
            dino_in = TF.normalize(dino_in, IMAGENET_MEAN, IMAGENET_STD)
            cond = encoder(dino_in).last_hidden_state.to(pixels.dtype)
        cond = torch.cat((cond, torch.zeros_like(cond)), dim=0)
        if not keep_on_gpu:
            encoder.cpu()
            mm.soft_empty_cache()
        _log_time("image encoder", start)

        start = time.perf_counter()
        generator = torch.Generator(device=device).manual_seed(seed)
        latents = torch.randn((1, num_latents, model.dit.latent_dim), device=device, dtype=torch.float32,
                              generator=generator)
        progress = comfy.utils.ProgressBar(max(1, steps - 1))

        def on_step(index, total):
            mm.throw_exception_if_processing_interrupted()
            progress.update_absolute(index, total)

        model.dit.to(device)
        try:
            with attn.use_backend(model.dit_attention), torch.autocast("cuda", torch.float16, cache_enabled=False):
                latents = sample_velocity(model.dit, latents, cond, steps=steps, guidance_scale=guidance_scale,
                                          training_timesteps=model.sampling["training_timesteps"], callback=on_step)
        finally:
            if not keep_on_gpu:
                model.dit.cpu()
                mm.soft_empty_cache()
        _log_time(f"DiT sampling ({steps} steps, {num_latents} latents, attention={model.dit_attention}, "
                  f"matmul={model.dit_matmul})", start)

        preview = pixels[0].permute(1, 2, 0).unsqueeze(0).float().cpu()
        return ({"latents": latents.float().cpu(), "seed": seed}, preview)


class VecShapeDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vecshape_model": ("VECSHAPE_MODEL",),
                "latents": ("VECSHAPE_LATENTS",),
                "resolution": ("INT", {"default": 512, "min": 64, "max": 1024, "step": 64, "tooltip":
                    "Marching-cubes grid cells per axis. Released config uses 512."}),
                "chunk_size": ("INT", {"default": 32768, "min": 4096, "max": 262144, "step": 4096, "tooltip":
                    "Query points per decoder call. Bigger = faster but more VRAM (~40 KB per point)."}),
                "band_width": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                    "Refine cells with |tanh(field)| below this, in addition to sign-change cells. "
                    "Lower = fewer queries (faster) with a small risk of missing very thin parts."}),
                "marching_cubes": (["auto", "gpu", "cpu"], {"default": "auto", "tooltip":
                    "gpu uses diso (CUDA). cpu uses scikit-image (Lewiner). auto = gpu, falls back to cpu."}),
                "keep_on_gpu": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "decode"
    CATEGORY = "VecShape"

    @torch.no_grad()
    def decode(self, vecshape_model, latents, resolution, chunk_size, band_width, marching_cubes, keep_on_gpu):
        from comfy_api.latest import Types

        model = vecshape_model
        device = mm.get_torch_device()
        _free_vram()
        torch.cuda.reset_peak_memory_stats()
        grid = SurfaceGrid(**dict(model.mesh_config, resolution=resolution, query_budget=chunk_size,
                                  band_width=band_width))

        start = time.perf_counter()
        model.decoder.to(device)
        accum = torch.backends.cuda.matmul.allow_fp16_accumulation
        torch.backends.cuda.matmul.allow_fp16_accumulation = model.decoder_matmul == "fp16_accum"
        try:
            with attn.use_backend(model.decoder_attention), torch.autocast("cuda", torch.float16, cache_enabled=False):
                tokens = latents["latents"].to(device)
                shape_features = model.decoder((1.0 / model.latent_scale) * tokens + model.latent_shift)
                volume = grid.sample(model.decoder.field, shape_features, callback=_check_interrupt)
            del shape_features
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = accum
            if not keep_on_gpu:
                model.decoder.cpu()
                mm.soft_empty_cache()
        _log_time(f"field decode ({grid.side}^3 lattice, attention={model.decoder_attention}, "
                  f"matmul={model.decoder_matmul})", start)

        start = time.perf_counter()
        mesh = grid.extract(volume, backend=marching_cubes)
        del volume
        mm.soft_empty_cache()
        _log_time(f"marching cubes ({marching_cubes}): {len(mesh.vertices)} vertices, {len(mesh.faces)} faces", start)

        vertices = torch.from_numpy(mesh.vertices).unsqueeze(0)
        faces = torch.from_numpy(mesh.faces).long().unsqueeze(0)
        return (Types.MESH(vertices, faces),)


class VecShapeSaveOBJ:
    """Write the raw mesh (full float precision, no processing) as .obj into the output folder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "filename_prefix": ("STRING", {"default": "3d/VecShape"})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VecShape"

    def save(self, mesh, filename_prefix):
        out_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for i in range(mesh.vertices.shape[0]):
            vertices = mesh.vertices[i]
            faces = mesh.faces[i]
            if getattr(mesh, "vertex_counts", None) is not None:
                vertices = vertices[: int(mesh.vertex_counts[i])]
                faces = faces[: int(mesh.face_counts[i])]
            path = os.path.join(out_dir, f"{name}_{counter + i:05}_.obj")
            with open(path, "w", encoding="ascii") as stream:
                np.savetxt(stream, vertices.float().cpu().numpy(), fmt="v %.9g %.9g %.9g")
                np.savetxt(stream, faces.long().cpu().numpy() + 1, fmt="f %d %d %d")
            paths.append(path)
            print(f"[VecShape] saved {path}", flush=True)
        return {"ui": {"text": paths}, "result": (paths[0],)}


NODE_CLASS_MAPPINGS = {
    "VecShapeModelLoader": VecShapeModelLoader,
    "VecShapeSampler": VecShapeSampler,
    "VecShapeDecode": VecShapeDecode,
    "VecShapeSaveOBJ": VecShapeSaveOBJ,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VecShapeModelLoader": "VecShape Model Loader (INT8)",
    "VecShapeSampler": "VecShape Sampler (image -> latents)",
    "VecShapeDecode": "VecShape Decode (latents -> mesh)",
    "VecShapeSaveOBJ": "VecShape Save OBJ (raw)",
}
