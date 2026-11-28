# ComfyUI-VecShape

Single image → 3D mesh with [VecShape](https://github.com/DreamTechAI/VecShape), packaged for ComfyUI and 8 GB GPUs.

- **All code is MIT.** The two FlashVDM-licensed parts of the upstream release were replaced with independent code:
  - exact full cross-attention in `vecshape/models/decoder.py` (upstream used an approximate top-⅓-keys region attention);
  - a new coarse-to-fine lattice in `vecshape/utils/mesh.py`.
- **INT8 DiT** (3.8 GB instead of 15 GB). Each layer is dequantized to fp16 just before its matmul, so VRAM only holds INT8 weights.
- **Pure model output.** The mesh is the raw marching-cubes isosurface of the field. There is no decimation, smoothing, hole filling or merging. The only change is that triangle winding is made to face outward.
- **No flash-attn needed.** You can pick the attention backend for each model.

## Files

```
ComfyUI/models/VecShape_int8/          <- model (made by tools/quantize_vecshape.py)
    model_index.json  config.json
    dit/config.json   dit/model.safetensors   (int8 + per-channel scales)
    vea/config.json   vea/model.safetensors   (fp16)
ComfyUI/models/facebook/dinov2-large/  <- image encoder, downloaded on first run (~1.2 GB)
ComfyUI/models/background_removal/birefnet.safetensors   <- used by core RemoveBackground
```

## Workflow

Load `workflows/VecShape_image_to_mesh.json`:

`LoadImage → RemoveBackground (core, BiRefNet) → VecShape Sampler → VecShape Decode → Save 3D Model (GLB)`

plus a `PreviewImage` of the exact 1024² image the model is conditioned on. Use it to check cropping and the mask.

| Node | What it does |
|---|---|
| **VecShape Model Loader (INT8)** | Loads the DiT and shape decoder to CPU RAM. Chooses the attention backend for each one. |
| **VecShape Sampler** | Image + mask → DINOv2 tokens → 50-step Euler flow sampling with CFG. Outputs latents and the condition image. |
| **VecShape Decode** | Latents → shape tokens → field on an adaptive lattice → marching cubes → core `MESH`. |
| **VecShape Save OBJ (raw)** | Writes vertices and faces exactly, without GLB processing. |

The mask is foreground = white, which is what `RemoveBackground` outputs. If you feed the MASK from `LoadImage` of an RGBA PNG, set `mask_mode` to *inverted*. With no mask, the whole image is used on its own background.

## Memory plan (8 GB)

Only one phase is on the GPU at a time, and everything else is moved back to CPU:

| Phase | On GPU | Approx. peak |
|---|---|---|
| DINOv2-large | 1.2 GB fp32 weights (fp16 autocast) | ~2 GB |
| DiT, 50 steps, CFG batch 2 × 4097 tokens | 3.8 GB int8 | ~5–5.5 GB |
| Decode at res 512, chunk 32768 | 1.2 GB fp16 decoder + 513³ grid | ~3.5–4 GB |

Other ComfyUI models are unloaded at the start of each VecShape node. `keep_on_gpu` skips offloading so reruns are faster. Only turn it on in one node at a time on 8 GB.

## Measured (RTX 5050 Laptop 8 GB, 50 steps, 4096 latents, res 512)

| Setting | Image enc. | DiT sampling | Decode + MC | Total | Mesh vs exact |
|---|---|---|---|---|---|
| exact (fp16, auto/auto) | 17 s* | 174 s | 36 s | ~233 s | reference |
| **defaults** (fp16_accum, DiT auto, decoder sage) | 11 s | **126 s** | **23 s** | **~165 s** | 0.84 vox mean chamfer (noise floor 0.69) |
| int8 W8A8 matmul (removed from UI) | | 239 s | | | broken shape |
| sage in DiT (blocked) | | | | | NaN |

\* includes the first CUDA init. Peak VRAM was 4.8 GiB, and the output was 1.71 M faces, watertight. The DiT is bound by GPU compute, at about 62 TFLOP per step.

## Speed / quality knobs to benchmark

Every run prints timings, peak VRAM and the attention kernels that actually ran, for example
`[VecShape] DiT sampling (...): 41.2s, peak VRAM 5.31 GiB; attention kernels {'sdpa_cudnn': 2450}`.

1. **Attention backend** (Loader), for the DiT and the decoder separately:
   - `auto`: cuDNN SDPA, falling back to SDPA. Exact. Start here.
   - `sdpa_flash` / `sdpa_efficient` / `sdpa`: other exact PyTorch kernels.
   - `sage`: SageAttention 2.2 with INT8 QK. Usually the fastest, with near-lossless quality.
   - `kitchen_int8`: comfy_kitchen INT8 attention.
   - `flash_attn`: only if the flash-attn package is installed.

   A backend that can't run a given shape logs one warning and falls back to SDPA. The decoder field has head_dim 64 and runs millions of queries against 4096 keys, so this is where the attention choice matters most.
2. **chunk_size** (Decode): larger is faster until VRAM runs out. Try 32768 → 65536 → 131072.
3. **band_width** (Decode): 0.95 is the released setting. Lower values (0.5–0.7) evaluate far fewer points. Cells where the sign changes are always refined, so the surface itself can't be skipped. Only very thin parts that fall between coarse samples are at risk.
4. **steps** (Sampler): 50 is the default. Try 30 or 25 and compare.
5. **resolution** (Decode): 512 is the released setting. Higher values only sample the same field more densely, and the level of detail is set by the 4096 latents. That matches your friend's result of no gain at 1024 or 1536. Above 512 the meshes just get heavier, and 768 or more needs a lot more VRAM in the grid stage.

## Changes vs upstream that don't change the result

- The last Euler step has dt = 0 in the upstream schedule, so it is skipped. This saves one of the 50 DiT calls.
- The decoder's key/value projection is computed once per mesh instead of once per chunk.
- Marching cubes runs on the GPU (`diso`), with scikit-image as the fallback.
- The image preprocessing matches upstream's RGBA path: crop to the mask bounding box, composite on white, centre-pad to a square, bilinear resize to 1024, then 518 for DINOv2. Upstream's RGB-only path swaps R and B by accident. This port always feeds correct RGB.

## Re-quantizing

```
python_embeded\python.exe -I custom_nodes\ComfyUI-VecShape\tools\quantize_vecshape.py <original VecShape folder> models\VecShape_int8 [--vae-int8]
```
