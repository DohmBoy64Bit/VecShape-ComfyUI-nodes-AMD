# ComfyUI-VecShape (AMD ROCm fork)

Single image → 3D mesh with [VecShape](https://github.com/DreamTechAI/VecShape), packaged for ComfyUI and 8 GB GPUs.

This repository is a fork of [Mstafa-awad/VecShape-ComfyUI-nodes](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes) that adds AMD ROCm support and a ROCm-tested workflow. The nodes, bundled `vecshape` code, INT8 model path and license are otherwise the upstream project's work. Fork-specific changes are listed first; the original upstream documentation follows.

## Changes in this fork

- **ROCm-safe `auto` attention** (`vecshape/models/attention.py`): on ROCm/HIP, `auto` selects PyTorch's portable `sdpa` directly instead of trying the CUDA-only `sdpa_cudnn` kernel first. CUDA behaviour is unchanged.
- **Loader default** (`nodes.py`): `decoder_attention` now defaults to `auto` instead of `sage`. SageAttention is optional: when it is not installed, `auto` uses portable PyTorch SDPA; selecting `sage` explicitly raises an actionable error rather than silently falling back.
- **ROCm workflow**: added [`workflows/VecShape_image_to_mesh_rocm.json`](./workflows/VecShape_image_to_mesh_rocm.json). It is the upstream graph with `auto` attention for both DiT and decoder, the loader explicitly set to `VecShape_int8`, `SaveGLB` writing `3d/VecShape`, and an added `VecShapeSaveOBJ` raw-OBJ saver writing `3d/VecShape_raw`. The `LoadImage` widget points at `example.png`; pick your own image in the node.
- **SageAttention on ROCm** (`vecshape/models/attention.py`, `nodes.py`): when `sageattention-rocm` is installed, `auto` prefers SageAttention for both DiT and decoder on ROCm; otherwise it uses portable PyTorch SDPA. Selecting `sage` explicitly is strict — missing package, unsupported tensor configuration or a kernel failure raises an error with context instead of silently falling back. On CUDA the DiT `sage` block remains (upstream saw NaN at head_dim 128); on ROCm it is allowed. Optional dependencies are in [`requirements-amd-sage.txt`](./requirements-amd-sage.txt).

## Tested environment

The fork changes were verified with complete image-to-mesh prompts on this setup:

| Component | Version |
| --- | --- |
| OS | Windows 11 |
| GPU | AMD Radeon RX 7800 XT 16 GB (RDNA 3, `gfx1101`) |
| Python | 3.12.10 |
| PyTorch | 2.15.0+rocm10.2.0 (HIP 7.17.26434) |
| torchvision | 0.29.2+rocm10.2.0 |
| ComfyUI | 0.49.0 (run from the portable AMD build's `ComfyUI` folder, using the ROCm venv above instead of its embedded Python) |
| Node | this fork, based on upstream commit `3afe2c5` |
| Optional SageAttention (tested) | `sageattention-rocm==2.2.0.post2`, `triton-windows==3.9.0.post30`, `rocm-sdk-devel==10.2.0` |

Only this combination was executed. Other AMD GPUs, ROCm versions, ComfyUI releases and the upstream CUDA setup were not re-verified by this fork.

## Install on AMD ROCm (Windows)

The tested setup uses a Python 3.12 virtual environment with AMD's ROCm 10.2 PyTorch wheels, the ComfyUI requirements installed into that same venv, and the INT8 model produced from the original VecShape weights.

The VecShape Python environment was created following the [VecShape `amd-rocm-windows` instructions](https://github.com/NomadWithoutAHome/vecshape/tree/amd-rocm-windows). The essential steps, run from the ComfyUI folder, are:

1. **Create a Python 3.12 venv and install the ROCm PyTorch wheels** (verified versions for `gfx1101`):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ `
     "torch[device-gfx1101]==2.15.0+rocm10.2.0" `
     "torchvision[device-gfx1101]==0.29.2+rocm10.2.0"
   ```

   Confirm the GPU is visible before continuing:

   ```powershell
   python -c "import torch; print('PyTorch:', torch.__version__); print('HIP:', torch.version.hip); print('GPU available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not found')"
   ```

   Observed in the tested environment: `PyTorch: 2.15.0+rocm10.2.0`, `HIP: 7.17.26434`, `GPU available: True`, `Device: AMD  Radeon RX 7800 XT`.

2. **Install ComfyUI's requirements without replacing the ROCm PyTorch build.** From the `ComfyUI` directory (tested with ComfyUI 0.49.0 requirements):

   ```bash
   printf 'torch==2.15.0+rocm10.2.0\ntorchvision==0.29.2+rocm10.2.0\n' > constraints.txt
   python -m pip install -r requirements.txt -c constraints.txt
   ```

   This installed ComfyUI 0.49.0 dependencies such as `comfy-kitchen==0.2.44`, `comfy-aimdo==0.6.2`, `comfyui-frontend-package==1.61.21`, `torchsde==0.2.6`, `aiohttp`, `av`, `SQLAlchemy`, `alembic` and `spandrel` while keeping `torch==2.15.0+rocm10.2.0` and `torchvision==0.29.2+rocm10.2.0` unchanged.

3. **Install this fork as a custom node** and its Python requirements:

   ```bash
   git clone https://github.com/DohmBoy64Bit/VecShape-ComfyUI-nodes-AMD.git custom_nodes/ComfyUI-VecShape
   python -m pip install -r custom_nodes/ComfyUI-VecShape/requirements.txt
   ```

   The node's requirements are `transformers`, `huggingface_hub` and `scikit-image`; in the tested venv they were already present from the VecShape environment.

4. **Optional — enable SageAttention on ROCm.** This installs the ROCm port of SageAttention 2 (`sageattention-rocm`) plus its Windows prerequisites. None of these packages replace PyTorch.

   ```bash
   python -m pip install -r custom_nodes/ComfyUI-VecShape/requirements-amd-sage.txt
   ```

   That file pins `triton-windows>=3.9,<3.10` (tested: 3.9.0.post30), `rocm-sdk-devel==10.2.0` from AMD's `whl-next` index (tested: 10.2.0) and `sageattention-rocm==2.2.0.post2`. With it installed, the loader's `auto` setting uses SageAttention on ROCm for the DiT and decoder. The first RDNA3 call compiles the native `gfx11` kernel with hipRTC (about 23 s in a standalone test; cached under `%LOCALAPPDATA%\sageattention\cache`, later calls milliseconds). Set `SAGEATTN_NATIVE=0` to force the Triton fallback; `SAGEATTN_NATIVE=1` requires the native kernel and raises if it cannot run.

5. **Create the INT8 model.** The node is designed around the quantized INT8 checkpoint (3.8 GB instead of 15 GB). Put the original VecShape weights in a source folder with `dit/model.safetensors`, the JSON configs and `model_index.json`, and name the VAE decoder folder `vea` (`vea/model.safetensors`) — the Hugging Face snapshot names it `vae_decoder`, so copy or rename that folder to `vea`. Then run:

   ```bash
   python custom_nodes/ComfyUI-VecShape/tools/quantize_vecshape.py ../VecShape_src models/VecShape_int8
   ```

   Replace `../VecShape_src` with the path to your source folder. On the tested machine the quantizer converted the DiT from 15.06 GB to 3.77 GB INT8 (264 int8 tensors, 0.97 % mean relative error, 1.87 % max) and the VAE from 2.38 GB to 1.19 GB fp16. The resulting folder must contain `model_index.json`, `config.json`, `dit/config.json`, `dit/model.safetensors`, `vea/config.json`, `vea/model.safetensors` and `quantization.json`.

6. **Make the supporting models available:**
   - `models/background_removal/birefnet.safetensors` — used by ComfyUI's core `RemoveBackground` node.
   - `models/facebook/dinov2-large/` — image encoder (`config.json`, `model.safetensors`, about 1.2 GB). The loader downloads it there on first use if missing; the tested run used a pre-downloaded copy.
   - Put your input image in `ComfyUI/input/` and select it in the `LoadImage` node.

7. **Start ComfyUI with the same venv's Python**, from the `ComfyUI` directory:

   ```bash
   python main.py --listen 127.0.0.1 --port 8188
   ```

   Open `http://127.0.0.1:8188` and load [`workflows/VecShape_image_to_mesh_rocm.json`](./workflows/VecShape_image_to_mesh_rocm.json) (copy it into `ComfyUI/user/default/workflows/` to pick it from the workflow list).

8. **Queue the prompt.** With the workflow's default prefixes, outputs are written to `output/3d/`: `VecShape_*.glb` from core `SaveGLB` and `VecShape_raw_*.obj` from `VecShapeSaveOBJ` (the tested runs below used the GLB prefix `3d/VecShape_humanoid`).

## Measured on RX 7800 XT (this fork)

Settings for both runs: 50 steps, 4096 latents, guidance scale 5.0, seed 0, resolution 512, chunk size 32768, band width 0.95, `dit_attention=auto`, `decoder_attention=auto`, `dit_matmul=fp16_accum`, `decoder_matmul=fp16_accum`, `keep_on_gpu=false`, `marching_cubes=auto`. Input: one 1024×1024 RGB humanoid image; the mask came from core `RemoveBackground` (BiRefNet). Timings are from the ComfyUI server log; VRAM peaks are from `torch.cuda.max_memory_allocated()` inside each node.

### PyTorch SDPA baseline (before SageAttention was installed)

| Phase | Time | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| Load INT8 model to CPU | 12.7 s | — | DiT (264 int8 linear layers) and VAE decoder both loaded on CPU |
| Image encoder (DINOv2-large) | 4.22 s | 1.27 GiB | runs after the BiRefNet background mask |
| DiT sampling (49 non-zero steps, 4096 latents) | 102.49 s | 4.76 GiB | 2,450 `sdpa` calls; includes moving the DiT between CPU and GPU |
| Field decode (513³ lattice) | 11.03 s | 3.11 GiB | 141 `sdpa` calls |
| Marching cubes | 2.15 s | 1.01 GiB | CPU fallback via scikit-image |
| ComfyUI prompt (whole graph) | 137.33 s | — | first run; includes graph overhead |

Baseline mesh: 370,168 vertices, 740,360 faces, 32.4 MB OBJ; bounds 0.786 × 2.0 × 0.451; trimesh reported `is_watertight=True`, `is_winding_consistent=True`. The core `SaveGLB` node also wrote a 13.3 MB GLB with the same 370,168 vertices / 740,360 faces.

### SageAttention ROCm (`auto`, with `sageattention-rocm` installed)

| Phase | Time | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| Load INT8 model to CPU | 12.1 s | — | same model |
| Image encoder (DINOv2-large) | 4.02 s | 1.27 GiB | not a VecShape attention backend call |
| DiT sampling (49 non-zero steps, 4096 latents) | 86.43 s | 4.81 GiB | 2,450 `sage` calls; includes moving the DiT between CPU and GPU |
| Field decode (513³ lattice) | 7.63 s | 3.11 GiB | 141 `sage` calls |
| Marching cubes | 2.10 s | 1.01 GiB | CPU fallback via scikit-image |
| ComfyUI prompt (whole graph) | 116.66 s | — | same graph and input |

Speedup versus the SDPA baseline: DiT sampling 102.49 → 86.43 s (1.19×), field decode 11.03 → 7.63 s (1.45×), whole prompt 137.33 → 116.66 s (1.18×). Attention calls in the log changed from `{'sdpa': 2450}` / `{'sdpa': 141}` to `{'sage': 2450}` / `{'sage': 141}`.

SageAttention mesh: 369,463 vertices, 738,934 faces, watertight and winding-consistent; bounds [-0.3919, -1.0001, -0.2206] to [0.3928, 0.9990, 0.2302]. Compared with the SDPA baseline: volume −0.046 %, surface area −0.153 %, bounding-box extents within 0.2 %, and 100,000-point surface-sampled chamfer mean 0.00348, median 0.00328, p95 0.00650, max 0.01361 model units. `SaveGLB` was also exercised with the SageAttention mesh: a 13.3 MB GLB with the same 369,463 vertices / 738,934 faces, watertight and winding-consistent.

### Attention kernel microbenchmarks (RX 7800 XT, fp16, NHD, non-causal)

Median of 5 runs after warm-up, run sequentially on an otherwise idle GPU (15.84 GiB free before each pass). Native = `SAGEATTN_NATIVE=1` (forces the hipRTC gfx11 kernel, raising if unavailable); Triton = `SAGEATTN_NATIVE=0`; SDPA = the node's `F.scaled_dot_product_attention` transpose path. For SDPA queries longer than 4096 rows, the query dimension is processed in 4096-row slices (same math; avoids a multi-GB attention-matrix allocation). Peak is `torch.cuda.max_memory_allocated()` during the timed loop. Cos sim and max abs err compare native SageAttention with SDPA on the same random inputs.

| Shape (q × k) | Native sage | Triton sage | SDPA | Speedup (native vs SDPA) | Cos sim | Max abs err | Native peak | Triton peak | SDPA peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DiT self: 2×4097×24×128 | 9.32 ms | 12.88 ms | 127.36 ms | 13.7× | 0.9999211 | 0.00562 | 384 MiB | 384 MiB | 7490 MiB |
| DiT cross: q 4097, kv 1370, 24×128 | 3.82 ms | 5.25 ms | 37.39 ms | 9.8× | 0.9999218 | 0.00854 | 320 MiB | 320 MiB | 2697 MiB |
| Decoder self: 1×4096×24×64 | 3.65 ms | 3.58 ms | 43.30 ms | 11.9× | 0.9999266 | 0.00409 | 96 MiB | 96 MiB | 3600 MiB |
| Field cross: q 8192, kv 4096, 24×64 | 4.59 ms | 5.02 ms | 84.84 ms | 18.5× | 0.9999271 | 0.00757 | 126 MiB | 120 MiB | 3636 MiB |
| Field chunk: q 32768, kv 4096, 24×64 | 17.18 ms | 18.95 ms | 347.82 ms | 20.2× | 0.9999260 | 0.00952 | 378 MiB | 366 MiB | 3852 MiB |

Native is faster on four of the five shapes; Triton is marginally faster only on decoder self-attention (3.58 vs 3.65 ms). Both have cosine ≥ 0.99992 against SDPA and use 0.1–0.4 GiB in these shapes, versus 2.6–7.5 GiB for SDPA (7.5 GiB for the 4097-token DiT self-attention alone). First-call timings ranged from 5.9 to 1722.9 ms for native (one-time kernel/cache loading) and 6.1 to 1190.4 ms for Triton (JIT compile).

The first standalone SageAttention call compiled the native gfx11 kernel with hipRTC in 23.26 s; the second call took 9 ms. The compiled kernel is cached at `%LOCALAPPDATA%\sageattention\cache\native\`.

## ROCm notes and limitations

- **Attention backends.** On ROCm, `auto` prefers SageAttention for the DiT and decoder when `sageattention-rocm` is installed and the tensor configuration is supported; otherwise it uses portable PyTorch SDPA (`sdpa` can always be forced). Selecting `sage` explicitly is strict: a missing package, unsupported configuration or kernel error raises an error with context and does not silently fall back to SDPA. In the tested PyTorch 2.15.0+rocm10.2.0 build, forcing `sdpa_cudnn`, `sdpa_flash` or `sdpa_efficient` raised `RuntimeError: No available kernel` on a test shape; the non-sage path catches that and falls back to plain SDPA. `comfy_kitchen` 0.2.44 is installed as a ComfyUI dependency but reports `int8_attention_is_available` as `False` on this ROCm device, so `kitchen_int8` falls back to SDPA; `flash_attn` is not installed.
- **SageAttention notes.** `sageattention-rocm==2.2.0.post2` was validated upstream on ROCm 7.2.1 / PyTorch 2.9.1; this fork tested it on the newer ROCm 10.2 / PyTorch 2.15 stack above, with both the native gfx11 kernel and the forced Triton fallback. The native kernel handles the VecShape shapes tested (head dims 64 and 128, fp16, NHD, no mask, unequal q/kv lengths allowed); masked attention, FP8 P·V (RDNA3 has no FP8 matrix instructions) and non-fp16/bf16 inputs are unsupported by the native path. `triton-windows` prints a benign warning that `TRITON_DEFAULT_FP_FUSION` is unset.
- **fp16 accumulation.** `torch.backends.cuda.matmul.allow_fp16_accumulation` is available in this ROCm build: a 512×512 fp16 matmul ran finite with 2.07e-4 relative error versus an fp32 reference. The upstream "~27 % faster sampling" claim was measured on CUDA and is not claimed for ROCm.
- **Marching cubes.** `diso` (GPU marching cubes) was not installed, so `auto` used the slower CPU scikit-image path (2.1–2.5 s across the runs here). Selecting `gpu` without `diso` raises an error.
- **Untested on ROCm:** `keep_on_gpu=true`, the INT8 W8A8 matmul mode (hidden from the UI upstream), `--vae-int8`, bf16 inputs through the node, `SAGEATTN_ROCM_CONFIG` tuning, and GPUs other than the RX 7800 XT.
- **Upstream measurements** below were made by the upstream author on an RTX 5050 Laptop 8 GB with CUDA; they were not re-run for this fork.

---

## Upstream documentation

The following sections are from [Mstafa-awad/VecShape-ComfyUI-nodes](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes), kept for reference.

### Features

- **All code is MIT.** The two FlashVDM-licensed parts of the upstream release were replaced with independent code:
  - exact full cross-attention in `vecshape/models/decoder.py` (upstream used an approximate top-⅓-keys region attention);
  - a new coarse-to-fine lattice in `vecshape/utils/mesh.py`.
- **INT8 DiT** (3.8 GB instead of 15 GB). Each layer is dequantized to fp16 just before its matmul, so VRAM only holds INT8 weights.
- **Pure model output.** The mesh is the raw marching-cubes isosurface of the field. There is no decimation, smoothing, hole filling or merging. The only change is that triangle winding is made to face outward.
- **No flash-attn needed.** You can pick the attention backend for each model.

### Files

```text
ComfyUI/models/VecShape_int8/          <- model (made by tools/quantize_vecshape.py)
    model_index.json  config.json
    dit/config.json   dit/model.safetensors   (int8 + per-channel scales)
    vea/config.json   vea/model.safetensors   (fp16)
ComfyUI/models/facebook/dinov2-large/  <- image encoder, downloaded on first run (~1.2 GB)
ComfyUI/models/background_removal/birefnet.safetensors   <- used by core RemoveBackground
```

### Workflow

Upstream workflow: `workflows/VecShape_image_to_mesh.json`. On ROCm use the fork's [`workflows/VecShape_image_to_mesh_rocm.json`](./workflows/VecShape_image_to_mesh_rocm.json).

`LoadImage → RemoveBackground (core, BiRefNet) → VecShape Sampler → VecShape Decode → Save 3D Model (GLB)`

plus a `PreviewImage` of the exact 1024² image the model is conditioned on. Use it to check cropping and the mask.

| Node | What it does |
| --- | --- |
| **VecShape Model Loader (INT8)** | Loads the DiT and shape decoder to CPU RAM. Chooses the attention backend for each one. |
| **VecShape Sampler** | Image + mask → DINOv2 tokens → 50-step Euler flow sampling with CFG. Outputs latents and the condition image. |
| **VecShape Decode** | Latents → shape tokens → field on an adaptive lattice → marching cubes → core `MESH`. |
| **VecShape Save OBJ (raw)** | Writes vertices and faces exactly, without GLB processing. |

The mask is foreground = white, which is what `RemoveBackground` outputs. If you feed the MASK from `LoadImage` of an RGBA PNG, set `mask_mode` to *inverted*. With no mask, the whole image is used on its own background.

### Memory plan (8 GB)

Only one phase is on the GPU at a time, and everything else is moved back to CPU:

| Phase | On GPU | Approx. peak |
| --- | --- | --- |
| DINOv2-large | 1.2 GB fp32 weights (fp16 autocast) | ~2 GB |
| DiT, 50 steps, CFG batch 2 × 4097 tokens | 3.8 GB int8 | ~5–5.5 GB |
| Decode at res 512, chunk 32768 | 1.2 GB fp16 decoder + 513³ grid | ~3.5–4 GB |

Other ComfyUI models are unloaded at the start of each VecShape node. `keep_on_gpu` skips offloading so reruns are faster. Only turn it on in one node at a time on 8 GB.

### Measured upstream (RTX 5050 Laptop 8 GB, CUDA)

Upstream author's measurements, not re-run in this fork:

| Setting | Image enc. | DiT sampling | Decode + MC | Total | Mesh vs exact |
| --- | --- | --- | --- | --- | --- |
| exact (fp16, auto/auto) | 17 s* | 174 s | 36 s | ~233 s | reference |
| **defaults** (fp16_accum, DiT auto, decoder sage) | 11 s | **126 s** | **23 s** | **~165 s** | 0.84 vox mean chamfer (noise floor 0.69) |
| int8 W8A8 matmul (removed from UI) | | 239 s | | | broken shape |
| sage in DiT (blocked) | | | | | NaN |

### Speed / quality knobs to benchmark

Every run prints timings, peak VRAM and the attention kernels that actually ran, for example
`[VecShape] DiT sampling (...): 41.2s, peak VRAM 5.31 GiB; attention kernels {'sdpa_cudnn': 2450}`.

1. **Attention backend** (Loader), for the DiT and the decoder separately:
   - `auto`: cuDNN SDPA on CUDA; SageAttention on ROCm when installed, else portable SDPA. Start here. The SDPA path is exact; SageAttention is INT8-quantized (cosine ≥ 0.99992 vs SDPA in the fork's tests).
   - `sdpa`: PyTorch SDPA (exact; works in the tested ROCm build). `sdpa_cudnn` / `sdpa_flash` / `sdpa_efficient`: other exact kernels, not available in the tested ROCm build (they fall back to `sdpa`).
   - `sage`: SageAttention 2.2 with INT8 QK. Strict when selected (raises instead of silently falling back). On ROCm install `sageattention-rocm` (see fork install notes); on CUDA the DiT keeps its upstream NaN block.
   - `kitchen_int8`: comfy_kitchen INT8 attention.
   - `flash_attn`: only if the flash-attn package is installed.

   A backend that can't run a given shape logs one warning and falls back to SDPA (except explicit `sage`, which raises). The decoder field has head_dim 64 and runs millions of queries against 4096 keys, so this is where the attention choice matters most.
2. **chunk_size** (Decode): larger is faster until VRAM runs out. Try 32768 → 65536 → 131072.
3. **band_width** (Decode): 0.95 is the released setting. Lower values (0.5–0.7) evaluate far fewer points. Cells where the sign changes are always refined, so the surface itself can't be skipped. Only very thin parts that fall between coarse samples are at risk.
4. **steps** (Sampler): 50 is the default. Try 30 or 25 and compare.
5. **resolution** (Decode): 512 is the released setting. Higher values only sample the same field more densely, and the level of detail is set by the 4096 latents. Above 512 the meshes just get heavier, and 768 or more needs a lot more VRAM in the grid stage.

### Changes vs upstream VecShape that don't change the result

- The last Euler step has dt = 0 in the upstream schedule, so it is skipped. This saves one of the 50 DiT calls.
- The decoder's key/value projection is computed once per mesh instead of once per chunk.
- Marching cubes runs on the GPU (`diso`) when installed, with scikit-image as the fallback (the tested ROCm environment used the CPU fallback).
- The image preprocessing matches upstream's RGBA path: crop to the mask bounding box, composite on white, centre-pad to a square, bilinear resize to 1024, then 518 for DINOv2. Upstream's RGB-only path swaps R and B by accident. This port always feeds correct RGB.

### Re-quantizing

```bash
python custom_nodes/ComfyUI-VecShape/tools/quantize_vecshape.py ../VecShape_src models/VecShape_int8
```

The source folder must contain `dit/model.safetensors` and `vea/model.safetensors`; optional `--vae-int8` also quantizes the VAE (not tested on ROCm).

### License

MIT — see [LICENSE](./LICENSE). Original project: [Mstafa-awad/VecShape-ComfyUI-nodes](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes).
