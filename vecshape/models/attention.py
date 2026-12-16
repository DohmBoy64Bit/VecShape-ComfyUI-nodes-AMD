"""Selectable attention backends for VecShape.

Every caller uses the (batch, sequence, heads, head_dim) layout, non-causal,
no mask, default 1/sqrt(head_dim) scale. Pick a backend globally with
``set_backend`` or for one block of code with ``use_backend``.

Backends
--------
auto            sdpa_cudnn -> sdpa (exact, fastest exact path available)
sdpa            torch.nn.functional.scaled_dot_product_attention, torch picks the kernel
sdpa_cudnn      SDPA restricted to the cuDNN kernel (exact; very fast on RTX 40/50)
sdpa_flash      SDPA restricted to PyTorch's built-in FlashAttention-2 kernel (exact)
sdpa_efficient  SDPA restricted to the memory-efficient kernel (exact)
sage            SageAttention 2 (INT8 QK, FP8/FP16 PV) - fastest, ~lossless
kitchen_int8    comfy_kitchen INT8 attention (Hadamard-rotated INT8 QKV)
flash_attn      flash-attn package, if installed (exact)

If a backend cannot run a given shape/dtype it falls back to plain SDPA and
logs that once per (backend, shape).
"""

import contextlib
import logging

import torch
from torch.nn import functional as F

log = logging.getLogger("VecShape")

BACKENDS = ["auto", "sdpa", "sdpa_cudnn", "sdpa_flash", "sdpa_efficient", "sage", "kitchen_int8", "flash_attn"]

_current = "auto"
_rejected = set()
_counts = {}


def set_backend(name):
    global _current
    if name not in BACKENDS:
        raise ValueError(f"Unknown attention backend {name!r}; choose from {BACKENDS}")
    _current = name


def get_backend():
    return _current


@contextlib.contextmanager
def use_backend(name):
    previous = _current
    set_backend(name)
    try:
        yield
    finally:
        set_backend(previous)


def stats(reset=True):
    """Which kernels actually ran since the last call: {backend: calls}."""
    result = dict(_counts)
    if reset:
        _counts.clear()
    return result


def _count(name):
    _counts[name] = _counts.get(name, 0) + 1


# --------------------------------------------------------------------------- kernels

def _sdpa(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def _sdpa_only(kernel):
    def run(q, k, v):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(getattr(SDPBackend, kernel)):
            return _sdpa(q, k, v)

    return run


def _sage(q, k, v):
    from sageattention import sageattn

    return sageattn(q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout="NHD", is_causal=False)


def _kitchen_int8(q, k, v):
    import comfy_kitchen

    if not comfy_kitchen.int8_attention_is_available(q.device):
        raise RuntimeError("comfy_kitchen INT8 attention is not available on this GPU")
    out = comfy_kitchen.int8_attention(
        q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    )
    return out.transpose(1, 2)


def _flash_attn(q, k, v):
    from flash_attn import flash_attn_func

    return flash_attn_func(q, k, v)


_KERNELS = {
    "sdpa": _sdpa,
    "sdpa_cudnn": _sdpa_only("CUDNN_ATTENTION"),
    "sdpa_flash": _sdpa_only("FLASH_ATTENTION"),
    "sdpa_efficient": _sdpa_only("EFFICIENT_ATTENTION"),
    "sage": _sage,
    "kitchen_int8": _kitchen_int8,
    "flash_attn": _flash_attn,
}
_LOW_PRECISION_ONLY = {"sdpa_cudnn", "sdpa_flash", "sage", "kitchen_int8", "flash_attn"}


def _is_rocm():
    return getattr(torch.version, "hip", None) is not None


def attention(query, key, value):
    """Softmax attention of every query over every key."""
    dtype = value.dtype
    query, key = query.to(dtype), key.to(dtype)
    if _current == "auto":
        # cuDNN SDPA is CUDA-only; on ROCm/HIP go straight to PyTorch's portable SDPA.
        chain = ["sdpa"] if _is_rocm() else ["sdpa_cudnn", "sdpa"]
    else:
        chain = [_current, "sdpa"]
    for name in chain:
        if name == "sdpa":
            break
        if not query.is_cuda or (name in _LOW_PRECISION_ONLY and dtype not in (torch.float16, torch.bfloat16)):
            continue
        signature = (name, query.shape[-1], dtype)
        if signature in _rejected:
            continue
        try:
            out = _KERNELS[name](query, key, value)
            _count(name)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:  # unsupported shape/GPU/missing package -> fall back
            _rejected.add(signature)
            log.warning("VecShape attention: %s unavailable for head_dim=%d (%s); falling back",
                        name, query.shape[-1], str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__)
    _count("sdpa")
    return _sdpa(query, key, value)
