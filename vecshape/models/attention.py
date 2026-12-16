"""Selectable attention backends for VecShape.

Every caller uses the (batch, sequence, heads, head_dim) layout, non-causal,
no mask, default 1/sqrt(head_dim) scale. Pick a backend globally with
``set_backend`` or for one block of code with ``use_backend``.

Backends
--------
auto            CUDA: sdpa_cudnn -> sdpa. ROCm: sage (when installed) -> sdpa
sdpa            torch.nn.functional.scaled_dot_product_attention, torch picks the kernel
sdpa_cudnn      SDPA restricted to the cuDNN kernel (exact; very fast on RTX 40/50, CUDA only)
sdpa_flash      SDPA restricted to PyTorch's built-in FlashAttention-2 kernel (exact)
sdpa_efficient  SDPA restricted to the memory-efficient kernel (exact)
sage            SageAttention 2 (INT8 QK, FP16/FP8 PV) - fastest, ~lossless; strict when selected
kitchen_int8    comfy_kitchen INT8 attention (Hadamard-rotated INT8 QKV)
flash_attn      flash-attn package, if installed (exact)

In ``auto`` a backend that cannot run a given shape/dtype falls back to plain
SDPA and logs that once per (backend, shape). Selecting ``sage`` explicitly is
strict: a missing package, unsupported configuration or kernel error is raised
instead of silently falling back to SDPA.
"""

import contextlib
import importlib.util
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


class SageUnavailable(RuntimeError):
    """SageAttention is not installed or cannot run this configuration."""


def _sage_installed():
    return importlib.util.find_spec("sageattention") is not None


def _sage_unsupported(q, k, v):
    """Return a reason string when SageAttention cannot run these tensors, else None."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return "inputs are not on a CUDA/ROCm GPU"
    if q.dtype not in (torch.float16, torch.bfloat16):
        return f"unsupported dtype {q.dtype} (expected float16 or bfloat16)"
    if q.shape[-1] != k.shape[-1] or v.shape[-1] != q.shape[-1]:
        return "q/k/v head dimensions differ"
    if q.shape[-1] > 256:
        return f"head_dim {q.shape[-1]} > 256"
    return None


def _sage(q, k, v):
    try:
        from sageattention import sageattn
    except ModuleNotFoundError as exc:
        if exc.name == "sageattention":
            raise SageUnavailable(
                "sageattention is not installed (AMD ROCm: install sageattention-rocm with matching "
                "triton-windows and rocm-sdk-devel; NVIDIA: install sageattention)"
            ) from exc
        raise RuntimeError(f"VecShape attention: sageattention is installed but a dependency is missing: {exc}") from exc
    except ImportError as exc:
        raise RuntimeError(f"VecShape attention: sageattention could not be imported: {exc}") from exc
    try:
        out = sageattn(q.contiguous(), k.contiguous(), v.contiguous(), tensor_layout="NHD", is_causal=False)
    except Exception as exc:
        raise RuntimeError(
            f"VecShape attention: sage backend failed for q={tuple(q.shape)} k={tuple(k.shape)} dtype={q.dtype}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if tuple(out.shape) != tuple(q.shape):
        raise RuntimeError(
            f"VecShape attention: sage backend returned shape {tuple(out.shape)}, expected {tuple(q.shape)}"
        )
    return out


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


def is_rocm():
    return getattr(torch.version, "hip", None) is not None


def attention(query, key, value):
    """Softmax attention of every query over every key."""
    dtype = value.dtype
    query, key = query.to(dtype), key.to(dtype)

    if _current == "sage":
        # Explicit opt-in is strict: report install/config/kernel errors instead of falling back.
        reason = _sage_unsupported(query, key, value)
        if reason is not None:
            raise SageUnavailable(f"sage backend requested but not supported here: {reason}")
        out = _sage(query, key, value)
        _count("sage")
        return out

    if _current == "auto":
        if is_rocm():
            # cuDNN SDPA is CUDA-only. On ROCm prefer SageAttention when installed; otherwise portable SDPA.
            chain = ["sage", "sdpa"] if _sage_installed() else ["sdpa"]
        else:
            chain = ["sdpa_cudnn", "sdpa"]
    else:
        chain = [_current, "sdpa"]

    for name in chain:
        if name == "sdpa":
            break
        if name == "sage":
            signature = ("sage", query.shape[-1], dtype)
            reason = _sage_unsupported(query, key, value)
            if reason is not None:
                if signature not in _rejected:
                    _rejected.add(signature)
                    log.warning("VecShape attention: sage skipped for head_dim=%d (%s); falling back",
                                query.shape[-1], reason)
                continue
            try:
                out = _sage(query, key, value)
            except SageUnavailable as exc:
                if signature not in _rejected:
                    _rejected.add(signature)
                    log.warning("VecShape attention: %s; falling back", exc)
                continue
            # Any other failure (broken install, kernel error) propagates with context.
            _count("sage")
            return out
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
