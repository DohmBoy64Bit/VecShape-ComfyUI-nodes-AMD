"""Weight-only INT8 linear layers (per-output-channel symmetric scales).

Checkpoint layout (written by quantize_vecshape.py):
    <name>.weight        int8  [out, in]
    <name>.weight.scale  fp32  [out, 1]       W = weight * scale
VRAM holds the INT8 weights. Matmul modes (``Int8Linear.mode`` / ``set_matmul_mode``):

  fp16        dequantize one layer to fp16, fp16 GEMM with fp32 accumulation (exact w.r.t. the INT8 weights)
  fp16_accum  same but fp16 accumulation (~1.7x GEMM speed on GeForce, slightly less precise)
  int8        W8A8: activations quantized per token on the fly, INT8 tensor-core GEMM
              via comfy_kitchen.int8_linear (~3.6x GEMM speed, ~1% per-layer error)
"""

import torch
from torch import nn
from torch.nn import functional as F


MATMUL_MODES = ["fp16", "fp16_accum", "int8"]


class Int8Linear(nn.Module):
    mode = "fp16"

    def __init__(self, in_features, out_features, bias=True, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, device=device), requires_grad=False) if bias else None

    @property
    def compute_dtype(self):
        if torch.is_autocast_enabled("cuda") and self.weight.is_cuda:
            return torch.get_autocast_dtype("cuda")
        return torch.float16 if self.weight.is_cuda else torch.float32

    def forward(self, x):
        dtype = self.compute_dtype
        bias = None if self.bias is None else self.bias.to(dtype)
        if self.mode == "int8" and x.is_cuda and dtype == torch.float16:
            import comfy_kitchen

            flat = x.reshape(-1, self.in_features).to(dtype).contiguous()
            out = comfy_kitchen.int8_linear(flat, self.weight, self.weight_scale.view(-1), bias=bias,
                                            out_dtype=dtype)
            return out.view(*x.shape[:-1], self.out_features)
        weight = self.weight.to(dtype).mul_(self.weight_scale.to(dtype))
        if self.mode == "fp16_accum" and x.is_cuda:
            previous = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            try:
                return F.linear(x.to(dtype), weight, bias)
            finally:
                torch.backends.cuda.matmul.allow_fp16_accumulation = previous
        return F.linear(x.to(dtype), weight, bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, int8"


def swap_int8_linears(model, state_dict):
    """Replace nn.Linear modules whose checkpoint weight is int8 by Int8Linear.

    Renames ``<name>.weight.scale`` keys to ``<name>.weight_scale`` in place.
    Returns the number of swapped layers.
    """
    swapped = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        key = f"{name}.weight"
        if key not in state_dict or state_dict[key].dtype != torch.int8:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, Int8Linear(module.in_features, module.out_features, module.bias is not None,
                                          device=module.weight.device))
        state_dict[f"{name}.weight_scale"] = state_dict.pop(f"{key}.scale")
        swapped += 1
    return swapped


def set_matmul_mode(model, mode):
    if mode not in MATMUL_MODES:
        raise ValueError(f"matmul mode must be one of {MATMUL_MODES}")
    for module in model.modules():
        if isinstance(module, Int8Linear):
            module.mode = mode


@torch.no_grad()
def quantize_linears(model, names):
    """Convert the given nn.Linear submodules (float weights) to Int8Linear in place."""
    for name in names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Linear):
            continue
        weight = module.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        layer = Int8Linear(module.in_features, module.out_features, module.bias is not None,
                           device=weight.device)
        layer.weight.copy_(torch.round(weight / scale).clamp_(-127, 127).to(torch.int8))
        layer.weight_scale.copy_(scale)
        if module.bias is not None:
            layer.bias.data = module.bias.detach().float().clone()
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, child, layer)
