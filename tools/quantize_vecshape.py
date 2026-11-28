"""Quantize VecShape weights for low-VRAM use.

DiT  : Linear weights inside transformer blocks + timestep MLP -> int8,
       symmetric per-output-channel scale (stored as `<name>.scale`, fp32 [out, 1]).
       Dequant: W = weight.float() * scale
       Norms, biases, x_embedder, out_proj stay fp32 (tiny, quality-critical).
VAE  : fp16 by default (lossless-ish, 2.4 GB -> 1.2 GB). --vae-int8 to also int8 it.

Streams one tensor at a time and writes the safetensors file incrementally,
so peak RAM stays around one tensor (~200 MB) regardless of model size.

Usage:
  python quantize_vecshape.py <src_model_dir> <dst_model_dir> [--vae-int8]
"""
import argparse
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import torch

DT_NAME = {torch.int8: "I8", torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32"}
DT_SIZE = {torch.int8: 1, torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}
ST_TO_TORCH = {"I8": torch.int8, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


class RawReader:
    """Plain seek+read tensor reader (avoids mmap, which crashes on some OneDrive paths)."""

    def __init__(self, path, header, base):
        self.f = open(path, "rb")
        self.h, self.base = header, base

    def get_tensor(self, name):
        e = self.h[name]
        a, b = e["data_offsets"]
        self.f.seek(self.base + a)
        buf = bytearray(self.f.read(b - a))
        return torch.frombuffer(buf, dtype=ST_TO_TORCH[e["dtype"]]).reshape(e["shape"]).clone()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()


def dit_should_quant(name, shape):
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    return name.startswith("layers.") or name.startswith("t_embedder.")


def vae_should_quant(name, shape):
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    if name.startswith("transformer."):
        return True
    return name in ("field.key_value.weight", "field.output.weight", "field.query.weight",
                    "field.ff.0.weight", "field.ff.2.weight")


def quantize_int8(w):
    w = w.float()
    amax = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = amax / 127.0
    q = torch.round(w / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale


@torch.no_grad()
def output_rel_err(w, q, scale, device):
    """Relative error of W@x vs Wq@x on random gaussian inputs."""
    w = w.to(device, torch.float32)
    wd = q.to(device, torch.float32) * scale.to(device)
    x = torch.randn(w.shape[1], 256, device=device)
    ref = w @ x
    return ((ref - wd @ x).norm() / ref.norm().clamp_min(1e-12)).item()


def convert(src, dst, should_quant, keep_dtype, device, label):
    header, base = read_header(src)
    names = list(header.keys())

    # Plan the output layout (shapes known from header -> write header first).
    plan = []  # (out_name, kind, src_name, dtype, shape)
    for n in names:
        shape = header[n]["shape"]
        if should_quant(n, shape):
            plan.append((n, "q", n, torch.int8, shape))
            plan.append((n + ".scale", "s", n, torch.float32, [shape[0], 1]))
        else:
            small = math.prod(shape) < 1_000_000 or len(shape) < 2
            dt = torch.float32 if small else keep_dtype
            plan.append((n, "k", n, dt, shape))

    out_header, off = {}, 0
    for out_name, _, _, dt, shape in plan:
        nbytes = math.prod(shape) * DT_SIZE[dt]
        out_header[out_name] = {"dtype": DT_NAME[dt], "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    out_header["__metadata__"] = {"format": "pt", "quantization": "int8_per_channel_symmetric",
                                  "scale_suffix": ".scale"}
    hb = json.dumps(out_header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)

    errs = []
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    with RawReader(src, header, base) as f, open(tmp, "wb") as out:
        out.write(struct.pack("<Q", len(hb)))
        out.write(hb)
        pending_scale = None
        for i, (out_name, kind, src_name, dt, shape) in enumerate(plan):
            if kind == "s":
                t = pending_scale
                pending_scale = None
            else:
                w = f.get_tensor(src_name)
                if kind == "q":
                    t, pending_scale = quantize_int8(w)
                    errs.append((src_name, output_rel_err(w, t, pending_scale, device)))
                else:
                    t = w.to(dt)
                del w
            assert list(t.shape) == list(shape) and t.dtype == dt, out_name
            out.write(t.contiguous().view(torch.uint8).numpy().tobytes())  # noqa
            del t
            if i % 50 == 0:
                print(f"  [{label}] {i}/{len(plan)}", flush=True)
    tmp.replace(dst)

    if errs:
        vals = [e for _, e in errs]
        worst = sorted(errs, key=lambda x: -x[1])[:5]
        print(f"  [{label}] int8 tensors: {len(errs)}  mean rel err {sum(vals)/len(vals):.4%}  "
              f"max {max(vals):.4%}")
        for n, e in worst:
            print(f"      worst: {n}  {e:.4%}")
    print(f"  [{label}] {src.stat().st_size/1e9:.2f} GB -> {dst.stat().st_size/1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--vae-int8", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dst.resolve() == args.src.resolve():
        sys.exit("dst must differ from src")

    # copy small config/license files
    for p in args.src.rglob("*"):
        if p.is_file() and p.suffix != ".safetensors":
            t = args.dst / p.relative_to(args.src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)

    print("DiT -> int8")
    convert(args.src / "dit/model.safetensors", args.dst / "dit/model.safetensors",
            dit_should_quant, torch.bfloat16, device, "dit")

    vae_src = args.src / "vea/model.safetensors"
    if args.vae_int8:
        print("VAE -> int8")
        convert(vae_src, args.dst / "vea/model.safetensors", vae_should_quant, torch.float16, device, "vae")
    else:
        print("VAE -> fp16")
        convert(vae_src, args.dst / "vea/model.safetensors", lambda n, s: False, torch.float16, device, "vae")

    info = {"dit": "int8 per-output-channel symmetric; dequant W = weight.float() * weight.scale",
            "vae": "int8 per-output-channel" if args.vae_int8 else "fp16",
            "unquantized": "norms, biases, embedders, out_proj kept fp32"}
    (args.dst / "quantization.json").write_text(json.dumps(info, indent=2))
    print("done ->", args.dst)


if __name__ == "__main__":
    main()
