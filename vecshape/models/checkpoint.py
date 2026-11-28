import json
import struct

import torch

from .quant import swap_int8_linears

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I8": torch.int8,
           "U8": torch.uint8, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_safetensors(path):
    """Read a .safetensors file into CPU tensors with plain file reads.

    Avoids mmap, which crashes on some OneDrive/cloud-synced paths on Windows.
    """
    tensors = {}
    with open(path, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        base = 8 + size
        for name, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            start, end = entry["data_offsets"]
            stream.seek(base + start)
            buffer = bytearray(stream.read(end - start))
            dtype = _DTYPES[entry["dtype"]]
            tensor = torch.frombuffer(buffer, dtype=dtype) if buffer else torch.empty(0, dtype=dtype)
            tensors[name] = tensor.reshape(entry["shape"])
    return tensors


def load_model(model_type, config, path):
    with torch.device("meta"):
        model = model_type(**config)
    weights = read_safetensors(path)
    swap_int8_linears(model, weights)
    model.load_state_dict(weights, strict=True, assign=True)
    # Buffers that are not in the checkpoint (e.g. Fourier frequencies) were created on CPU already.
    return model.eval().requires_grad_(False)
