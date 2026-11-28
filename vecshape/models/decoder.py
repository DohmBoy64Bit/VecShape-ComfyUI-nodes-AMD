"""Decode shape tokens into shape features and query their signed scalar field."""

import torch
from torch import nn

from .attention import attention
from .vecset_dit import MLP


class FourierEmbedder(nn.Module):
    """Encode coordinates with sine and cosine features at the selected frequencies."""

    def __init__(
        self, num_freqs=6, logspace=True, input_dim=3, include_input=True, include_pi=True
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.out_dim = self.get_dims(input_dim)
        # Materialize this non-persistent buffer even when the model is initialized on meta.
        if logspace:
            frequencies = torch.arange(num_freqs, dtype=torch.float32, device="cpu").exp2()
        else:
            frequencies = torch.linspace(
                1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=torch.float32, device="cpu"
            )
        if include_pi:
            frequencies = frequencies * torch.pi
        self.register_buffer("frequencies", frequencies, persistent=False)

    def get_dims(self, input_dim):
        features_per_dim = 2 * self.num_freqs + int(self.include_input or self.num_freqs == 0)
        return input_dim * features_per_dim

    def forward(self, x):
        if self.num_freqs == 0:
            return x
        angles = torch.mul(x.unsqueeze(-1), self.frequencies).flatten(-2)
        features = [angles.sin(), angles.cos()]
        if self.include_input:
            features.insert(0, x)
        return torch.cat(features, dim=-1)


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, ratio=4, eps=1e-6):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width, eps=eps)
        self.packed = nn.Linear(width, 3 * width, bias=False)
        self.query_norm = nn.LayerNorm(width // heads, eps=eps)
        self.key_norm = nn.LayerNorm(width // heads, eps=eps)
        self.output = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width, eps=eps)
        self.ff = MLP(width, ratio)

    def forward(self, shape_features):
        projections = self.packed(self.attention_norm(shape_features)).unflatten(-1, (self.heads, -1))
        query, key, value = projections.chunk(3, dim=-1)
        attended = attention(self.query_norm(query), self.key_norm(key), value)
        shape_features = shape_features + self.output(attended.flatten(2))
        return shape_features + self.ff(self.ff_norm(shape_features))




class GeoDecoder(nn.Module):
    def __init__(
        self,
        width,
        heads,
        ratio=4,
        eps=1e-6,
        num_frequencies=8,
        readout_eps=1e-5,
        key_divisor=3,
        coarse_stride=100,
        fine_stride=50,
    ):
        super().__init__()
        self.heads = heads
        self.fourier_embedder = FourierEmbedder(num_freqs=num_frequencies, include_pi=False)
        self.key_divisor = key_divisor
        self.coarse_stride = coarse_stride
        self.fine_stride = fine_stride
        self.coordinate_input = nn.Linear(self.fourier_embedder.out_dim, width)
        self.coordinate_norm = nn.LayerNorm(width, eps=eps)
        self.norm0 = nn.LayerNorm(width, eps=eps)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.query_norm = nn.LayerNorm(width // heads, eps=eps)
        self.key_norm = nn.LayerNorm(width // heads, eps=eps)
        self.output = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.ff = MLP(width, ratio)
        self.outlayer = nn.Sequential(nn.LayerNorm(width, eps=readout_eps), nn.Linear(width, 1))


    def project_kv(self, shape_features):
        """Per-head keys/values of the shape tokens; reuse across many forward calls."""
        batch, tokens, width = shape_features.shape
        head_dim = width // self.heads
        packed = self.key_value(self.norm0(shape_features)).view(batch, tokens, self.heads, 2 * head_dim)
        key = self.key_norm(packed[..., :head_dim])
        value = packed[..., head_dim:]
        return key.to(value.dtype).contiguous(), value.contiguous()

    def forward(self, xyz, shape_features, region_sizes=None, chunk_size=10000, kv=None):
        """Signed field value for each query point (positive inside).

        xyz: (B, N, 3) world coordinates; shape_features: (B, M, W) or (1, M, W).
        Returns (B, N). Every query attends to all M shape tokens (exact attention).
        kv may be the result of project_kv(shape_features).
        region_sizes is accepted for API compatibility and ignored.
        """
        del region_sizes
        head_dim = shape_features.shape[-1] // self.heads
        key, value = self.project_kv(shape_features) if kv is None else kv
        if xyz.shape[0] != key.shape[0]:
            if key.shape[0] != 1:
                raise ValueError("shape_features batch must be 1 or match xyz")
            key = key.expand(xyz.shape[0], -1, -1, -1)
            value = value.expand(xyz.shape[0], -1, -1, -1)

        outputs = []
        for start in range(0, xyz.shape[1], chunk_size):
            points = xyz[:, start:start + chunk_size]
            embedded = self.fourier_embedder(points.float()).to(value.dtype)
            hidden = self.coordinate_input(embedded)
            query = self.query(self.coordinate_norm(hidden))
            query = self.query_norm(query.unflatten(-1, (self.heads, head_dim)))
            hidden = hidden + self.output(attention(query, key, value).flatten(2))
            hidden = hidden + self.ff(self.norm1(hidden))
            outputs.append(self.outlayer(hidden).squeeze(-1))
        return torch.cat(outputs, dim=1)


class ShapeVAEDecoder(nn.Module):
    def __init__(self, latent_dim, width, heads, depth, mlp_ratio=4, norm_eps=1e-6, **field_options):
        super().__init__()
        if width % heads:
            raise ValueError("Decoder width must be divisible by heads")
        self.x_embedder = nn.Linear(latent_dim, width)
        self.transformer = nn.Sequential(*(DecoderBlock(width, heads, mlp_ratio, norm_eps) for _ in range(depth)))
        self.field = GeoDecoder(width, heads, mlp_ratio, norm_eps, **field_options)

    def forward(self, latents):
        return self.transformer(self.x_embedder(latents))
