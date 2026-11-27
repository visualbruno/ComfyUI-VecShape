"""Decode shape tokens into shape features and query their signed scalar field."""

# Region attention is adapted from FlashVDM and modified for VecShape inference.
# Source: https://github.com/Tencent-Hunyuan/FlashVDM/blob/main/flashvdm_decoder/attention_processors.py
# See NOTICE for the full FlashVDM license, attribution and scope.

import torch
from flash_attn import flash_attn_func
from torch import nn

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
        attended = flash_attn_func(
            self.query_norm(query).to(value.dtype), self.key_norm(key).to(value.dtype), value
        )
        shape_features = shape_features + self.output(attended.flatten(2))
        return shape_features + self.ff(self.ff_norm(shape_features))


def attend_region(queries, keys, values, stride, divisor):
    # Each spatial region selects shape features independently for every attention head.
    correlations = queries[:, ::stride].transpose(1, 2) @ keys.permute(0, 2, 3, 1)
    ranks = correlations.mean(dim=2).topk(max(1, keys.size(1) // divisor), dim=-1).indices
    selected = ranks.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, keys.size(-1))
    keys = keys.gather(1, selected).to(values.dtype)
    values = values.gather(1, selected)
    return flash_attn_func(queries.to(values.dtype), keys, values)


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

    def forward(self, xyz, shape_features, region_sizes=None, chunk_size=10000):
        features = self.coordinate_input(self.fourier_embedder(xyz).to(shape_features.dtype))
        query = self.query(self.coordinate_norm(features)).unflatten(-1, (self.heads, -1))
        key, value = self.key_value(self.norm0(shape_features)).unflatten(-1, (self.heads, -1)).chunk(2, dim=-1)
        query = self.query_norm(query)
        key = self.key_norm(key)
        if region_sizes is None:
            attended = attend_region(query, key, value, self.coarse_stride, self.key_divisor)
        else:
            attended = torch.cat([
                attend_region(part, key, value, self.fine_stride, self.key_divisor)
                for part in query.split(region_sizes, dim=1)
            ], dim=1)
        del query, key, value
        features = features + self.output(attended.flatten(2))
        del attended
        if torch.is_grad_enabled():
            features = features + self.ff(self.norm1(features))
        else:
            hidden = self.ff[0](self.norm1(features))
            # Reuse the hidden buffer without changing the linear projection shapes.
            for part in hidden.split(chunk_size, dim=1):
                part.copy_(self.ff[1](part))
            features = features + self.ff[2](hidden)
            del hidden, part
        return self.outlayer(features).squeeze(-1)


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
