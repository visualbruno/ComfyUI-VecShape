"""Image-conditioned diffusion transformer for vecset shape tokens."""

import math

import torch
from flash_attn import flash_attn_func
from torch import nn


class MLP(nn.Sequential):
    def __init__(self, width, ratio):
        hidden = int(width * ratio)
        super().__init__(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class Timesteps(nn.Module):
    def __init__(
        self, num_channels: int, downscale_freq_shift: float = 0.0, scale: int = 1, max_period: int = 10000
    ):
        super().__init__()
        self.num_channels = num_channels
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale
        self.max_period = max_period

    def forward(self, timesteps):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
        embedding_dim = self.num_channels
        half_dim = embedding_dim // 2
        exponent = -math.log(self.max_period) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
        )
        exponent = exponent / (half_dim - self.downscale_freq_shift)
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = self.scale * emb
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size, frequency_embedding_size, max_period=10000):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, frequency_embedding_size, bias=True),
            nn.GELU(),
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
        )
        self.time_embed = Timesteps(hidden_size, max_period=max_period)

    def forward(self, t):
        t_freq = self.time_embed(t).type(self.mlp[0].weight.dtype)
        t = self.mlp(t_freq)
        t = t.unsqueeze(dim=1)
        return t


class Attention(nn.Module):
    def __init__(self, width, heads, context_width, eps):
        super().__init__()
        self.heads = heads
        self.channels = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(context_width, width, bias=False)
        self.value = nn.Linear(context_width, width, bias=False)
        self.query_norm = nn.RMSNorm(self.channels, eps=eps)
        self.key_norm = nn.RMSNorm(self.channels, eps=eps)
        self.output = nn.Linear(width, width)

    def unpack(self, *projections):
        # This checkpoint interleaves streams inside each head after concatenation.
        packed = torch.cat(projections, dim=-1).unflatten(-1, (self.heads, -1))
        return packed.split(self.channels, dim=-1)

    def forward(self, x, c=None):
        query = self.query(x)
        if c is None:
            query, key, value = self.unpack(query, self.key(x), self.value(x))
        else:
            query = query.unflatten(-1, (self.heads, self.channels))
            key, value = self.unpack(self.key(c), self.value(c))
        query = self.query_norm(query).to(value.dtype)
        key = self.key_norm(key).to(value.dtype)
        return self.output(flash_attn_func(query, key, value).flatten(2))


class VecSetDiTBlock(nn.Module):
    def __init__(self, width, heads, context_width, ratio, eps, skip_connection):
        super().__init__()
        self.skip_linear = None
        if skip_connection:
            self.skip_linear = nn.Linear(width * 2, width)
            self.skip_norm = nn.LayerNorm(width, eps=eps)
        self.norm0 = nn.LayerNorm(width, eps=eps)
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, heads, width, eps)
        self.cross_attn = Attention(width, heads, context_width, eps)
        self.ff = MLP(width, ratio)

    def forward(self, x, c, skip_value=None):
        if self.skip_linear is not None:
            x = self.skip_linear(torch.cat((skip_value, x), dim=-1))
            x = self.skip_norm(x)
        x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), c)
        return x + self.ff(self.norm2(x))


class VecSetDiT(nn.Module):
    def __init__(
        self, latent_dim, width, context_width, heads, depth, mlp_ratio, norm_eps=1e-6, time_period=10000
    ):
        super().__init__()
        if width % heads or width % 2:
            raise ValueError("DiT width must be even and divisible by heads")
        self.latent_dim = latent_dim
        self.midpoint = depth // 2
        self.x_embedder = nn.Linear(latent_dim, width)
        self.t_embedder = TimestepEmbedder(width, int(width * mlp_ratio), max_period=time_period)
        self.layers = nn.ModuleList(
            VecSetDiTBlock(width, heads, context_width, mlp_ratio, norm_eps, skip_connection=i > self.midpoint)
            for i in range(depth)
        )
        self.output_norm = nn.LayerNorm(width, eps=norm_eps)
        self.out_proj = nn.Linear(width, latent_dim)

    def forward(self, x, time, condition):
        t = self.t_embedder(time)
        x = torch.cat((t, self.x_embedder(x)), dim=1)
        skip_value_list = []
        for index, layer in enumerate(self.layers):
            skip_value = skip_value_list.pop() if index > self.midpoint else None
            x = layer(x, condition, skip_value=skip_value)
            if index < self.midpoint:
                skip_value_list.append(x)
        return self.out_proj(self.output_norm(x)[:, 1:])
