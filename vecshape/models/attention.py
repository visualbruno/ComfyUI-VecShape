"""Attention backend dispatch supporting Comfy Kitchen, FlashAttention 2, and PyTorch SDPA."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
import torch.nn.functional as F

ATTENTION_BACKENDS = ("auto", "comfy_kitchen", "flash_attn", "sdpa")
_AUTO_ORDER = ("comfy_kitchen", "flash_attn", "sdpa")
_ACTIVE_ATTENTION = ContextVar("vecshape_active_attention", default=None)


@lru_cache(maxsize=1)
def _load_comfy_kitchen():
    try:
        import comfy_kitchen
    except ImportError:
        return None
    return comfy_kitchen


@lru_cache(maxsize=1)
def _load_flash_attn_func():
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        return None
    return flash_attn_func


def _normalize_device(device):
    return None if device is None else torch.device(device)


def is_comfy_kitchen_available(device=None) -> bool:
    """Return whether Comfy Kitchen INT8 attention is available for ``device``."""
    ck = _load_comfy_kitchen()
    if ck is None or not hasattr(ck, "int8_attention") or not hasattr(ck, "int8_attention_is_available"):
        return False
    return bool(ck.int8_attention_is_available(_normalize_device(device)))


def is_flash_attn_available(device=None) -> bool:
    """Return whether FlashAttention 2 is installed and usable on ``device``."""
    if _load_flash_attn_func() is None:
        return False
    dev = _normalize_device(device)
    if dev is not None and dev.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if not getattr(torch.version, "hip", None):
        if torch.cuda.get_device_capability(dev) < (8, 0):
            return False
    return True


def is_backend_available(backend: str, device=None) -> bool:
    if backend == "comfy_kitchen":
        return is_comfy_kitchen_available(device)
    if backend == "flash_attn":
        return is_flash_attn_available(device)
    if backend == "sdpa":
        return True
    raise ValueError(f"Unknown attention backend: {backend!r}. Expected one of {ATTENTION_BACKENDS}")


def resolve_backend(backend: str = "auto", device=None, preferred: str | None = None) -> str:
    """Resolve ``backend`` to a concrete implementation name for ``device``."""
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(f"Unknown attention backend: {backend!r}. Expected one of {ATTENTION_BACKENDS}")

    if backend == "auto":
        candidates = []
        if preferred in _AUTO_ORDER:
            candidates.append(preferred)
        for name in _AUTO_ORDER:
            if name not in candidates:
                candidates.append(name)
        for name in candidates:
            if is_backend_available(name, device):
                return name
        return "sdpa"

    if not is_backend_available(backend, device):
        if backend == "comfy_kitchen":
            raise RuntimeError(
                "Comfy Kitchen attention ('comfy_kitchen') is unavailable on this device/environment. "
                "Requires comfy-kitchen with INT8 attention support on NVIDIA SM75+ or AMD RDNA3+."
            )
        if backend == "flash_attn":
            raise RuntimeError(
                "FlashAttention 2 ('flash_attn') is unavailable on this device/environment. "
                "Install the 'flash-attn' package on a supported GPU, or choose 'comfy_kitchen', 'sdpa', or 'auto'."
            )
    return backend


def _comfy_kitchen_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    return _load_comfy_kitchen().int8_attention(q, k, v).transpose(1, 2)


def _flash_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return _load_flash_attn_func()(query, key, value)


def _sdpa_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    ).transpose(1, 2)


_IMPLEMENTATIONS = {
    "comfy_kitchen": _comfy_kitchen_attention,
    "flash_attn": _flash_attention,
    "sdpa": _sdpa_attention,
}


@contextmanager
def use_attention_backend(backend: str = "auto", device=None, preferred: str | None = None):
    """Activate the resolved attention backend for all VecShape attention calls in this scope."""
    resolved = resolve_backend(backend, device=device, preferred=preferred)
    token = _ACTIVE_ATTENTION.set(_IMPLEMENTATIONS[resolved])
    try:
        yield resolved
    finally:
        _ACTIVE_ATTENTION.reset(token)


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Compute attention on ``[batch, seq_len, heads, head_dim]`` tensors using the active backend."""
    fn = _ACTIVE_ATTENTION.get()
    if fn is None:
        fn = _IMPLEMENTATIONS[resolve_backend("auto", device=query.device)]
    return fn(query, key, value)
