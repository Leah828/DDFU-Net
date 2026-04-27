"""Centered FFT utilities for 2-channel complex MRI tensors.

Tensor convention used in this repo:
    image/k-space tensors: [B, 2, H, W], channel 0 = real, channel 1 = imag.
"""
from __future__ import annotations

import torch


def _to_complex(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.size(1) != 2:
        raise ValueError(f"Expected [B,2,H,W], got {tuple(x.shape)}")
    return torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous())


def _from_complex(z: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(z).permute(0, 3, 1, 2).contiguous()


def fftshift2(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    return torch.roll(x, shifts=(h // 2, w // 2), dims=(-2, -1))


def ifftshift2(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[-2:]
    return torch.roll(x, shifts=(-(h // 2), -(w // 2)), dims=(-2, -1))


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered orthonormal 2D FFT for [B,2,H,W]."""
    z = _to_complex(x)
    z = ifftshift2(z)
    z = torch.fft.fft2(z, norm="ortho")
    z = fftshift2(z)
    return _from_complex(z)


def ifft2c(k: torch.Tensor) -> torch.Tensor:
    """Centered orthonormal 2D inverse FFT for [B,2,H,W]."""
    z = _to_complex(k)
    z = ifftshift2(z)
    z = torch.fft.ifft2(z, norm="ortho")
    z = fftshift2(z)
    return _from_complex(z)


def complex_abs(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Magnitude image from [B,2,H,W], returned as [B,1,H,W]."""
    return torch.sqrt(x[:, :1].pow(2) + x[:, 1:2].pow(2) + eps)


def apply_mask(k: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply binary mask to two-channel k-space.

    mask may be [B,1,H,W], [1,1,H,W], [H,W], or [B,H,W].
    """
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.size(1) == 1:
        mask = mask.expand(-1, 2, -1, -1)
    return k * mask.to(dtype=k.dtype, device=k.device)
