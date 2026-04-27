from __future__ import annotations

import torch
import torch.nn.functional as F

from .fft import fft2c, complex_abs


def image_mse_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(recon, target)


def kspace_mse_loss(recon: torch.Tensor, target_k: torch.Tensor) -> torch.Tensor:
    pred_k = fft2c(recon)
    return F.mse_loss(pred_k, target_k)


def total_loss(recon: torch.Tensor, target_img: torch.Tensor, target_k: torch.Tensor, lambda_img: float = 0.5, lambda_k: float = 0.5) -> torch.Tensor:
    return lambda_img * image_mse_loss(recon, target_img) + lambda_k * kspace_mse_loss(recon, target_k)
