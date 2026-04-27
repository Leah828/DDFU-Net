from __future__ import annotations

import math
import numpy as np
import torch

from .fft import complex_abs


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    pred_mag = complex_abs(pred).detach().cpu().numpy()
    target_mag = complex_abs(target).detach().cpu().numpy()
    mse = float(np.mean((pred_mag - target_mag) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def ssim_simple(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Dependency-free global SSIM approximation.

    For paper reporting, install scikit-image and replace this with slice-wise structural_similarity.
    """
    x = complex_abs(pred).detach().cpu().numpy().astype(np.float64)
    y = complex_abs(target).detach().cpu().numpy().astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mux, muy = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    vxy = ((x - mux) * (y - muy)).mean()
    return float(((2 * mux * muy + c1) * (2 * vxy + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2) + 1e-12))
