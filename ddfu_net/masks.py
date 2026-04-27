"""Undersampling mask generation for CS-MRI experiments."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch


def gaussian_2d_mask(shape: Tuple[int, int], sampling_rate: float, seed: int | None = None) -> np.ndarray:
    """Generate a 2D variable-density Gaussian random mask.

    Args:
        shape: (H, W)
        sampling_rate: fraction of sampled k-space positions, e.g. 0.10 for 10x.
    """
    if not 0 < sampling_rate <= 1:
        raise ValueError("sampling_rate must be in (0, 1].")
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    sigma = 0.35
    prob = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    prob = prob / prob.mean() * sampling_rate
    prob = np.clip(prob, 0.0, 1.0)
    mask = (rng.random((h, w)) < prob).astype(np.float32)
    # Always keep a small fully sampled center for stability.
    ch, cw = max(4, h // 32), max(4, w // 32)
    mask[h // 2 - ch // 2 : h // 2 + ch // 2, w // 2 - cw // 2 : w // 2 + cw // 2] = 1.0
    # Adjust approximately to target if center oversamples.
    current = mask.mean()
    if current > sampling_rate * 1.15 and sampling_rate < 0.5:
        candidates = np.argwhere(mask > 0)
        center = np.zeros_like(mask, dtype=bool)
        center[h // 2 - ch // 2 : h // 2 + ch // 2, w // 2 - cw // 2 : w // 2 + cw // 2] = True
        candidates = np.array([p for p in candidates if not center[tuple(p)]])
        n_remove = int((current - sampling_rate) * h * w)
        if n_remove > 0 and len(candidates) > n_remove:
            remove_idx = rng.choice(len(candidates), size=n_remove, replace=False)
            mask[candidates[remove_idx, 0], candidates[remove_idx, 1]] = 0.0
    return mask.astype(np.float32)


def cartesian_1d_mask(shape: Tuple[int, int], sampling_rate: float, seed: int | None = None, center_fraction: float = 0.08) -> np.ndarray:
    """Generate a 1D Cartesian undersampling mask along phase-encoding lines."""
    if not 0 < sampling_rate <= 1:
        raise ValueError("sampling_rate must be in (0, 1].")
    rng = np.random.default_rng(seed)
    h, w = shape
    mask_lines = np.zeros(h, dtype=np.float32)
    num_total = max(1, int(round(h * sampling_rate)))
    num_center = min(num_total, max(1, int(round(h * center_fraction))))
    start = h // 2 - num_center // 2
    mask_lines[start : start + num_center] = 1.0
    remaining = num_total - num_center
    if remaining > 0:
        choices = np.setdiff1d(np.arange(h), np.arange(start, start + num_center))
        selected = rng.choice(choices, size=remaining, replace=False)
        mask_lines[selected] = 1.0
    return np.repeat(mask_lines[:, None], w, axis=1).astype(np.float32)


def make_mask(shape: Tuple[int, int], mask_type: str, sampling_rate: float, seed: int | None = None) -> torch.Tensor:
    mask_type = mask_type.lower()
    if mask_type in {"gaussian", "gaussian2d", "2d_gaussian"}:
        mask = gaussian_2d_mask(shape, sampling_rate, seed=seed)
    elif mask_type in {"cartesian", "cartesian1d", "1d_cartesian"}:
        mask = cartesian_1d_mask(shape, sampling_rate, seed=seed)
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")
    return torch.from_numpy(mask)[None, ...]  # [1,H,W]


def rate_from_accel(accel: float) -> float:
    if accel <= 0:
        raise ValueError("accel must be positive")
    return 1.0 / float(accel)
