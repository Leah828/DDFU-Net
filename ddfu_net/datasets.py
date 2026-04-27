"""Dataset utilities for DDFU-Net reproduction.

Supported input formats:
  1) .npy/.npz image files containing real-valued magnitude images or complex arrays.
  2) .h5 files containing a k-space dataset, commonly named 'kspace'.

Because public CS-MRI datasets are often stored differently, this loader is intentionally
conservative and easy to adapt. If your files use a different key/layout, edit `_read_file`.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .fft import fft2c, ifft2c, apply_mask
from .masks import make_mask, rate_from_accel


def _complex_to_2ch(arr: np.ndarray) -> np.ndarray:
    """Convert numpy image/k-space to [2,H,W]."""
    arr = np.asarray(arr)
    if np.iscomplexobj(arr):
        return np.stack([arr.real, arr.imag], axis=0).astype(np.float32)
    if arr.ndim == 2:
        return np.stack([arr, np.zeros_like(arr)], axis=0).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return np.moveaxis(arr, -1, 0).astype(np.float32)
    raise ValueError(f"Cannot convert array with shape {arr.shape} to [2,H,W].")


def _normalize_img_2ch(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mag = np.sqrt(img[0] ** 2 + img[1] ** 2)
    scale = np.percentile(mag, 99.5)
    if scale < eps:
        scale = mag.max() + eps
    return (img / scale).astype(np.float32)


@dataclass
class MRISample:
    image: torch.Tensor  # [2,H,W]
    kspace: torch.Tensor  # [2,H,W]
    name: str


class MRIDataset(Dataset):
    def __init__(
        self,
        root: str,
        mask_type: str = "gaussian2d",
        accel: float = 10.0,
        image_size: int | None = 256,
        use_h5_kspace: bool = True,
        max_slices_per_file: int | None = None,
        seed: int = 1234,
    ) -> None:
        self.root = root
        self.mask_type = mask_type
        self.accel = accel
        self.sampling_rate = rate_from_accel(accel)
        self.image_size = image_size
        self.use_h5_kspace = use_h5_kspace
        self.max_slices_per_file = max_slices_per_file
        self.seed = seed
        self.items = self._index_files(root)
        if not self.items:
            raise FileNotFoundError(f"No .npy/.npz/.h5 files found under {root}")

    def _index_files(self, root: str) -> List[Tuple[str, int | None]]:
        files = sorted(glob.glob(os.path.join(root, "**", "*.npy"), recursive=True))
        files += sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        files += sorted(glob.glob(os.path.join(root, "**", "*.h5"), recursive=True))
        items: List[Tuple[str, int | None]] = []
        for f in files:
            if f.endswith(".h5"):
                try:
                    with h5py.File(f, "r") as hf:
                        key = "kspace" if "kspace" in hf else list(hf.keys())[0]
                        shape = hf[key].shape
                    if len(shape) >= 3:
                        n = shape[0]
                        if self.max_slices_per_file is not None:
                            n = min(n, self.max_slices_per_file)
                        items.extend([(f, i) for i in range(n)])
                    else:
                        items.append((f, None))
                except Exception:
                    items.append((f, None))
            else:
                items.append((f, None))
        return items

    def __len__(self) -> int:
        return len(self.items)

    def _read_file(self, path: str, slice_idx: int | None) -> MRISample:
        name = os.path.basename(path) if slice_idx is None else f"{os.path.basename(path)}:{slice_idx}"
        if path.endswith(".npy"):
            arr = np.load(path)
            img = _complex_to_2ch(arr)
            img = _normalize_img_2ch(img)
            image = torch.from_numpy(img)
            kspace = fft2c(image[None])[0]
            return MRISample(image=image, kspace=kspace, name=name)

        if path.endswith(".npz"):
            data = np.load(path)
            keys = set(data.files)
            if "kspace" in keys:
                k = _complex_to_2ch(data["kspace"])
                kspace = torch.from_numpy(k)
                image = ifft2c(kspace[None])[0]
                image_np = _normalize_img_2ch(image.numpy())
                image = torch.from_numpy(image_np)
                kspace = fft2c(image[None])[0]
            elif "image" in keys:
                img = _complex_to_2ch(data["image"])
                img = _normalize_img_2ch(img)
                image = torch.from_numpy(img)
                kspace = fft2c(image[None])[0]
            else:
                img = _complex_to_2ch(data[data.files[0]])
                img = _normalize_img_2ch(img)
                image = torch.from_numpy(img)
                kspace = fft2c(image[None])[0]
            return MRISample(image=image, kspace=kspace, name=name)

        if path.endswith(".h5"):
            with h5py.File(path, "r") as hf:
                if "kspace" in hf and self.use_h5_kspace:
                    arr = hf["kspace"][slice_idx] if slice_idx is not None else hf["kspace"][()]
                    # If multi-coil [coil,H,W], use a simple coil average as a fallback.
                    if arr.ndim == 3 and np.iscomplexobj(arr):
                        arr = arr.mean(axis=0)
                    k = _complex_to_2ch(arr)
                    kspace0 = torch.from_numpy(k)
                    image0 = ifft2c(kspace0[None])[0]
                    image_np = _normalize_img_2ch(image0.numpy())
                    image = torch.from_numpy(image_np)
                    kspace = fft2c(image[None])[0]
                else:
                    key = "image" if "image" in hf else list(hf.keys())[0]
                    arr = hf[key][slice_idx] if slice_idx is not None and hf[key].ndim >= 3 else hf[key][()]
                    img = _complex_to_2ch(arr)
                    img = _normalize_img_2ch(img)
                    image = torch.from_numpy(img)
                    kspace = fft2c(image[None])[0]
            return MRISample(image=image, kspace=kspace, name=name)

        raise ValueError(path)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        path, slice_idx = self.items[idx]
        sample = self._read_file(path, slice_idx)
        h, w = sample.image.shape[-2:]
        if self.image_size is not None and (h != self.image_size or w != self.image_size):
            image = torch.nn.functional.interpolate(sample.image[None], size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
            kspace = fft2c(image[None])[0]
        else:
            image, kspace = sample.image, sample.kspace
        h, w = image.shape[-2:]
        mask = make_mask((h, w), self.mask_type, self.sampling_rate, seed=self.seed + idx)  # [1,H,W]
        y = apply_mask(kspace[None], mask[None])[0]
        return {"image": image, "kspace": kspace, "y": y, "mask": mask, "name": sample.name}
