"""A runnable PyTorch reimplementation of DDFU-Net.

This implementation follows the paper-level design:
  - AMP-style multi-stage unfolding.
  - Image-domain reconstruction module (IRM).
  - K-space reconstruction module (KRM) with complex-valued processing and SE attention.
  - Fusion attention module (FAM) for cross-domain interaction.
  - K-space data consistency (DC).

Some low-level details such as hidden channel width and exact block depth are not fully
specified in the manuscript, so they are exposed as constructor arguments.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddfu_net.fft import fft2c, ifft2c, complex_abs


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: bool = True):
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(in_ch, out_ch, 3, padding=1)]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch, affine=True),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ComplexConv2d(nn.Module):
    """Complex convolution using two real convolution kernels.

    Input/output convention: [B, 2*C, H, W] with real channels followed by imag channels.
    For C=1 MRI k-space, input is [B,2,H,W].
    """
    def __init__(self, in_complex_ch: int, out_complex_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.real = nn.Conv2d(in_complex_ch, out_complex_ch, kernel_size, padding=padding)
        self.imag = nn.Conv2d(in_complex_ch, out_complex_ch, kernel_size, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(1) // 2
        xr, xi = x[:, :c], x[:, c:]
        yr = self.real(xr) - self.imag(xi)
        yi = self.real(xi) + self.imag(xr)
        return torch.cat([yr, yi], dim=1)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class IRM(nn.Module):
    """Image-domain Reconstruction Module.

    Implements Eq. (5)-style processing:
        xbar^n = Conv(Res2(Res1(Conv(Concat(x^n, xbar^{n-1})))))
    """
    def __init__(self, in_ch: int = 2, feat_ch: int = 32):
        super().__init__()
        self.in_conv = ConvBlock(in_ch * 2, feat_ch)
        self.res1 = ResidualBlock(feat_ch)
        self.res2 = ResidualBlock(feat_ch)
        self.out_conv = nn.Conv2d(feat_ch, in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor, prev_xbar: torch.Tensor) -> torch.Tensor:
        f = torch.cat([x, prev_xbar], dim=1)
        f = self.in_conv(f)
        f = self.res1(f)
        f = self.res2(f)
        return self.out_conv(f)


class KRM(nn.Module):
    """K-space Reconstruction Module with complex-valued processing and attention."""
    def __init__(self, feat_ch: int = 32):
        super().__init__()
        # Concatenated current and previous k-space: [B,4,H,W] = 2 complex channels.
        self.complex_conv = ComplexConv2d(in_complex_ch=2, out_complex_ch=feat_ch)
        self.mix = ConvBlock(2 * feat_ch, 2 * feat_ch)
        self.to_complex = nn.Conv2d(2 * feat_ch, 2, 3, padding=1)
        self.mag_phase_conv = nn.Sequential(
            ConvBlock(2, feat_ch),
            SEBlock(feat_ch),
            nn.Conv2d(feat_ch, 2, 3, padding=1),
        )

    def forward(self, k: torch.Tensor, prev_kbar: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Eq. (6)-style concatenation.
        khat = torch.cat([k, prev_kbar], dim=1)  # [B,4,H,W]
        feat = self.complex_conv(khat)
        feat = self.mix(feat)
        k_pred0 = self.to_complex(feat)  # [B,2,H,W]

        # Complex decomposition: magnitude and phase, followed by SE attention.
        real = k_pred0[:, :1]
        imag = k_pred0[:, 1:2]
        mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
        phase = torch.atan2(imag, real + 1e-8)
        mp = torch.cat([mag, phase], dim=1)
        delta = self.mag_phase_conv(mp)
        mag_refined = F.softplus(mag + delta[:, :1])
        phase_refined = phase + delta[:, 1:2]
        k_pred = torch.cat([mag_refined * torch.cos(phase_refined), mag_refined * torch.sin(phase_refined)], dim=1)

        # Data consistency: keep measured k-space and fill unsampled positions with prediction.
        if mask.ndim == 3:
            mask = mask[:, None]
        if mask.size(1) == 1:
            mask2 = mask.expand(-1, 2, -1, -1).to(dtype=k_pred.dtype, device=k_pred.device)
        else:
            mask2 = mask.to(dtype=k_pred.dtype, device=k_pred.device)
        kbar = y * mask2 + (1.0 - mask2) * k_pred
        x_tilde = ifft2c(kbar)
        return x_tilde, kbar


class FAM(nn.Module):
    """Fusion Attention Module.

    The paper describes Transformer-style query/key/value exchange between image and
    k-space branches. To keep 256x256 training practical, this implementation uses a
    lightweight cross-gated attention map rather than an H*W by H*W attention matrix.
    """
    def __init__(self, in_ch: int = 2, feat_ch: int = 32):
        super().__init__()
        self.x_proj = ConvBlock(in_ch, feat_ch)
        self.k_proj = ConvBlock(in_ch, feat_ch)
        self.qx = nn.Conv2d(feat_ch, feat_ch, 1)
        self.kx = nn.Conv2d(feat_ch, feat_ch, 1)
        self.vx = nn.Conv2d(feat_ch, feat_ch, 1)
        self.qk = nn.Conv2d(feat_ch, feat_ch, 1)
        self.kk = nn.Conv2d(feat_ch, feat_ch, 1)
        self.vk = nn.Conv2d(feat_ch, feat_ch, 1)
        self.attn_k_conv = ConvBlock(feat_ch, feat_ch)
        self.attn_x_conv = ConvBlock(feat_ch, feat_ch)
        self.out = nn.Sequential(
            ConvBlock(2 * feat_ch, feat_ch),
            nn.Conv2d(feat_ch, in_ch, 3, padding=1),
        )

    def _cross_gate(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = math.sqrt(q.size(1))
        score = (q * k).sum(dim=1, keepdim=True) / scale
        gate = torch.sigmoid(score)
        return gate * v

    def forward(self, xbar: torch.Tensor, kbar: torch.Tensor) -> torch.Tensor:
        # Convert DC-corrected k-space to image-like features before fusion.
        k_img = ifft2c(kbar)
        fx = self.x_proj(xbar)
        fk = self.k_proj(k_img)

        qx, kx, vx = self.qx(fx), self.kx(fx), self.vx(fx)
        qk, kk, vk = self.qk(fk), self.kk(fk), self.vk(fk)

        # Image query with k-space key/value; k-space query with image key/value.
        attn_k = self.attn_k_conv(self._cross_gate(qx, kk, vk) + fk)
        attn_x = self.attn_x_conv(self._cross_gate(qk, kx, vx) + fx)
        return self.out(torch.cat([attn_k, attn_x], dim=1))


class DDFUStage(nn.Module):
    def __init__(self, feat_ch: int = 32):
        super().__init__()
        self.irm = IRM(in_ch=2, feat_ch=feat_ch)
        self.krm = KRM(feat_ch=feat_ch)
        self.fam = FAM(in_ch=2, feat_ch=feat_ch)
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, k: torch.Tensor, prev_xbar: torch.Tensor, prev_kbar: torch.Tensor,
                y: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Simple AMP-like data correction in image domain.
        # residual k-space = measured - sampled prediction.
        if mask.ndim == 3:
            mask = mask[:, None]
        mask2 = mask.expand(-1, 2, -1, -1).to(dtype=x.dtype, device=x.device) if mask.size(1) == 1 else mask
        k_current = fft2c(x)
        residual_k = y * mask2 - k_current * mask2
        x_gds = x + self.alpha * ifft2c(residual_k)

        xbar = self.irm(x_gds, prev_xbar)
        x_tilde, kbar = self.krm(k, prev_kbar, y, mask)
        fused = self.fam(xbar, kbar)
        x_next = x_gds + xbar + x_tilde + fused
        k_next = fft2c(x_next)
        return {"x": x_next, "k": k_next, "xbar": xbar, "kbar": kbar, "x_tilde": x_tilde}


class DDFUNet(nn.Module):
    def __init__(self, num_stages: int = 9, feat_ch: int = 32):
        super().__init__()
        self.num_stages = num_stages
        self.stages = nn.ModuleList([DDFUStage(feat_ch=feat_ch) for _ in range(num_stages)])

    def forward(self, y: torch.Tensor, mask: torch.Tensor, return_intermediate: bool = False) -> Dict[str, torch.Tensor] | torch.Tensor:
        """Run DDFU-Net.

        Args:
            y: undersampled k-space, [B,2,H,W]. Sampled locations should contain measured values.
            mask: binary sampling mask, [B,1,H,W] or [B,H,W].
        Returns:
            reconstructed complex image [B,2,H,W], or dict with intermediates.
        """
        x = ifft2c(y)
        k = y.clone()
        prev_xbar = torch.zeros_like(x)
        prev_kbar = y.clone()
        intermediates: List[torch.Tensor] = []
        for stage in self.stages:
            out = stage(x, k, prev_xbar, prev_kbar, y, mask)
            x, k, prev_xbar, prev_kbar = out["x"], out["k"], out["xbar"], out["kbar"]
            if return_intermediate:
                intermediates.append(x)
        if return_intermediate:
            return {"recon": x, "recon_mag": complex_abs(x), "intermediates": intermediates}
        return x


if __name__ == "__main__":
    # Quick smoke test.
    B, H, W = 1, 256, 256
    model = DDFUNet(num_stages=2, feat_ch=16)
    y = torch.randn(B, 2, H, W)
    mask = (torch.rand(B, 1, H, W) < 0.1).float()
    out = model(y, mask)
    print(out.shape)
