"""
Module 2: Custom PyTorch Fabric Defect Detection Architecture (Built From Scratch).

Zero pre-trained weights or external backbones.
Implements:
  - SEBlock: Lightweight Squeeze-and-Excitation channel attention.
  - ResidualBlock: Conv2d -> BatchNorm2d -> LeakyReLU -> Conv2d -> BatchNorm2d + skip.
  - FabricResAutoencoder: 4-stage Residual Convolutional Autoencoder with spatial
    bottleneck regularization (Dropout2d) and bilinear-upsampling decoder (eliminates
    checkerboard artifacts on periodic woven fabric). No shallow skip connections so
    defects cannot bypass the bottleneck.
  - Differentiable multi-channel Gaussian SSIM map & combined L1 + (1 - SSIM) loss.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class ConvBNLeaky(nn.Module):
    """Standard Conv2d + BatchNorm2d + LeakyReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two-layer Residual Block with BatchNorm2d, LeakyReLU, optional dilation & SE attention."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()

        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class UpBlock(nn.Module):
    """Bilinear Upsampling + ConvBNLeaky + ResidualBlock (avoids ConvTranspose checkerboard)."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBNLeaky(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.res = ResidualBlock(out_ch, out_ch, use_se=use_se)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.conv(x)
        return self.res(x)


class FabricResAutoencoder(nn.Module):
    """
    Custom Multi-Scale Residual Convolutional Autoencoder for Unsupervised Fabric AOI.

    Spatial progression for 256x256 input:
      Encoder   : 256 -> 128 -> 64 -> 32 (strictly no shallow skip connections)
      Bottleneck: 32x32 compressed to `bottleneck_channels` (48) + Dropout2d +
                  Dilated Residual Context Blocks (dilation=2, 4 -> >180px receptive field)
                  so periodic yarn texture reconstructs crisply while defects are repaired.
      Decoder   : 32 -> 64 -> 128 -> 256 via Bilinear Upsampling + Residual Blocks (Sigmoid [0, 1])
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        bottleneck_channels: int = 48,
        latent_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.bottleneck_channels = bottleneck_channels
        self.latent_dropout = latent_dropout

        c1 = base_channels          # 32
        c2 = base_channels * 2      # 64
        c3 = base_channels * 4      # 128
        c4 = base_channels * 8      # 256

        # Encoder (3 downsampling stages -> 32x32; no skip connections to decoder)
        self.stem = nn.Sequential(
            ConvBNLeaky(in_channels, c1, kernel_size=3, stride=1, padding=1),
            ResidualBlock(c1, c1, use_se=False),
        )
        self.enc1 = nn.Sequential(
            ConvBNLeaky(c1, c2, kernel_size=4, stride=2, padding=1),
            ResidualBlock(c2, c2, use_se=True),
        )
        self.enc2 = nn.Sequential(
            ConvBNLeaky(c2, c3, kernel_size=4, stride=2, padding=1),
            ResidualBlock(c3, c3, use_se=True),
        )
        self.enc3 = nn.Sequential(
            ConvBNLeaky(c3, c4, kernel_size=4, stride=2, padding=1),
            ResidualBlock(c4, c4, use_se=True),
        )

        # Bottleneck compression + spatial dropout + dilated wide-context weave modeling
        self.bottleneck = nn.Sequential(
            ConvBNLeaky(c4, bottleneck_channels, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(p=latent_dropout),
            ResidualBlock(bottleneck_channels, bottleneck_channels, use_se=True, dilation=2),
            ResidualBlock(bottleneck_channels, bottleneck_channels, use_se=True, dilation=4),
            ConvBNLeaky(bottleneck_channels, c4, kernel_size=3, stride=1, padding=1),
        )

        # Decoder (3 bilinear upsampling stages -> 256x256)
        self.dec1 = UpBlock(c4, c3, use_se=True)
        self.dec2 = UpBlock(c3, c2, use_se=True)
        self.dec3 = UpBlock(c2, c1, use_se=False)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        return self.bottleneck(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.dec1(z)
        x = self.dec2(x)
        x = self.dec3(x)
        return self.head(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)


def _create_gaussian_window(window_size: int, channels: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    window = g2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
    return window


def compute_ssim_map(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    window: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute per-pixel SSIM map of shape (B, 1, H, W) averaged across channels.
    Assumes pred and target are in [0, 1].
    """
    channels = pred.size(1)
    if window is None or window.device != pred.device or window.dtype != pred.dtype or window.size(0) != channels:
        window = _create_gaussian_window(window_size, channels, sigma=sigma).to(device=pred.device, dtype=pred.dtype)

    pad = window_size // 2
    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_per_ch = numerator / (denominator + 1e-8)
    ssim_map = ssim_per_ch.mean(dim=1, keepdim=True)
    return torch.clamp(ssim_map, 0.0, 1.0)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute batch-average PSNR (dB) assuming values in [0, 1]."""
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-8))
    return psnr.mean()


class FabricReconstructionLoss(nn.Module):
    """Combined L1 + (1 - SSIM) loss sensitive to both luminance and yarn structure."""

    def __init__(
        self,
        l1_weight: float = 0.5,
        ssim_weight: float = 0.5,
        window_size: int = 11,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.window_size = int(window_size)
        self.register_buffer("window", _create_gaussian_window(window_size, in_channels))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l1_val = F.l1_loss(pred, target)
        ssim_map = compute_ssim_map(pred, target, window_size=self.window_size, window=self.window)
        ssim_mean = ssim_map.mean()
        ssim_loss = 1.0 - ssim_mean
        total_loss = self.l1_weight * l1_val + self.ssim_weight * ssim_loss

        with torch.no_grad():
            psnr_val = compute_psnr(pred, target)

        metrics = {
            "loss": float(total_loss.item()),
            "l1": float(l1_val.item()),
            "ssim_loss": float(ssim_loss.item()),
            "ssim": float(ssim_mean.item()),
            "psnr": float(psnr_val.item()),
        }
        return total_loss, metrics


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
