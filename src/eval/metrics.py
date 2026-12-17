"""
Evaluation metrics: PSNR, SSIM, and spectral distance functions.
"""

from typing import Union, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_msssim import ssim as compute_pytorch_ssim


def compute_psnr(
    clean: torch.Tensor,
    restored: torch.Tensor,
    max_val: float = 1.0
) -> float:
    """Compute Peak Signal to Noise Ratio (dB) between clean and restored images.
    Input tensors: shape (..., H, W) or (B, C, H, W) in [0, 1].
    """
    mse = torch.mean((clean - restored) ** 2).item()
    if mse == 0 or mse < 1e-15:
        return 100.0
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_ssim(
    clean: torch.Tensor,
    restored: torch.Tensor,
    max_val: float = 1.0
) -> float:
    """Compute Structural Similarity Index (SSIM).
    Input tensors: shape (B, 1, H, W).
    """
    if clean.ndim == 2:
        clean = clean.unsqueeze(0).unsqueeze(0)
    elif clean.ndim == 3:
        clean = clean.unsqueeze(1)
        
    if restored.ndim == 2:
        restored = restored.unsqueeze(0).unsqueeze(0)
    elif restored.ndim == 3:
        restored = restored.unsqueeze(1)
        
    val = compute_pytorch_ssim(clean.float(), restored.float(), data_range=max_val)
    return float(val.item())


def compute_spectral_distances(
    H_src: torch.Tensor,
    H_tgt_star: torch.Tensor,
    S_y_tgt: torch.Tensor
) -> Tuple[float, float]:
    """Compute:
    1. Wiener-weighted spectral risk distance: sum_k S_y(k) * |H_src(k) - H*_tgt(k)|^2
    2. Unweighted L2 spectral distance: sum_k |H_src(k) - H*_tgt(k)|^2
    """
    diff_sq = (H_src - H_tgt_star) ** 2
    weighted_dist = torch.sum(S_y_tgt * diff_sq).item()
    unweighted_dist = torch.sum(diff_sq).item()
    return weighted_dist, unweighted_dist
