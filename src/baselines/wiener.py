"""
Classical Wiener filter implementation (Global and Patch-based).
Supports both Oracle Wiener (using ground-truth PSD) and Empirical Wiener (estimated PSD).
"""

from typing import Tuple, Optional
import numpy as np
import torch
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from src.theory.risk import compute_oracle_wiener, estimate_power_spectrum_2d


def apply_wiener_filter_patch(
    noisy_patch: torch.Tensor,
    H: torch.Tensor
) -> torch.Tensor:
    """Apply frequency response H to 2D patches.
    noisy_patch: shape (B, P, P)
    H: shape (P * P,) in QFT/FFT frequency order
    """
    B, P, _ = noisy_patch.shape
    patch_c = noisy_patch.to(dtype=torch.complex128)
    
    # Forward 2D FFT (QFT convention: ifft2 with norm="ortho")
    F_2d = torch.fft.ifft2(patch_c, norm="ortho").reshape(B, P * P)
    
    # Multiply by filter
    F_filtered = F_2d * H.unsqueeze(0).to(dtype=torch.complex128, device=noisy_patch.device)
    
    # Inverse 2D FFT (IQFT convention: fft2 with norm="ortho")
    filtered_grid = torch.fft.fft2(F_filtered.view(B, P, P), norm="ortho")
    return torch.real(filtered_grid)


def wiener_denoise_image(
    noisy_img: torch.Tensor,
    clean_img: Optional[torch.Tensor] = None,
    sigma: float = 25.0 / 255.0,
    patch_size: int = 8,
    stride: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Denoise image using patch-based Wiener filter.
    
    Args:
        noisy_img: shape (1, 1, H, W) in [0, 1]
        clean_img: optional ground truth (if provided, computes Oracle Wiener)
        sigma: noise standard deviation
        patch_size: patch size P
        stride: patch stride S
        
    Returns:
        restored_img: shape (1, 1, H, W)
        H_filter: learned/computed filter response shape (P * P,)
    """
    noisy_patches, orig_shape, pad_shape = extract_patches_2d(noisy_img, patch_size, stride)
    S_n = torch.full((patch_size * patch_size,), (sigma ** 2), dtype=torch.float64, device=noisy_img.device)
    
    if clean_img is not None:
        clean_patches, _, _ = extract_patches_2d(clean_img, patch_size, stride)
        S_x = estimate_power_spectrum_2d(clean_patches)
    else:
        S_y = estimate_power_spectrum_2d(noisy_patches)
        S_x = torch.clamp(S_y - S_n, min=1e-4 * S_y)
        
    H = compute_oracle_wiener(S_x, S_n)
    
    filtered_patches = apply_wiener_filter_patch(noisy_patches, H)
    restored = reassemble_patches_2d(
        filtered_patches, batch_size=1, patch_size=patch_size, stride=stride,
        original_shape=orig_shape, padded_shape=pad_shape, use_hann=True
    )
    return restored, H
