"""
Standard frequency-domain filters: Gaussian and Butterworth filters.
"""

from typing import Tuple
import numpy as np
import torch
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from .wiener import apply_wiener_filter_patch


def make_frequency_radius_grid(P: int, device: torch.device) -> torch.Tensor:
    """Compute normalized radial frequency for each basis in (P, P) QFT grid.
    Frequencies wrap around: index 0 is DC, 1..P/2 are positive, P/2..P-1 are negative.
    """
    freqs = torch.fft.fftfreq(P, d=1.0, device=device).to(dtype=torch.float64)
    # 2D grid
    fy, fx = torch.meshgrid(freqs, freqs, indexing="ij")
    r = torch.sqrt(fx ** 2 + fy ** 2) # radius in [0, 0.707]
    return r.flatten()


def gaussian_filter_response(P: int, D0: float, device: torch.device) -> torch.Tensor:
    """Gaussian lowpass filter: H(r) = exp(- r^2 / (2 * D0^2))."""
    r = make_frequency_radius_grid(P, device)
    H = torch.exp(- (r ** 2) / (2.0 * (D0 ** 2) + 1e-12))
    return torch.clamp(H, 0.0, 1.0)


def butterworth_filter_response(P: int, D0: float, order: int, device: torch.device) -> torch.Tensor:
    """Butterworth lowpass filter: H(r) = 1 / (1 + (r / D0)^(2 * order))."""
    r = make_frequency_radius_grid(P, device)
    H = 1.0 / (1.0 + (r / (D0 + 1e-12)) ** (2 * order))
    return torch.clamp(H, 0.0, 1.0)


def filter_image_with_response(
    noisy_img: torch.Tensor,
    H: torch.Tensor,
    patch_size: int = 8,
    stride: int = 4
) -> torch.Tensor:
    """Filter image with fixed spectral response H."""
    patches, orig_shape, pad_shape = extract_patches_2d(noisy_img, patch_size, stride)
    filtered_patches = apply_wiener_filter_patch(patches, H)
    restored = reassemble_patches_2d(
        filtered_patches, batch_size=1, patch_size=patch_size, stride=stride,
        original_shape=orig_shape, padded_shape=pad_shape, use_hann=True
    )
    return restored
