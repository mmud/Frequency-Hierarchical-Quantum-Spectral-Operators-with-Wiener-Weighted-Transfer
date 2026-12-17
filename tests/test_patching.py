"""
Unit tests for Patching, Overlap-Add, and Amplitude Encoding.
Verifies exact identity reconstruction (PSNR > 100 dB).
"""

import numpy as np
import pytest
import torch

from src.encoding.patching import (
    extract_patches_2d,
    reassemble_patches_2d,
    AmplitudeEncoder,
)


def compute_psnr(orig: torch.Tensor, recon: torch.Tensor, max_val: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in dB."""
    mse = torch.mean((orig - recon) ** 2).item()
    if mse == 0 or mse < 1e-15:
        return 150.0  # Numerical infinity representation
    return 10.0 * np.log10((max_val ** 2) / mse)


def test_identity_patch_reconstruction():
    """Verify that extract_patches -> reassemble_patches is lossless (PSNR > 100 dB)."""
    torch.manual_seed(42)
    # Test different patch sizes and strides
    for patch_size in [8, 16]:
        stride = patch_size // 2
        # Arbitrary image size (not necessarily multiple of patch_size)
        H, W = 64, 64
        image = torch.rand((2, 1, H, W), dtype=torch.float64)
        
        patches, orig_shape, pad_shape = extract_patches_2d(image, patch_size, stride)
        recon = reassemble_patches_2d(patches, batch_size=2, patch_size=patch_size,
                                      stride=stride, original_shape=orig_shape,
                                      padded_shape=pad_shape, use_hann=True)
        
        psnr = compute_psnr(image, recon)
        assert psnr > 100.0, f"Identity reconstruction PSNR too low for P={patch_size}: {psnr} dB"


def test_amplitude_encoder_lossless():
    """Verify amplitude encoder encode -> decode identity on patches."""
    patch_size = 8
    encoder = AmplitudeEncoder(patch_size=patch_size)
    
    torch.manual_seed(123)
    patches = torch.rand((4, patch_size, patch_size), dtype=torch.float64) + 0.1
    
    state, norms = encoder.encode(patches)
    # Check normalization: sum |state|^2 == 1
    state_norms = torch.sum(torch.abs(state) ** 2, dim=-1)
    assert torch.allclose(state_norms, torch.ones_like(state_norms), atol=1e-12)
    
    decoded = encoder.decode(state, norms)
    max_err = torch.max(torch.abs(patches - decoded)).item()
    assert max_err < 1e-12, f"Amplitude encoding reconstruction error: {max_err}"
