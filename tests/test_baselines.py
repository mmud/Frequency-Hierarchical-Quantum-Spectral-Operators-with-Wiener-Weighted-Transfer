"""
Verification of classical baselines (Wiener, Gaussian, Classical Spectral Net)
on Set12 benchmark images at sigma=25/255.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.data.loader import load_grayscale_image, add_gaussian_noise
from src.baselines.wiener import wiener_denoise_image
from src.baselines.standard_filters import (
    gaussian_filter_response,
    filter_image_with_response,
)
from src.baselines.classical_spectral_net import ClassicalSpectralFilter
from src.eval.metrics import compute_psnr


def test_classical_wiener_on_set12():
    """Verify Oracle and Empirical Wiener filters improve PSNR on Set12 image."""
    img_path = Path("data/Set12/01.png")
    assert img_path.exists(), "Set12 image 01.png must be present"
    
    clean = load_grayscale_image(img_path)
    sigma = 25.0 / 255.0
    noisy = add_gaussian_noise(clean, sigma=sigma, seed=42)
    
    psnr_noisy = compute_psnr(clean, noisy)
    # At sigma=25/255 (std approx 0.098), noisy PSNR is around 20.17 dB
    assert 19.5 <= psnr_noisy <= 20.8, f"Unexpected noisy PSNR: {psnr_noisy}"
    
    # Run Oracle Wiener (patch size 8)
    restored_oracle, H_oracle = wiener_denoise_image(
        noisy, clean_img=clean, sigma=sigma, patch_size=8, stride=4
    )
    psnr_oracle = compute_psnr(clean, restored_oracle)
    gain_oracle = psnr_oracle - psnr_noisy
    print(f"Oracle Wiener PSNR: {psnr_oracle:.2f} dB (Gain: +{gain_oracle:.2f} dB)")
    assert gain_oracle >= 4.0, f"Oracle Wiener gain too low: {gain_oracle:.2f} dB"
    
    # Run Empirical Wiener
    restored_emp, H_emp = wiener_denoise_image(
        noisy, clean_img=None, sigma=sigma, patch_size=8, stride=4
    )
    psnr_emp = compute_psnr(clean, restored_emp)
    gain_emp = psnr_emp - psnr_noisy
    print(f"Empirical Wiener PSNR: {psnr_emp:.2f} dB (Gain: +{gain_emp:.2f} dB)")
    assert gain_emp >= 3.0, f"Empirical Wiener gain too low: {gain_emp:.2f} dB"


def test_gaussian_filter_on_set12():
    """Verify Gaussian lowpass baseline."""
    img_path = Path("data/Set12/01.png")
    clean = load_grayscale_image(img_path)
    sigma = 25.0 / 255.0
    noisy = add_gaussian_noise(clean, sigma=sigma, seed=42)
    psnr_noisy = compute_psnr(clean, noisy)
    
    # D0 around 0.25 is standard for sigma=25
    H_gauss = gaussian_filter_response(P=8, D0=0.25, device=torch.device("cpu"))
    restored = filter_image_with_response(noisy, H_gauss, patch_size=8, stride=4)
    psnr_gauss = compute_psnr(clean, restored)
    gain_gauss = psnr_gauss - psnr_noisy
    print(f"Gaussian Lowpass PSNR: {psnr_gauss:.2f} dB (Gain: +{gain_gauss:.2f} dB)")
    assert gain_gauss >= 2.0, f"Gaussian filter gain too low: {gain_gauss:.2f} dB"


def test_classical_spectral_net_forward():
    """Verify classical spectral filter forward pass and differentiability."""
    model = ClassicalSpectralFilter(patch_size=8, mode="bitwise")
    patches = torch.rand(4, 8, 8, dtype=torch.float64)
    out = model(patches)
    assert out.shape == patches.shape
    loss = torch.mean((out - patches) ** 2)
    loss.backward()
    assert model.a0.grad is not None
    assert model.single_qubit.grad is not None
