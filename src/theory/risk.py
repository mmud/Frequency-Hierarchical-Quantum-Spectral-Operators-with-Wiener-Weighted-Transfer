"""
Wiener-Weighted Spectral Risk Functional and Theoretical Formulations.
Computes oracle Wiener filters, observation power spectra, exact excess risk,
and bounds for transfer performance.
"""

from typing import Tuple, Optional
import numpy as np
import torch


def compute_oracle_wiener(
    S_x: torch.Tensor,
    S_n: torch.Tensor
) -> torch.Tensor:
    """Compute optimal Wiener filter response H*(k) = S_x(k) / (S_x(k) + S_n(k)).
    
    Args:
        S_x: signal power spectrum, shape (..., K)
        S_n: noise power spectrum, shape (..., K)
        
    Returns:
        H_star: shape (..., K) in [0, 1]
    """
    denom = S_x + S_n
    safe_denom = torch.clamp(denom, min=1e-12)
    H_star = S_x / safe_denom
    return torch.clamp(H_star, 0.0, 1.0)


def compute_analytical_mse(
    H: torch.Tensor,
    S_x: torch.Tensor,
    S_n: torch.Tensor
) -> torch.Tensor:
    """Compute analytical MSE under stationary additive noise:
    R(H) = sum_k [ |1 - H(k)|^2 * S_x(k) + |H(k)|^2 * S_n(k) ]
    """
    term_signal = (1.0 - H) ** 2 * S_x
    term_noise = (H ** 2) * S_n
    return torch.sum(term_signal + term_noise, dim=-1)


def compute_excess_risk_identity(
    H: torch.Tensor,
    H_star: torch.Tensor,
    S_y: torch.Tensor
) -> torch.Tensor:
    """Compute excess MSE over the Wiener optimum:
    Delta R = sum_k S_y(k) * |H(k) - H*(k)|^2, where S_y = S_x + S_n.
    """
    diff_sq = (H - H_star) ** 2
    return torch.sum(S_y * diff_sq, dim=-1)


def estimate_power_spectrum_2d(
    patches: torch.Tensor,
    dim: Optional[Tuple[int, int]] = None
) -> torch.Tensor:
    """Estimate average power spectral density (PSD) over a batch of 2D patches.
    patches: shape (N, P, P)
    Returns: S_avg of shape (P * P,) flattened in 2D QFT frequency ordering.
    """
    N, P, _ = patches.shape
    # Compute 2D FFT with orthonormal normalization
    patches_c = patches.to(dtype=torch.complex128)
    # Match QFT definition: ifft2 with norm="ortho"
    F_2d = torch.fft.ifft2(patches_c, norm="ortho")
    # PSD is expectation of |F_2d|^2
    psd_2d = torch.mean(torch.abs(F_2d) ** 2, dim=0) # shape (P, P)
    return psd_2d.flatten()


def predict_transfer_psnr(
    H_src: torch.Tensor,
    H_star_tgt: torch.Tensor,
    S_y_tgt: torch.Tensor,
    R_star_tgt: torch.Tensor,
    max_val: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predict transfer MSE and target PSNR drop using excess risk formula.
    
    R_pred(H_src) = R*(tgt) + sum_k S_y,tgt(k) * |H_src(k) - H*_tgt(k)|^2
    Delta_PSNR_drop = 10 * log10(R_pred / R*)
    """
    excess_risk = compute_excess_risk_identity(H_src, H_star_tgt, S_y_tgt)
    R_pred = R_star_tgt + excess_risk
    
    # Target optimal PSNR
    psnr_star = 10.0 * torch.log10(torch.tensor(max_val ** 2, dtype=torch.float64) / torch.clamp(R_star_tgt, min=1e-12))
    psnr_pred = 10.0 * torch.log10(torch.tensor(max_val ** 2, dtype=torch.float64) / torch.clamp(R_pred, min=1e-12))
    delta_psnr = psnr_star - psnr_pred
    return R_pred, delta_psnr
