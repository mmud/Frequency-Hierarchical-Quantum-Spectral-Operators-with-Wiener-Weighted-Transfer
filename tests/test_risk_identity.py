"""
Numerical verification of the Wiener excess-risk identity:
R(H) - R(H*) == sum_k (S_x(k) + S_n(k)) * |H(k) - H*(k)|^2
"""

import numpy as np
import pytest
import torch

from src.theory.risk import (
    compute_oracle_wiener,
    compute_analytical_mse,
    compute_excess_risk_identity,
)


def test_excess_risk_identity_exact():
    """Verify that R(H) - R(H*) == sum_k S_y(k) * |H(k) - H*(k)|^2 to machine precision."""
    torch.manual_seed(42)
    K = 64 # 64 frequency modes (e.g. 8x8 patch)
    
    # Generate random signal and noise power spectra
    S_x = torch.rand(10, K, dtype=torch.float64) * 5.0 + 0.1
    S_n = torch.rand(10, K, dtype=torch.float64) * 0.5 + 0.05
    S_y = S_x + S_n
    
    H_star = compute_oracle_wiener(S_x, S_n)
    R_star = compute_analytical_mse(H_star, S_x, S_n)
    
    # Test across 20 arbitrary filters H in [0, 1]
    for _ in range(20):
        H = torch.rand(10, K, dtype=torch.float64)
        
        R_H = compute_analytical_mse(H, S_x, S_n)
        actual_excess = R_H - R_star
        predicted_excess = compute_excess_risk_identity(H, H_star, S_y)
        
        # Max relative difference
        rel_diff = torch.abs(actual_excess - predicted_excess) / torch.clamp(actual_excess, min=1e-12)
        max_rel_diff = torch.max(rel_diff).item()
        
        assert max_rel_diff < 1e-12, f"Excess risk identity failed with rel error: {max_rel_diff}"


def test_empirical_monte_carlo_convergence():
    """Verify that empirical sample average MSE converges to analytical R(H) as N -> inf."""
    torch.manual_seed(999)
    K = 16
    S_x = torch.tensor([1.0 / (k + 1) for k in range(K)], dtype=torch.float64)
    S_n = torch.full((K,), 0.04, dtype=torch.float64) # sigma^2 = 0.04
    S_y = S_x + S_n
    
    H_star = compute_oracle_wiener(S_x, S_n)
    H_test = torch.clamp(H_star + 0.2 * torch.sin(torch.arange(K, dtype=torch.float64)), 0.0, 1.0)
    
    analytical_excess = compute_excess_risk_identity(H_test, H_star, S_y).item()
    
    # Monte Carlo simulation with N samples
    N = 200_000
    # Generate complex normal frequency components
    x_re = torch.randn(N, K, dtype=torch.float64) * torch.sqrt(S_x * 0.5)
    x_im = torch.randn(N, K, dtype=torch.float64) * torch.sqrt(S_x * 0.5)
    x = torch.complex(x_re, x_im)
    
    n_re = torch.randn(N, K, dtype=torch.float64) * torch.sqrt(S_n * 0.5)
    n_im = torch.randn(N, K, dtype=torch.float64) * torch.sqrt(S_n * 0.5)
    n = torch.complex(n_re, n_im)
    
    y = x + n
    
    # Filter with H_test and H_star
    x_hat_test = H_test.unsqueeze(0) * y
    x_hat_star = H_star.unsqueeze(0) * y
    
    mse_test = torch.mean(torch.sum(torch.abs(x_hat_test - x) ** 2, dim=-1)).item()
    mse_star = torch.mean(torch.sum(torch.abs(x_hat_star - x) ** 2, dim=-1)).item()
    
    empirical_excess = mse_test - mse_star
    
    # Monte Carlo error is within 3 standard errors
    abs_err = abs(empirical_excess - analytical_excess)
    assert abs_err < 0.02, f"Monte Carlo divergence: empirical={empirical_excess}, analytical={analytical_excess}"
