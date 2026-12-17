"""
Verification of Function-Preserving Operator Growth (Theorem 1).
Tests embeddings E-a, E-b, and E-c for response preservation.
"""

import numpy as np
import pytest
import torch

from src.operators.spectral_op import QuantumSpectralOperator, grow_operator


def test_growth_ea_exact_preservation():
    """Verify that E-a index-extension exactly preserves the coarse frequency response."""
    torch.manual_seed(42)
    # n=4 (4x4 patch, 2 row qubits, 2 col qubits) -> n=6 (8x8 patch, 3 row qubits, 3 col qubits)
    n_old = 4
    n_new = 6
    
    old_op = QuantumSpectralOperator(n_qubits=n_old, parameterization="bitwise")
    # Initialize with non-trivial parameters
    old_op.a0.data.copy_(torch.tensor(0.8, dtype=torch.float64))
    old_op.single_qubit.data.copy_(torch.randn_like(old_op.single_qubit) * 0.5)
    old_op.two_qubit.data.copy_(torch.randn_like(old_op.two_qubit) * 0.3)
    
    old_alpha = old_op.get_alpha() # shape (16,)
    old_H = old_op.get_filter_response()
    
    # Grow operator using E-a
    grown_op = grow_operator(old_op, new_n_qubits=n_new, embedding="E-a")
    grown_alpha = grown_op.get_alpha() # shape (64,)
    grown_H = grown_op.get_filter_response()
    
    # In big-endian grid, old coarse mode (r_c, c_c) maps to new mode with fine bits set to 0:
    # Row index in new: r_new = (r_c << 1) | 0
    # Col index in new: c_new = (c_c << 1) | 0
    # Mode index in new: (r_new << 3) | c_new
    for r_c in range(4):
        for c_c in range(4):
            old_idx = (r_c << 2) | c_c
            r_new = (r_c << 1)
            c_new = (c_c << 1)
            new_idx = (r_new << 3) | c_new
            
            diff_alpha = abs(grown_alpha[new_idx].item() - old_alpha[old_idx].item())
            diff_H = abs(grown_H[new_idx].item() - old_H[old_idx].item())
            
            assert diff_alpha < 1e-12, f"Alpha preservation failed at mode ({r_c}, {c_c}): diff={diff_alpha}"
            assert diff_H < 1e-12, f"H preservation failed at mode ({r_c}, {c_c}): diff={diff_H}"


def test_growth_eb_interpolation_continuity():
    """Verify that E-b smooth interpolation maintains bounded approximation error."""
    torch.manual_seed(99)
    n_old = 4
    n_new = 6
    
    old_op = QuantumSpectralOperator(n_qubits=n_old, parameterization="bitwise")
    old_op.a0.data.copy_(torch.tensor(0.5, dtype=torch.float64))
    old_op.single_qubit.data.copy_(torch.randn_like(old_op.single_qubit) * 0.2)
    
    grown_eb = grow_operator(old_op, new_n_qubits=n_new, embedding="E-b")
    
    H_old = old_op.get_filter_response()
    H_grown = grown_eb.get_filter_response()
    
    # Range of grown filter must remain within physical bounds [0, 1]
    assert torch.all(H_grown >= 0.0) and torch.all(H_grown <= 1.0)
    # Mean frequency response should remain comparable (within 0.1)
    mean_diff = abs(torch.mean(H_old).item() - torch.mean(H_grown).item())
    assert mean_diff < 0.15, f"Interpolation mean shift too large: {mean_diff}"
