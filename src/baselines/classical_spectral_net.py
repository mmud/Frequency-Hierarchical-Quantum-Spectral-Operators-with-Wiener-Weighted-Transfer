"""
Trainable Classical Spectral Filter Baseline.
Optimizes a parameterized diagonal frequency filter H_theta(k) in [0, 1]
using identical parameterizations and loss as the quantum spectral operator.
"""

from typing import Optional
import torch
import torch.nn as nn
from .standard_filters import make_frequency_radius_grid


class ClassicalSpectralFilter(nn.Module):
    """Classical trainable spectral filter with two parameterization options:
    1. 'radial': parameterizes H as a function of frequency radius r using a small MLP or spline.
    2. 'bitwise': parameterizes H using bitwise-additive terms matching the quantum controlled rotations.
    3. 'direct': direct free parameter per frequency mode.
    """
    def __init__(
        self,
        patch_size: int,
        mode: str = "bitwise",
        n_radial_bins: int = 16
    ):
        super().__init__()
        self.patch_size = patch_size
        self.dim = patch_size * patch_size
        self.n_qubits = int(torch.log2(torch.tensor(self.dim)).item())
        self.mode = mode
        
        if mode == "direct":
            # Free parameter per mode in logit space
            self.logits = nn.Parameter(torch.zeros(self.dim, dtype=torch.float64))
        elif mode == "radial":
            self.register_buffer("r_grid", make_frequency_radius_grid(patch_size, torch.device("cpu")))
            self.net = nn.Sequential(
                nn.Linear(1, 16, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(16, 1, dtype=torch.float64)
            )
        elif mode == "bitwise":
            # Matching the quantum bitwise-additive parameterization:
            # alpha(k) = a_0 + sum_j a_j * k_j + sum_{j<l} b_{jl} * k_j * k_l
            self.a0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
            self.single_qubit = nn.Parameter(torch.zeros(self.n_qubits, dtype=torch.float64))
            n_pairs = self.n_qubits * (self.n_qubits - 1) // 2
            self.two_qubit = nn.Parameter(torch.zeros(n_pairs, dtype=torch.float64))
            
            # Precompute bit table for basis states 0..dim-1
            # bit_table shape: (dim, n_qubits)
            indices = torch.arange(self.dim)
            bits = torch.zeros(self.dim, self.n_qubits, dtype=torch.float64)
            for j in range(self.n_qubits):
                shift = self.n_qubits - 1 - j
                bits[:, j] = ((indices >> shift) & 1).to(dtype=torch.float64)
            self.register_buffer("bits", bits)
            
            # Pair indices
            pair_list = []
            for j in range(self.n_qubits):
                for l in range(j + 1, self.n_qubits):
                    pair_list.append((j, l))
            self.pair_list = pair_list
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def get_filter_response(self) -> torch.Tensor:
        """Get frequency response H(k) in [0, 1]."""
        if self.mode == "direct":
            return torch.sigmoid(self.logits)
        elif self.mode == "radial":
            r_in = self.r_grid.unsqueeze(-1)
            return torch.sigmoid(self.net(r_in)).squeeze(-1)
        elif self.mode == "bitwise":
            # alpha(k) = a0 + sum_j a_j * bits[:, j] + sum_{j<l} b_{jl} * bits[:, j] * bits[:, l]
            val = self.a0 + torch.matmul(self.bits, self.single_qubit)
            if len(self.pair_list) > 0:
                pair_terms = []
                for p_idx, (j, l) in enumerate(self.pair_list):
                    pair_terms.append(self.bits[:, j] * self.bits[:, l])
                pair_matrix = torch.stack(pair_terms, dim=-1) # (dim, n_pairs)
                val = val + torch.matmul(pair_matrix, self.two_qubit)
            # In quantum block-encoding, H(k) = cos(alpha/2) or sigmoid(val)
            # Here cos(alpha(k) / 2) squared or clamp:
            return torch.cos(val * 0.5) ** 2

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Filter batch of 2D patches: (B, P, P) with amplitude normalization."""
        B, P, _ = patches.shape
        flat = patches.view(B, self.dim)
        norms = torch.norm(flat, p=2, dim=-1, keepdim=True)
        safe_norms = torch.clamp(norms, min=1e-10)
        norm_patches = (flat / safe_norms).view(B, P, P)
        
        H = self.get_filter_response()
        
        patch_c = norm_patches.to(dtype=torch.complex128)
        F_2d = torch.fft.ifft2(patch_c, norm="ortho").reshape(B, P * P)
        F_filt = F_2d * H.unsqueeze(0).to(dtype=torch.complex128)
        out_c = torch.fft.fft2(F_filt.view(B, P, P), norm="ortho")
        out_real = torch.real(out_c).view(B, self.dim)
        
        restored_flat = out_real * safe_norms
        return restored_flat.view(B, P, P)
