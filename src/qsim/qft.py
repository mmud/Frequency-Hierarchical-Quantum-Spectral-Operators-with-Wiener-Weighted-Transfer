"""
Quantum Fourier Transform (QFT) implementation.
Provides both:
1. Gate-level QFT (Hadamard, Controlled Phase, Swaps) for hardware/gate-count verification.
2. Fast FFT-accelerated QFT (exact, differentiable O(N log N)) for scalable simulation.
3. 2D QFT for 2D image patches (Row QFT followed by Column QFT).
"""

from typing import Optional
import numpy as np
import torch
from .simulator import StatevectorSimulator


def get_phase_matrix(theta: float, device: torch.device) -> torch.Tensor:
    """2x2 Phase gate: diag(1, e^{i * theta})."""
    val = torch.exp(1j * torch.tensor(theta, dtype=torch.float64, device=device))
    mat = torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j],
                        [0.0 + 0.0j, val]], dtype=torch.complex128, device=device)
    return mat


def get_hadamard_matrix(device: torch.device) -> torch.Tensor:
    """2x2 Hadamard gate: 1/sqrt(2) [[1, 1], [1, -1]]."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    return torch.tensor([[inv_sqrt2, inv_sqrt2],
                         [inv_sqrt2, -inv_sqrt2]], dtype=torch.complex128, device=device)


class GateQFT:
    """Gate-level Quantum Fourier Transform implemented on StatevectorSimulator.
    Standard convention: |j> -> 1/sqrt(N) sum_k exp(2pi * i * j * k / N) |k>.
    """
    def __init__(self, n_qubits: int, device: Optional[torch.device] = None):
        self.n_qubits = n_qubits
        self.device = device or torch.device("cpu")
        self.sim = StatevectorSimulator(n_qubits, device=self.device)
        self.h_gate = get_hadamard_matrix(self.device)

    def forward(self, state: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Apply gate-level QFT or IQFT to state (B, 2^n)."""
        sign = -1.0 if inverse else 1.0
        
        # If inverse, we can reverse the circuit operations or apply dagger
        if not inverse:
            # Standard QFT circuit
            for i in range(self.n_qubits):
                state = self.sim.apply_single_qubit_gate(state, self.h_gate, i)
                for j in range(i + 1, self.n_qubits):
                    k = j - i + 1
                    angle = 2.0 * np.pi / (2 ** k)
                    phase_mat = get_phase_matrix(angle, self.device)
                    # Controlled on qubit j, target qubit i
                    state = self.sim.apply_controlled_gate(state, phase_mat, [j], i)
            
            # Swaps to reverse qubit order
            for i in range(self.n_qubits // 2):
                j = self.n_qubits - 1 - i
                state = self._swap(state, i, j)
        else:
            # IQFT is inverse of QFT
            for i in range(self.n_qubits // 2):
                j = self.n_qubits - 1 - i
                state = self._swap(state, i, j)
                
            for i in reversed(range(self.n_qubits)):
                for j in reversed(range(i + 1, self.n_qubits)):
                    k = j - i + 1
                    angle = -2.0 * np.pi / (2 ** k)
                    phase_mat = get_phase_matrix(angle, self.device)
                    state = self.sim.apply_controlled_gate(state, phase_mat, [j], i)
                state = self.sim.apply_single_qubit_gate(state, self.h_gate, i)
                
        return state

    def _swap(self, state: torch.Tensor, q0: int, q1: int) -> torch.Tensor:
        """Swap qubits q0 and q1 using 3 CNOTs."""
        state = self.sim.apply_cnot(state, q0, q1)
        state = self.sim.apply_cnot(state, q1, q0)
        state = self.sim.apply_cnot(state, q0, q1)
        return state


def fast_qft_1d(state: torch.Tensor, n_qubits: int, inverse: bool = False) -> torch.Tensor:
    """Exact FFT-accelerated 1D QFT.
    Matches GateQFT convention:
    QFT is torch.fft.ifft(state, norm="ortho")
    IQFT is torch.fft.fft(state, norm="ortho")
    """
    if not inverse:
        return torch.fft.ifft(state, norm="ortho")
    else:
        return torch.fft.fft(state, norm="ortho")


def fast_qft_2d(state: torch.Tensor, n_row_qubits: int, n_col_qubits: int, inverse: bool = False) -> torch.Tensor:
    """Exact 2D QFT for rectangular or square patch statevectors.
    state: shape (B, 2^(n_row + n_col))
    State represents 2D patch of size (2^n_row, 2^n_col) flattened in row-major order.
    """
    B = state.shape[0]
    H = 1 << n_row_qubits
    W = 1 << n_col_qubits
    
    # Reshape to (B, H, W)
    grid = state.view(B, H, W)
    
    if not inverse:
        # 2D QFT
        grid_freq = torch.fft.ifft2(grid, norm="ortho")
    else:
        # 2D IQFT
        grid_freq = torch.fft.fft2(grid, norm="ortho")
        
    return grid_freq.reshape(B, H * W)
