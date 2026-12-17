"""
Differentiable PyTorch Statevector Simulator.
Supports arbitrary single-qubit, two-qubit, and multi-controlled gates,
as well as fast diagonal operations and ancilla postselection.
"""

from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn


def get_ry_matrix(theta: torch.Tensor) -> torch.Tensor:
    """Batch of Ry(theta) 2x2 matrices.
    Ry(theta) = [[cos(theta/2), -sin(theta/2)],
                 [sin(theta/2),  cos(theta/2)]]
    """
    half_theta = theta * 0.5
    cos = torch.cos(half_theta)
    sin = torch.sin(half_theta)
    
    # Shape: (..., 2, 2)
    row0 = torch.stack([cos, -sin], dim=-1)
    row1 = torch.stack([sin, cos], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(dtype=torch.complex128)


def get_rz_matrix(theta: torch.Tensor) -> torch.Tensor:
    """Batch of Rz(theta) 2x2 matrices.
    Rz(theta) = [[exp(-i*theta/2), 0],
                 [0, exp(i*theta/2)]]
    """
    half_theta = theta * 0.5
    e_neg = torch.exp(-1j * half_theta.to(torch.complex128))
    e_pos = torch.exp(1j * half_theta.to(torch.complex128))
    zeros = torch.zeros_like(half_theta, dtype=torch.complex128)
    
    row0 = torch.stack([e_neg, zeros], dim=-1)
    row1 = torch.stack([zeros, e_pos], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class StatevectorSimulator:
    """PyTorch differentiable statevector simulator.
    Qubits are ordered from MSB (qubit 0) to LSB (qubit n-1).
    State vector shape: (Batch, 2^n) of complex128.
    """
    def __init__(self, n_qubits: int, device: Optional[torch.device] = None):
        self.n_qubits = n_qubits
        self.dim = 1 << n_qubits
        self.device = device or torch.device("cpu")

    def zero_state(self, batch_size: int = 1) -> torch.Tensor:
        """Create |0...0> state of shape (batch_size, dim)."""
        state = torch.zeros((batch_size, self.dim), dtype=torch.complex128, device=self.device)
        state[:, 0] = 1.0 + 0.0j
        return state

    def apply_single_qubit_gate(
        self,
        state: torch.Tensor,
        gate_matrix: torch.Tensor,
        target_qubit: int
    ) -> torch.Tensor:
        """Apply a 2x2 unitary gate to target_qubit (0 <= target_qubit < n).
        
        Args:
            state: shape (B, 2^n)
            gate_matrix: shape (2, 2) or (B, 2, 2)
            target_qubit: integer index, 0 is MSB, n-1 is LSB.
        """
        B = state.shape[0]
        # Reshape to (B, 2, 2, ..., 2) with n factors of 2
        tensor_state = state.view([B] + [2] * self.n_qubits)
        
        # Target qubit axis in tensor_state is (target_qubit + 1)
        axis = target_qubit + 1
        
        # If gate_matrix is (2, 2), expand to (B, 2, 2)
        if gate_matrix.ndim == 2:
            gate_matrix = gate_matrix.unsqueeze(0).expand(B, 2, 2)
        gate_matrix = gate_matrix.to(device=state.device, dtype=torch.complex128)

        # Einsum: contract axis of tensor_state with gate_matrix
        # Example for target=1 in 3 qubits: state(b, q0, q1, q2), gate(b, out, q1) -> new_state(b, q0, out, q2)
        # Move target axis to the end, multiply, then move back
        tensor_state = tensor_state.transpose(axis, -1)  # now target is at -1
        # Multiply: (B, ..., 2) x (B, 2, 2) -> (B, ..., 2)
        # Using bmm or matmul
        out = torch.matmul(tensor_state, gate_matrix.transpose(-1, -2))
        out = out.transpose(axis, -1)
        return out.contiguous().view(B, self.dim)

    def apply_cnot(self, state: torch.Tensor, control: int, target: int) -> torch.Tensor:
        """Apply CNOT between control and target qubit."""
        B = state.shape[0]
        tensor_state = state.view([B] + [2] * self.n_qubits)
        ctrl_axis = control + 1
        tgt_axis = target + 1
        
        # When control qubit is 1, flip target qubit
        # Slice where control == 1
        slices_ctrl1 = [slice(None)] * (self.n_qubits + 1)
        slices_ctrl1[ctrl_axis] = 1
        
        # In this subspace, flip target qubit (target 0 <-> 1)
        # To do this safely with autograd:
        x_gate = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128, device=state.device)
        return self.apply_controlled_gate(state, x_gate, [control], target)

    def apply_controlled_gate(
        self,
        state: torch.Tensor,
        gate_matrix: torch.Tensor,
        controls: List[int],
        target: int
    ) -> torch.Tensor:
        """Apply gate_matrix to target qubit controlled on control qubits being |1>."""
        B = state.shape[0]
        tensor_state = state.view([B] + [2] * self.n_qubits)
        
        if gate_matrix.ndim == 2:
            gate_matrix = gate_matrix.unsqueeze(0).expand(B, 2, 2)
        gate_matrix = gate_matrix.to(device=state.device, dtype=torch.complex128)
        
        # Build index selector where all controls are 1
        # We can construct full diagonal or direct tensor manipulation
        # Direct index masking in 1D is very fast for statevectors:
        mask = torch.ones(self.dim, dtype=torch.bool, device=state.device)
        for c in controls:
            bit_shift = self.n_qubits - 1 - c
            indices = torch.arange(self.dim, device=state.device)
            c_mask = (indices >> bit_shift) & 1 == 1
            mask = mask & c_mask
        
        # In the masked subspace, pair index where target bit is 0 with target bit is 1
        tgt_shift = self.n_qubits - 1 - target
        idx = torch.arange(self.dim, device=state.device)
        idx_0 = idx[(mask) & (((idx >> tgt_shift) & 1) == 0)]
        idx_1 = idx_0 | (1 << tgt_shift)
        
        # Create output clone
        out = state.clone()
        v0 = state[:, idx_0] # (B, K)
        v1 = state[:, idx_1] # (B, K)
        
        # Matrix multiply: [v0, v1] * gate.T
        # gate is (B, 2, 2), elements: g00, g01; g10, g11
        g00 = gate_matrix[:, 0, 0].unsqueeze(1)
        g01 = gate_matrix[:, 0, 1].unsqueeze(1)
        g10 = gate_matrix[:, 1, 0].unsqueeze(1)
        g11 = gate_matrix[:, 1, 1].unsqueeze(1)
        
        out[:, idx_0] = g00 * v0 + g01 * v1
        out[:, idx_1] = g10 * v0 + g11 * v1
        return out

    def apply_diagonal(self, state: torch.Tensor, diag: torch.Tensor) -> torch.Tensor:
        """Apply diagonal operator: state = state * diag.
        diag shape: (B, 2^n) or (2^n,)
        """
        if diag.ndim == 1:
            diag = diag.unsqueeze(0)
        return state * diag.to(dtype=torch.complex128, device=state.device)

    def postselect(self, state: torch.Tensor, ancilla_qubit: int, desired_val: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Postselect on ancilla_qubit == desired_val (0 or 1).
        
        Args:
            state: shape (B, 2^n)
            ancilla_qubit: int index of ancilla (0 to n-1)
            desired_val: 0 or 1
            
        Returns:
            projected_state: shape (B, 2^(n-1)), normalized on postselected space
            success_probability: shape (B,), P = ||P_0 psi||^2
        """
        B = state.shape[0]
        shift = self.n_qubits - 1 - ancilla_qubit
        indices = torch.arange(self.dim, device=state.device)
        anc_bits = (indices >> shift) & 1
        mask = (anc_bits == desired_val)
        
        post_unnorm = state[:, mask] # shape (B, 2^(n-1))
        prob = torch.sum(torch.abs(post_unnorm) ** 2, dim=-1) # shape (B,)
        
        norm = torch.sqrt(torch.clamp(prob, min=1e-12)).unsqueeze(-1)
        normalized = post_unnorm / norm
        return normalized, prob
