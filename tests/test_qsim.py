"""
Cross-validation tests for PyTorch Statevector Simulator & QFT
against PennyLane and Qiskit.
"""

import numpy as np
import pytest
import torch

from src.qsim.simulator import StatevectorSimulator, get_ry_matrix, get_rz_matrix
from src.qsim.qft import GateQFT, fast_qft_1d, fast_qft_2d


def test_simulator_basic_gates():
    sim = StatevectorSimulator(n_qubits=2)
    state = sim.zero_state(batch_size=1) # |00>
    
    # Apply X to qubit 0 (MSB) -> |10>
    x_gate = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    state = sim.apply_single_qubit_gate(state, x_gate, target_qubit=0)
    expected = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.complex128)
    assert torch.allclose(state, expected, atol=1e-12)
    
    # Apply CNOT ctrl=0, tgt=1 -> |11>
    state = sim.apply_cnot(state, control=0, target=1)
    expected = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.complex128)
    assert torch.allclose(state, expected, atol=1e-12)


def test_gate_qft_vs_fast_qft():
    """Verify that GateQFT exactly equals fast_qft_1d for n=2, 3, 4."""
    for n in [2, 3, 4]:
        dim = 1 << n
        sim = StatevectorSimulator(n_qubits=n)
        gate_qft = GateQFT(n_qubits=n)
        
        # Test on random complex state
        torch.manual_seed(42 + n)
        real = torch.randn(2, dim, dtype=torch.float64)
        imag = torch.randn(2, dim, dtype=torch.float64)
        state = (real + 1j * imag).to(torch.complex128)
        state = state / torch.norm(state, dim=-1, keepdim=True)
        
        # QFT
        qft_gate = gate_qft.forward(state, inverse=False)
        qft_fast = fast_qft_1d(state, n_qubits=n, inverse=False)
        max_diff = torch.max(torch.abs(qft_gate - qft_fast)).item()
        assert max_diff < 1e-12, f"QFT mismatch for n={n}: {max_diff}"
        
        # IQFT
        iqft_gate = gate_qft.forward(qft_gate, inverse=True)
        max_diff_inv = torch.max(torch.abs(iqft_gate - state)).item()
        assert max_diff_inv < 1e-12, f"IQFT inversion error for n={n}: {max_diff_inv}"


def test_qft_vs_pennylane():
    """Verify against PennyLane QFT."""
    import pennylane as qml
    
    for n in [2, 3, 4]:
        dim = 1 << n
        dev = qml.device("default.qubit", wires=n)
        
        @qml.qnode(dev)
        def pl_qft(init_state):
            qml.StatePrep(init_state, wires=range(n))
            qml.QFT(wires=range(n))
            return qml.state()
            
        np.random.seed(100 + n)
        rnd = np.random.randn(dim) + 1j * np.random.randn(dim)
        rnd = rnd / np.linalg.norm(rnd)
        
        pl_result = pl_qft(rnd)
        
        # Compare with our fast_qft_1d and GateQFT
        state_t = torch.tensor(rnd, dtype=torch.complex128).unsqueeze(0)
        our_result = fast_qft_1d(state_t, n_qubits=n, inverse=False).squeeze(0).numpy()
        
        max_err = np.max(np.abs(pl_result - our_result))
        assert max_err < 1e-10, f"PennyLane discrepancy for n={n}: {max_err}"


def test_qft_vs_qiskit():
    """Verify against Qiskit QFT."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFT
    from qiskit.quantum_info import Statevector
    
    for n in [2, 3, 4]:
        dim = 1 << n
        np.random.seed(200 + n)
        rnd = np.random.randn(dim) + 1j * np.random.randn(dim)
        rnd = rnd / np.linalg.norm(rnd)
        
        # In Qiskit, QFT gate:
        qc = QuantumCircuit(n)
        qc.initialize(rnd, range(n))
        qc.append(QFT(n), range(n))
        
        sv = Statevector(qc)
        qiskit_result = np.array(sv.data)
        
        state_t = torch.tensor(rnd, dtype=torch.complex128).unsqueeze(0)
        our_result = fast_qft_1d(state_t, n_qubits=n, inverse=False).squeeze(0).numpy()
        
        max_err = np.max(np.abs(qiskit_result - our_result))
        assert max_err < 1e-10, f"Qiskit discrepancy for n={n}: {max_err}"


def test_postselection():
    """Verify single-ancilla postselection mechanics."""
    # n=2 (1 system qubit + 1 ancilla)
    sim = StatevectorSimulator(n_qubits=2)
    # Prepare |0>_sys |0>_anc, apply Ry(alpha) on ancilla
    state = sim.zero_state(batch_size=1)
    alpha = torch.tensor([0.6], dtype=torch.float64)
    ry = get_ry_matrix(alpha)
    # ancilla is qubit 1 (LSB)
    state = sim.apply_single_qubit_gate(state, ry, target_qubit=1)
    
    # State is cos(alpha/2)|00> + sin(alpha/2)|01>
    post_state, prob = sim.postselect(state, ancilla_qubit=1, desired_val=0)
    expected_prob = torch.cos(alpha * 0.5) ** 2
    assert torch.allclose(prob, expected_prob, atol=1e-12)
    # System qubit is strictly |0> (shape (1, 2))
    assert torch.allclose(post_state, torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=torch.complex128), atol=1e-12)
