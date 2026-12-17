"""
Differentiable Training and Optimization Engine for Quantum Spectral Operators.
Tracks circuit evaluations, gradient variance (barren plateau diagnosis),
and evaluation metrics across epochs.
"""

from typing import Dict, List, Optional, Tuple, Any
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator


def train_operator(
    model: nn.Module,
    train_noisy: torch.Tensor,
    train_clean: torch.Tensor,
    val_noisy: torch.Tensor,
    val_clean: torch.Tensor,
    n_steps: int = 150,
    batch_size: int = 64,
    lr: float = 0.05,
    seed: int = 42,
    target_psnr: Optional[float] = None
) -> Dict[str, Any]:
    """Train spectral operator using Adam optimizer on patch pairs.
    
    Returns:
        results dict containing:
            'history': list of metric records per step
            'steps_to_target': int or None
            'circuit_evals_to_target': int or None
            'final_val_psnr': float
            'final_val_ssim': float
            'initial_grad_variance': float
            'mean_postselection_prob': float
            'wall_clock_sec': float
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Dataset and DataLoader
    dataset = TensorDataset(train_noisy, train_clean)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    history = []
    circuit_evals = 0
    steps_to_target = None
    circuit_evals_to_target = None
    
    start_time = time.time()
    grad_norms = []
    
    data_iter = iter(loader)
    
    for step in range(n_steps):
        try:
            batch_noisy, batch_clean = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch_noisy, batch_clean = next(data_iter)
            
        optimizer.zero_grad()
        
        # Forward pass
        if isinstance(model, QuantumSpectralOperator):
            pred_patches, p_succ = model.filter_patches(batch_noisy)
        else:
            pred_patches = model(batch_noisy)
            p_succ = torch.tensor(1.0)
            
        loss = loss_fn(pred_patches, batch_clean)
        
        # Backward pass
        loss.backward()
        
        # Circuit evaluations: 1 forward + 1 backward (adjoint / parameter-shift equivalent)
        circuit_evals += 2 * batch_noisy.shape[0]
        
        # Measure gradient norms
        total_norm_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm_sq += param_norm ** 2
        grad_norm = np.sqrt(total_norm_sq)
        grad_norms.append(grad_norm)
        
        optimizer.step()
        
        # Periodic evaluation on validation patches
        if step % 10 == 0 or step == n_steps - 1:
            with torch.no_grad():
                if isinstance(model, QuantumSpectralOperator):
                    val_pred, val_p_succ = model.filter_patches(val_noisy)
                    mean_p_succ = val_p_succ.item()
                else:
                    val_pred = model(val_noisy)
                    mean_p_succ = 1.0
                    
                val_mse = loss_fn(val_pred, val_clean).item()
                val_psnr = compute_psnr(val_clean, val_pred)
                
                record = {
                    "step": step,
                    "train_loss": loss.item(),
                    "val_loss": val_mse,
                    "val_psnr": val_psnr,
                    "circuit_evals": circuit_evals,
                    "p_succ": mean_p_succ,
                    "grad_norm": grad_norm
                }
                history.append(record)
                
                if target_psnr is not None and val_psnr >= target_psnr and steps_to_target is None:
                    steps_to_target = step
                    circuit_evals_to_target = circuit_evals
                    
    wall_clock = time.time() - start_time
    
    # Final evaluation
    with torch.no_grad():
        if isinstance(model, QuantumSpectralOperator):
            val_pred, val_p_succ = model.filter_patches(val_noisy)
            final_p_succ = val_p_succ.item()
        else:
            val_pred = model(val_noisy)
            final_p_succ = 1.0
        final_psnr = compute_psnr(val_clean, val_pred)
        
    initial_grad_variance = float(np.var(grad_norms[:min(10, len(grad_norms))]))
    
    return {
        "history": history,
        "steps_to_target": steps_to_target,
        "circuit_evals_to_target": circuit_evals_to_target,
        "final_val_psnr": final_psnr,
        "initial_grad_variance": initial_grad_variance,
        "mean_postselection_prob": final_p_succ,
        "wall_clock_sec": wall_clock,
        "total_circuit_evals": circuit_evals
    }
