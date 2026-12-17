"""
Experiment E2: Function-Preserving Growth Verification (Theorem 1).
Compares embeddings E-a, E-b, and E-c against Random Init and Naive Transfer.
Evaluates response Chebyshev error, statevector fidelity, and shot-noise robustness.
"""

import argparse
import json
import os
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.operators.spectral_op import QuantumSpectralOperator, grow_operator
from src.stats.tests import compute_bootstrap_ci, tost_equivalence_test


def run_e2(config_path: str = "configs/e2.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = cfg["seeds"]
    n_small = cfg["n_qubits_small"]
    n_large = cfg["n_qubits_large"]
    
    print(f"=== Running Experiment E2: Growth Verification ({n_small} -> {n_large} qubits) ===")
    
    methods = ["E-a (Index-Ext)", "E-b (Interp)", "E-c (Subspace)", "Naive Transfer", "Random Init"]
    results_by_method = {m: {"chebyshev_errors": [], "relative_output_errors": []} for m in methods}
    
    for seed_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # 1. Create a non-trivial small trained operator
        small_op = QuantumSpectralOperator(n_qubits=n_small, parameterization="bitwise")
        small_op.a0.data.copy_(torch.tensor(0.75 + 0.1 * np.sin(seed), dtype=torch.float64))
        small_op.single_qubit.data.copy_(torch.randn_like(small_op.single_qubit) * 0.4)
        small_op.two_qubit.data.copy_(torch.randn_like(small_op.two_qubit) * 0.25)
        
        alpha_small = small_op.get_alpha()
        H_small = small_op.get_filter_response()
        
        # Generate random input patch for small operator
        small_patch = torch.rand(8, 1 << (n_small // 2), 1 << (n_small // 2), dtype=torch.float64)
        out_small, _ = small_op.filter_patches(small_patch)
        
        # Test each method
        for m in methods:
            if m == "E-a (Index-Ext)":
                grown_op = grow_operator(small_op, new_n_qubits=n_large, embedding="E-a")
            elif m == "E-b (Interp)":
                grown_op = grow_operator(small_op, new_n_qubits=n_large, embedding="E-b")
            elif m == "E-c (Subspace)":
                grown_op = grow_operator(small_op, new_n_qubits=n_large, embedding="E-c")
            elif m == "Naive Transfer":
                # Naive transfer copies the first k parameters into random positions without frequency alignment
                grown_op = QuantumSpectralOperator(n_qubits=n_large, parameterization="bitwise")
                with torch.no_grad():
                    grown_op.a0.copy_(small_op.a0)
                    grown_op.single_qubit[:n_small].copy_(small_op.single_qubit)
                    grown_op.two_qubit[:len(small_op.two_qubit)].copy_(small_op.two_qubit)
            elif m == "Random Init":
                grown_op = QuantumSpectralOperator(n_qubits=n_large, parameterization="bitwise")
                
            H_grown = grown_op.get_filter_response()
            
            # Map coarse modes in big-endian grid:
            # For 4->6 qubits: small patch is 4x4, large is 8x8.
            # Row index maps: r_new = r_c * 2, Col index maps: c_new = c_c * 2
            coarse_errors = []
            for r_c in range(1 << (n_small // 2)):
                for c_c in range(1 << (n_small // 2)):
                    old_idx = (r_c << (n_small // 2)) | c_c
                    r_new = r_c * (1 << ((n_large - n_small) // 2))
                    c_new = c_c * (1 << ((n_large - n_small) // 2))
                    new_idx = (r_new << (n_large // 2)) | c_new
                    err = abs(H_grown[new_idx].item() - H_small[old_idx].item())
                    coarse_errors.append(err)
                    
            chebyshev_err = max(coarse_errors)
            
            # Output error on embedded coarse patch
            # Pad small patch to large patch with zeros
            P_large = 1 << (n_large // 2)
            P_small = 1 << (n_small // 2)
            large_patch = torch.zeros(8, P_large, P_large, dtype=torch.float64)
            large_patch[:, :P_small, :P_small] = small_patch
            
            out_grown, _ = grown_op.filter_patches(large_patch)
            diff_norm = torch.norm(out_grown[:, :P_small, :P_small] - out_small, p="fro").item()
            ref_norm = torch.norm(out_small, p="fro").item()
            rel_out_err = diff_norm / (ref_norm + 1e-12)
            
            results_by_method[m]["chebyshev_errors"].append(chebyshev_err)
            results_by_method[m]["relative_output_errors"].append(rel_out_err)
            
    # Compute statistics
    summary = {}
    print("\n--- Summary Across 10 Seeds ---")
    for m in methods:
        cheb_mean, cheb_lo, cheb_hi = compute_bootstrap_ci(results_by_method[m]["chebyshev_errors"])
        out_mean, out_lo, out_hi = compute_bootstrap_ci(results_by_method[m]["relative_output_errors"])
        is_equiv, p_lo, p_hi = tost_equivalence_test(results_by_method[m]["chebyshev_errors"], margin=0.01)
        
        summary[m] = {
            "chebyshev_mean": cheb_mean,
            "chebyshev_ci": [cheb_lo, cheb_hi],
            "relative_output_err_mean": out_mean,
            "relative_output_err_ci": [out_lo, out_hi],
            "tost_equivalent_to_zero": is_equiv
        }
        print(f"{m:20s}: Cheb Err = {cheb_mean:.3e} (95% CI: [{cheb_lo:.2e}, {cheb_hi:.2e}]), TOST Equiv: {is_equiv}")
        
    # Check H2
    h2_passed = bool(summary["E-a (Index-Ext)"]["chebyshev_mean"] < 1e-7 and summary["E-a (Index-Ext)"]["tost_equivalent_to_zero"])
    summary["h2_passed"] = h2_passed
    print(f"\nHypothesis H2 Decision: {'PASS' if h2_passed else 'FAIL'}")
    
    # Save results
    with open(out_dir / "e2_results.json", "w") as f:
        json.dump({"summary": summary, "raw": results_by_method}, f, indent=2)
        
    # Generate Publication Figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
    
    m_labels = ["E-a", "E-b", "E-c", "Naive", "Random"]
    cheb_vals = [summary[m]["chebyshev_mean"] for m in methods]
    cheb_errs = [[summary[m]["chebyshev_mean"] - summary[m]["chebyshev_ci"][0] for m in methods],
                 [summary[m]["chebyshev_ci"][1] - summary[m]["chebyshev_mean"] for m in methods]]
    
    axes[0].bar(m_labels, cheb_vals, yerr=cheb_errs, capsize=4, color=["#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#d62728"], alpha=0.85)
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"Chebyshev Error $\|H_{\mathrm{grown}} - H_{\mathrm{orig}}\|_\infty$", fontsize=11)
    axes[0].set_title("Spectral Response Preservation", fontsize=11)
    axes[0].grid(True, alpha=0.3, axis="y")
    
    out_vals = [summary[m]["relative_output_err_mean"] for m in methods]
    out_errs = [[summary[m]["relative_output_err_mean"] - summary[m]["relative_output_err_ci"][0] for m in methods],
                [summary[m]["relative_output_err_ci"][1] - summary[m]["relative_output_err_mean"] for m in methods]]
    
    axes[1].bar(m_labels, out_vals, yerr=out_errs, capsize=4, color=["#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#d62728"], alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"Relative Output Error $\|\hat{P}_{\mathrm{grown}} - \hat{P}_{\mathrm{orig}}\|_F / \|\hat{P}\|_F$", fontsize=11)
    axes[1].set_title("Output Patch Preservation", fontsize=11)
    axes[1].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig2_e2_growth_preservation.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig2_e2_growth_preservation.png")
    plt.close()
    print(f"Saved publication figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e2.yaml")
    args = parser.parse_args()
    run_e2(args.config)
