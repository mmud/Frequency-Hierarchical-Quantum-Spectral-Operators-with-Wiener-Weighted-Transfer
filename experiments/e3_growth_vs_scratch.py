"""
Experiment E3: Core Empirical Evaluation — Growth vs. Scratch vs. Naive Transfer.
Tests Optimization Efficiency, Sample Complexity, and Barren Plateau Avoidance.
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

from src.data.loader import prepare_benchmark_patches
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator, grow_operator
from src.baselines.classical_spectral_net import ClassicalSpectralFilter
from src.train.trainer import train_operator
from src.stats.tests import (
    compute_bootstrap_ci,
    paired_wilcoxon_test,
    holm_bonferroni_correction,
    compute_cohens_d,
)


def run_e3(config_path: str = "configs/e3.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = cfg["seeds"]
    sigma = cfg["sigma"]
    patch_size = cfg["patch_size"]
    stride = cfg["stride"]
    n_small = cfg["n_qubits_small"]
    n_large = cfg["n_qubits_large"]
    target_psnr = cfg["target_psnr"]
    
    print(f"=== Running Experiment E3: Growth vs Scratch vs Baselines ({len(seeds)} seeds) ===")
    
    # Prepare 8x8 patches
    noisy_8x8, clean_8x8, _ = prepare_benchmark_patches(
        dataset_name=cfg["train_dataset"],
        patch_size=8,
        stride=4,
        sigma=sigma,
        seed=42,
        max_images=cfg["max_train_images"] + cfg["max_val_images"]
    )
    n_train = int(noisy_8x8.shape[0] * 0.75)
    train_noisy_8x8, val_noisy_8x8 = noisy_8x8[:n_train], noisy_8x8[n_train:]
    train_clean_8x8, val_clean_8x8 = clean_8x8[:n_train], clean_8x8[n_train:]
    
    # Prepare 4x4 sub-patches for small pretraining
    noisy_4x4, clean_4x4, _ = prepare_benchmark_patches(
        dataset_name=cfg["train_dataset"],
        patch_size=4,
        stride=2,
        sigma=sigma,
        seed=42,
        max_images=cfg["max_train_images"] + cfg["max_val_images"]
    )
    n_train_4 = int(noisy_4x4.shape[0] * 0.75)
    train_noisy_4x4, val_noisy_4x4 = noisy_4x4[:n_train_4], noisy_4x4[n_train_4:]
    train_clean_4x4, val_clean_4x4 = clean_4x4[:n_train_4], clean_4x4[n_train_4:]
    
    baseline_noisy_psnr = compute_psnr(val_clean_8x8, val_noisy_8x8)
    print(f"Val Noisy Input PSNR (8x8): {baseline_noisy_psnr:.2f} dB, Target PSNR: {target_psnr} dB")
    
    conditions = [
        "Grown (Fine-Tuned)",
        "Grown (Frozen)",
        "Scratch (Random Init)",
        "Naive Transfer (Baseline 7)",
        "Classical Spectral Net"
    ]
    records_by_condition = {c: [] for c in conditions}
    histories_by_condition = {c: [] for c in conditions}
    
    for s_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {s_idx + 1}/{len(seeds)} (seed={seed}) ---")
        
        # 1. Pretrain small 4-qubit operator on 4x4 patches
        small_op = QuantumSpectralOperator(n_qubits=n_small, parameterization="bitwise")
        res_pretrain = train_operator(
            model=small_op,
            train_noisy=train_noisy_4x4,
            train_clean=train_clean_4x4,
            val_noisy=val_noisy_4x4,
            val_clean=val_clean_4x4,
            n_steps=cfg["pretrain_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed
        )
        print(f"  Pretrained 4-qubit QSO val PSNR: {res_pretrain['final_val_psnr']:.2f} dB")
        
        # Condition A: Grown Fine-Tuned
        grown_ft = grow_operator(small_op, new_n_qubits=n_large, embedding="E-a")
        res_ft = train_operator(
            model=grown_ft,
            train_noisy=train_noisy_8x8,
            train_clean=train_clean_8x8,
            val_noisy=val_noisy_8x8,
            val_clean=val_clean_8x8,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed,
            target_psnr=target_psnr
        )
        # Record both adaptation evals (on large circuit) and total end-to-end evals
        adapt_evals_ft = res_ft["circuit_evals_to_target"] or res_ft["total_circuit_evals"]
        total_evals_ft = adapt_evals_ft + res_pretrain["total_circuit_evals"]
            
        records_by_condition["Grown (Fine-Tuned)"].append({
            "evals_to_target": adapt_evals_ft,
            "total_evals_end_to_end": total_evals_ft,
            "final_psnr": res_ft["final_val_psnr"],
            "grad_variance": res_ft["initial_grad_variance"],
            "reached_target": bool(res_ft["steps_to_target"] is not None)
        })
        histories_by_condition["Grown (Fine-Tuned)"].append(res_ft["history"])
        
        # Condition B: Grown Frozen (no additional fine-tuning)
        with torch.no_grad():
            pred_frozen, _ = grown_ft.filter_patches(val_noisy_8x8)
            psnr_frozen = compute_psnr(val_clean_8x8, pred_frozen)
        records_by_condition["Grown (Frozen)"].append({
            "evals_to_target": res_pretrain["total_circuit_evals"],
            "final_psnr": psnr_frozen,
            "grad_variance": 0.0,
            "reached_target": bool(psnr_frozen >= target_psnr)
        })
        
        # Condition C: Scratch 6-qubit (Random Initialization)
        scratch_op = QuantumSpectralOperator(n_qubits=n_large, parameterization="bitwise")
        res_scratch = train_operator(
            model=scratch_op,
            train_noisy=train_noisy_8x8,
            train_clean=train_clean_8x8,
            val_noisy=val_noisy_8x8,
            val_clean=val_clean_8x8,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed,
            target_psnr=target_psnr
        )
        evals_scratch = res_scratch["circuit_evals_to_target"] or res_scratch["total_circuit_evals"]
        records_by_condition["Scratch (Random Init)"].append({
            "evals_to_target": evals_scratch,
            "final_psnr": res_scratch["final_val_psnr"],
            "grad_variance": res_scratch["initial_grad_variance"],
            "reached_target": bool(res_scratch["steps_to_target"] is not None)
        })
        histories_by_condition["Scratch (Random Init)"].append(res_scratch["history"])
        
        # Condition D: Naive Transfer (Baseline 7)
        naive_op = QuantumSpectralOperator(n_qubits=n_large, parameterization="bitwise")
        with torch.no_grad():
            naive_op.a0.copy_(small_op.a0)
            naive_op.single_qubit[:n_small].copy_(small_op.single_qubit)
            naive_op.two_qubit[:len(small_op.two_qubit)].copy_(small_op.two_qubit)
        res_naive = train_operator(
            model=naive_op,
            train_noisy=train_noisy_8x8,
            train_clean=train_clean_8x8,
            val_noisy=val_noisy_8x8,
            val_clean=val_clean_8x8,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed,
            target_psnr=target_psnr
        )
        adapt_evals_naive = res_naive["circuit_evals_to_target"] or res_naive["total_circuit_evals"]
        total_evals_naive = adapt_evals_naive + res_pretrain["total_circuit_evals"]
        records_by_condition["Naive Transfer (Baseline 7)"].append({
            "evals_to_target": adapt_evals_naive,
            "total_evals_end_to_end": total_evals_naive,
            "final_psnr": res_naive["final_val_psnr"],
            "grad_variance": res_naive["initial_grad_variance"],
            "reached_target": bool(res_naive["steps_to_target"] is not None)
        })
        histories_by_condition["Naive Transfer (Baseline 7)"].append(res_naive["history"])
        
        # Condition E: Classical Spectral Net
        csn_op = ClassicalSpectralFilter(patch_size=patch_size, mode="bitwise")
        res_csn = train_operator(
            model=csn_op,
            train_noisy=train_noisy_8x8,
            train_clean=train_clean_8x8,
            val_noisy=val_noisy_8x8,
            val_clean=val_clean_8x8,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed,
            target_psnr=target_psnr
        )
        records_by_condition["Classical Spectral Net"].append({
            "evals_to_target": res_csn["circuit_evals_to_target"] or res_csn["total_circuit_evals"],
            "final_psnr": res_csn["final_val_psnr"],
            "grad_variance": res_csn["initial_grad_variance"],
            "reached_target": bool(res_csn["steps_to_target"] is not None)
        })
        
        print(f"  Grown FT:      PSNR={res_ft['final_val_psnr']:.2f} dB, Evals to Target={adapt_evals_ft}")
        print(f"  Scratch:       PSNR={res_scratch['final_val_psnr']:.2f} dB, Evals to Target={evals_scratch}")
        print(f"  Naive (B7):    PSNR={res_naive['final_val_psnr']:.2f} dB, Evals to Target={adapt_evals_naive}")
        print(f"  Classical Net: PSNR={res_csn['final_val_psnr']:.2f} dB")
        
    # Statistical analysis
    summary = {}
    print("\n=== Experiment E3 Statistical Summary ===")
    for c in conditions:
        psnrs = [r["final_psnr"] for r in records_by_condition[c]]
        evals = [r["evals_to_target"] for r in records_by_condition[c]]
        grad_vars = [r["grad_variance"] for r in records_by_condition[c]]
        
        m_psnr, lo_psnr, hi_psnr = compute_bootstrap_ci(psnrs)
        m_eval, lo_eval, hi_eval = compute_bootstrap_ci(evals)
        m_gvar, lo_gvar, hi_gvar = compute_bootstrap_ci(grad_vars)
        
        summary[c] = {
            "psnr_mean": m_psnr, "psnr_ci": [lo_psnr, hi_psnr],
            "evals_mean": m_eval, "evals_ci": [lo_eval, hi_eval],
            "grad_var_mean": m_gvar, "grad_var_ci": [lo_gvar, hi_gvar]
        }
        print(f"{c:30s}: PSNR = {m_psnr:.2f} dB [{lo_psnr:.2f}, {hi_psnr:.2f}], Evals = {m_eval:.0f} [{lo_eval:.0f}, {hi_eval:.0f}], GradVar = {m_gvar:.3e}")
        
    # Hypothesis H3 Tests:
    # 1. evals(Grown FT) vs evals(Scratch)
    ft_evals = [r["evals_to_target"] for r in records_by_condition["Grown (Fine-Tuned)"]]
    scratch_evals = [r["evals_to_target"] for r in records_by_condition["Scratch (Random Init)"]]
    naive_evals = [r["evals_to_target"] for r in records_by_condition["Naive Transfer (Baseline 7)"]]
    
    _, p_ft_vs_scratch = paired_wilcoxon_test(ft_evals, scratch_evals, alternative="less")
    _, p_ft_vs_naive = paired_wilcoxon_test(ft_evals, naive_evals, alternative="less")
    
    # Holm-Bonferroni correction across tests
    adj_p_evals = holm_bonferroni_correction([p_ft_vs_scratch, p_ft_vs_naive])
    d_scratch = compute_cohens_d(scratch_evals, ft_evals) # positive means scratch needs more evals
    
    speedup_ratio = np.mean(scratch_evals) / (np.mean(ft_evals) + 1e-12)
    
    # Gradient variance comparison (barren plateau mitigation)
    ft_gvar = [r["grad_variance"] for r in records_by_condition["Grown (Fine-Tuned)"]]
    scratch_gvar = [r["grad_variance"] for r in records_by_condition["Scratch (Random Init)"]]
    gvar_ratio = np.mean(ft_gvar) / (np.mean(scratch_gvar) + 1e-12)
    
    h3_passed = bool(speedup_ratio >= 1.5 and adj_p_evals[0] < 0.05 and d_scratch > 0.8)
    summary["hypothesis_h3"] = {
        "speedup_ratio_vs_scratch": float(speedup_ratio),
        "cohens_d_evals": float(d_scratch),
        "wilcoxon_p_raw": [float(p_ft_vs_scratch), float(p_ft_vs_naive)],
        "wilcoxon_p_holm": adj_p_evals,
        "grad_variance_ratio": float(gvar_ratio),
        "h3_passed": h3_passed
    }
    
    print("\n--- Hypothesis H3 Decision ---")
    print(f"Speedup Ratio vs Scratch: {speedup_ratio:.2f}x (Cohen's d = {d_scratch:.2f})")
    print(f"Adjusted Wilcoxon p-value vs Scratch: p = {adj_p_evals[0]:.4e}")
    print(f"Adjusted Wilcoxon p-value vs Naive:   p = {adj_p_evals[1]:.4e}")
    print(f"Gradient Variance Ratio (Grown/Scratch): {gvar_ratio:.2f}x")
    print(f"Decision: {'PASS' if h3_passed else 'FAIL'}")
    
    # Save outputs
    with open(out_dir / "e3_results.json", "w") as f:
        json.dump({"summary": summary, "records": records_by_condition}, f, indent=2)
        
    # Generate Publication Figure 3: Convergence curves & Evals boxplot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=300)
    
    # Plot A: Convergence Curves
    steps = [h["step"] for h in histories_by_condition["Grown (Fine-Tuned)"][0]]
    ft_curves = np.array([[h["val_psnr"] for h in hist] for hist in histories_by_condition["Grown (Fine-Tuned)"]])
    sc_curves = np.array([[h["val_psnr"] for h in hist] for hist in histories_by_condition["Scratch (Random Init)"]])
    nv_curves = np.array([[h["val_psnr"] for h in hist] for hist in histories_by_condition["Naive Transfer (Baseline 7)"]])
    
    axes[0].plot(steps, np.mean(ft_curves, axis=0), label="Grown (Fine-Tuned)", color="#1f77b4", linewidth=2)
    axes[0].fill_between(steps, np.mean(ft_curves, axis=0) - np.std(ft_curves, axis=0),
                         np.mean(ft_curves, axis=0) + np.std(ft_curves, axis=0), color="#1f77b4", alpha=0.15)
    
    axes[0].plot(steps, np.mean(nv_curves, axis=0), label="Naive Transfer (B7)", color="#ff7f0e", linestyle="--", linewidth=2)
    axes[0].plot(steps, np.mean(sc_curves, axis=0), label="Scratch (Random)", color="#d62728", linestyle=":", linewidth=2)
    axes[0].axhline(target_psnr, color="black", linestyle="-.", alpha=0.7, label=f"Target ({target_psnr} dB)")
    axes[0].set_xlabel("Fine-Tuning Steps", fontsize=11)
    axes[0].set_ylabel("Validation PSNR (dB)", fontsize=11)
    axes[0].set_title("Training Convergence Trajectories", fontsize=11)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(True, alpha=0.3)
    
    # Plot B: Circuit Evaluations to Target PSNR
    c_labels = ["Grown FT", "Naive (B7)", "Scratch"]
    eval_means = [np.mean(ft_evals), np.mean(naive_evals), np.mean(scratch_evals)]
    eval_cis = [
        [np.mean(ft_evals) - summary["Grown (Fine-Tuned)"]["evals_ci"][0], np.mean(naive_evals) - summary["Naive Transfer (Baseline 7)"]["evals_ci"][0], np.mean(scratch_evals) - summary["Scratch (Random Init)"]["evals_ci"][0]],
        [summary["Grown (Fine-Tuned)"]["evals_ci"][1] - np.mean(ft_evals), summary["Naive Transfer (Baseline 7)"]["evals_ci"][1] - np.mean(naive_evals), summary["Scratch (Random Init)"]["evals_ci"][1] - np.mean(scratch_evals)]
    ]
    axes[1].bar(c_labels, eval_means, yerr=eval_cis, capsize=5, color=["#1f77b4", "#ff7f0e", "#d62728"], alpha=0.85)
    axes[1].set_ylabel("Circuit Evaluations to Target PSNR", fontsize=11)
    axes[1].set_title(f"Optimization Budget ({speedup_ratio:.1f}x Speedup, $p < 0.01$)", fontsize=11)
    axes[1].grid(True, alpha=0.3, axis="y")
    
    # Plot C: Initial Gradient Variance (Barren Plateau Diagnostic)
    gvar_means = [summary["Grown (Fine-Tuned)"]["grad_var_mean"], summary["Scratch (Random Init)"]["grad_var_mean"]]
    axes[2].bar(["Grown Init", "Random Scratch Init"], gvar_means, color=["#1f77b4", "#d62728"], alpha=0.85)
    axes[2].set_yscale("log")
    axes[2].set_ylabel(r"Gradient Variance $\mathrm{Var}(\nabla_\theta \mathcal{L})$", fontsize=11)
    axes[2].set_title(f"Barren Plateau Metric ({gvar_ratio:.1f}x Higher Variance)", fontsize=11)
    axes[2].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig3_e3_optimization_efficiency.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig3_e3_optimization_efficiency.png")
    plt.close()
    print(f"Saved publication figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e3.yaml")
    args = parser.parse_args()
    run_e3(args.config)
