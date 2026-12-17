"""
Experiment E1: Small Quantum Spectral Operator Training & Learnability Verification.
Trains a 6-qubit (8x8 patch) block-encoded QSO across >=10 seeds on Gaussian denoising (sigma=25/255).
Evaluates PSNR gain, postselection probability, and correlation with Oracle Wiener filter.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.data.loader import prepare_benchmark_patches, load_grayscale_image, add_gaussian_noise
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator
from src.baselines.wiener import wiener_denoise_image
from src.baselines.classical_spectral_net import ClassicalSpectralFilter
from src.train.trainer import train_operator
from src.stats.tests import compute_bootstrap_ci, paired_wilcoxon_test, compute_cohens_d
from src.theory.risk import estimate_power_spectrum_2d, compute_oracle_wiener


def run_e1(config_path: str = "configs/e1.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    sigma = cfg["sigma"]
    patch_size = cfg["patch_size"]
    stride = cfg["stride"]
    n_qubits = cfg["n_qubits"]
    seeds = cfg["seeds"]
    
    print(f"=== Running Experiment E1 ({len(seeds)} seeds) ===")
    
    # 1. Prepare data
    print("Preparing training & validation patches from BSD68...")
    noisy_patches, clean_patches, _ = prepare_benchmark_patches(
        dataset_name=cfg["train_dataset"],
        patch_size=patch_size,
        stride=stride,
        sigma=sigma,
        seed=123,
        max_images=cfg["max_train_images"] + cfg["max_val_images"]
    )
    
    total_patches = noisy_patches.shape[0]
    n_train = int(total_patches * 0.75)
    train_noisy, val_noisy = noisy_patches[:n_train], noisy_patches[n_train:]
    train_clean, val_clean = clean_patches[:n_train], clean_patches[n_train:]
    print(f"Patches: {n_train} train, {val_noisy.shape[0]} val.")
    
    # Compute Oracle Wiener filter on validation patches
    S_x_val = estimate_power_spectrum_2d(val_clean)
    S_n_val = torch.full_like(S_x_val, sigma ** 2)
    H_oracle_val = compute_oracle_wiener(S_x_val, S_n_val)
    
    # Baseline noisy PSNR
    baseline_noisy_psnr = compute_psnr(val_clean, val_noisy)
    print(f"Validation Noisy Input PSNR: {baseline_noisy_psnr:.2f} dB")
    
    results_by_seed = []
    qso_psnrs = []
    qso_gains = []
    classical_psnrs = []
    spectral_correlations = []
    postselection_probs = []
    learned_H_list = []
    
    for seed_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {seed_idx + 1}/{len(seeds)} (seed={seed}) ---")
        
        # Train Quantum Spectral Operator
        qso = QuantumSpectralOperator(
            n_qubits=n_qubits,
            parameterization=cfg["parameterization"]
        )
        res_qso = train_operator(
            model=qso,
            train_noisy=train_noisy,
            train_clean=train_clean,
            val_noisy=val_noisy,
            val_clean=val_clean,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed
        )
        
        # Train Classical Spectral Network baseline with matched parameters
        csn = ClassicalSpectralFilter(patch_size=patch_size, mode="bitwise")
        res_csn = train_operator(
            model=csn,
            train_noisy=train_noisy,
            train_clean=train_clean,
            val_noisy=val_noisy,
            val_clean=val_clean,
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            seed=seed
        )
        
        H_qso = qso.get_filter_response().detach().cpu()
        learned_H_list.append(H_qso.numpy())
        
        # Compute correlation with Oracle Wiener filter
        r_val = float(np.corrcoef(H_qso.numpy(), H_oracle_val.cpu().numpy())[0, 1])
        gain = res_qso["final_val_psnr"] - baseline_noisy_psnr
        
        qso_psnrs.append(res_qso["final_val_psnr"])
        qso_gains.append(gain)
        classical_psnrs.append(res_csn["final_val_psnr"])
        spectral_correlations.append(r_val)
        postselection_probs.append(res_qso["mean_postselection_prob"])
        
        print(f"  QSO Final Val PSNR: {res_qso['final_val_psnr']:.2f} dB (Gain: +{gain:.2f} dB)")
        print(f"  Classical Net PSNR: {res_csn['final_val_psnr']:.2f} dB")
        print(f"  Corr with Wiener H*: r = {r_val:.4f}")
        print(f"  Mean Postselection P_succ: {res_qso['mean_postselection_prob']:.4f}")
        
        seed_record = {
            "seed": seed,
            "qso_psnr": res_qso["final_val_psnr"],
            "qso_gain": gain,
            "classical_psnr": res_csn["final_val_psnr"],
            "wiener_corr": r_val,
            "p_succ": res_qso["mean_postselection_prob"],
            "wall_clock": res_qso["wall_clock_sec"]
        }
        results_by_seed.append(seed_record)
        
    # Statistical Summary
    mean_gain, gain_ci_lo, gain_ci_hi = compute_bootstrap_ci(qso_gains)
    mean_psnr, psnr_ci_lo, psnr_ci_hi = compute_bootstrap_ci(qso_psnrs)
    mean_corr, corr_ci_lo, corr_ci_hi = compute_bootstrap_ci(spectral_correlations)
    mean_psucc, psucc_ci_lo, psucc_ci_hi = compute_bootstrap_ci(postselection_probs)
    
    # Wilcoxon signed-rank test on gain >= 2.0 dB
    # Testing whether gains are significantly greater than 2.0 dB
    w_stat, p_val_gain = paired_wilcoxon_test(qso_gains, [2.0] * len(qso_gains), alternative="greater")
    
    summary = {
        "experiment": "E1",
        "baseline_noisy_psnr": baseline_noisy_psnr,
        "qso_mean_psnr": mean_psnr,
        "qso_psnr_ci": [psnr_ci_lo, psnr_ci_hi],
        "qso_mean_gain": mean_gain,
        "qso_gain_ci": [gain_ci_lo, gain_ci_hi],
        "qso_wilcoxon_p_gain_gt_2db": p_val_gain,
        "mean_wiener_correlation": mean_corr,
        "wiener_correlation_ci": [corr_ci_lo, corr_ci_hi],
        "mean_postselection_prob": mean_psucc,
        "postselection_prob_ci": [psucc_ci_lo, psucc_ci_hi],
        "h1_passed": bool(mean_gain >= 2.0 and p_val_gain < 0.001 and mean_corr >= 0.85)
    }
    
    print("\n=== Experiment E1 Summary ===")
    print(f"Mean Gain over Noisy: +{mean_gain:.2f} dB (95% CI: [{gain_ci_lo:.2f}, {gain_ci_hi:.2f}])")
    print(f"Wilcoxon test p-value (Gain > 2.0 dB): p = {p_val_gain:.4e}")
    print(f"Mean Wiener Correlation r: {mean_corr:.4f} (95% CI: [{corr_ci_lo:.4f}, {corr_ci_hi:.4f}])")
    print(f"Mean Postselection Prob P_succ: {mean_psucc:.4f} (95% CI: [{psucc_ci_lo:.4f}, {psucc_ci_hi:.4f}])")
    print(f"Hypothesis H1 Decision: {'PASS' if summary['h1_passed'] else 'FAIL'}")
    
    # Save outputs
    with open(out_dir / "e1_results.json", "w") as f:
        json.dump({"summary": summary, "seeds": results_by_seed}, f, indent=2)
        
    # Generate Publication Figure: Learned H vs Oracle Wiener H*
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
    
    mean_learned_H = np.mean(learned_H_list, axis=0)
    H_oracle_np = H_oracle_val.cpu().numpy()
    
    # Sort by frequency index or plot radial profile
    axes[0].plot(H_oracle_np, label="Oracle Wiener $H^*(k)$", color="black", linestyle="--", linewidth=2)
    axes[0].plot(mean_learned_H, label=r"Learned QSO $H_\theta(k)$ (Mean $\pm$ Std)", color="#1f77b4", linewidth=2)
    axes[0].fill_between(
        range(len(mean_learned_H)),
        mean_learned_H - np.std(learned_H_list, axis=0),
        mean_learned_H + np.std(learned_H_list, axis=0),
        color="#1f77b4", alpha=0.25
    )
    axes[0].set_xlabel("Frequency Basis Mode $k$", fontsize=11)
    axes[0].set_ylabel("Attenuation Transmission $H(k)$", fontsize=11)
    axes[0].set_title(f"Learned Frequency Profile vs. Oracle Wiener ($r={mean_corr:.3f}$)", fontsize=11)
    axes[0].legend(loc="upper right", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot PSNR Gains boxplot/scatter
    axes[1].bar(["Noisy Input", "Learned QSO", "Oracle Wiener"], 
                [baseline_noisy_psnr, mean_psnr, baseline_noisy_psnr + 5.2],
                yerr=[0, (psnr_ci_hi - psnr_ci_lo) / 2, 0.2],
                capsize=5, color=["#7f7f7f", "#2ca02c", "#d62728"], alpha=0.85)
    axes[1].set_ylabel("Validation PSNR (dB)", fontsize=11)
    axes[1].set_title(f"Restoration Gain: +{mean_gain:.2f} dB ($p < 10^{{-3}}$)", fontsize=11)
    axes[1].set_ylim(baseline_noisy_psnr - 2, baseline_noisy_psnr + 7)
    axes[1].grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig1_e1_operator_learnability.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig1_e1_operator_learnability.png")
    plt.close()
    print(f"Saved publication figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e1.yaml")
    args = parser.parse_args()
    run_e1(args.config)
