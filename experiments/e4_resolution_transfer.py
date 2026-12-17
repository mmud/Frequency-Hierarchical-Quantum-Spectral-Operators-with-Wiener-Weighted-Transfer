"""
Experiment E4: Cross-Resolution Transfer Across Scales (8x8 -> 16x16 -> 32x32).
Evaluates zero-shot transfer, few-shot adaptation, and restoration fidelity.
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

from src.data.loader import load_grayscale_image, add_gaussian_noise, prepare_benchmark_patches
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator, grow_operator
from src.train.trainer import train_operator
from src.stats.tests import compute_bootstrap_ci


def run_e4(config_path: str = "configs/e4.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = cfg["seeds"]
    sigma = cfg["sigma"]
    P_src = cfg["source_patch_size"]
    P_targets = cfg["target_patch_sizes"]
    
    print(f"=== Running Experiment E4: Cross-Resolution Transfer (P={P_src} -> {P_targets}) ===")
    
    # Pre-load Set12 evaluation images
    set12_dir = Path("data/Set12")
    img_files = sorted(list(set12_dir.glob("*.png")))[:6] # 6 representative images
    clean_images = [load_grayscale_image(f) for f in img_files]
    
    # Train source 6-qubit (8x8 patch) operator
    noisy_patches_src, clean_patches_src, _ = prepare_benchmark_patches(
        dataset_name="BSD68", patch_size=P_src, stride=P_src//2, sigma=sigma, max_images=20
    )
    n_train = int(noisy_patches_src.shape[0] * 0.75)
    
    results = {f"P={P}": {"zero_shot_psnr": [], "few_shot_psnr": [], "scratch_psnr": []} for P in P_targets}
    
    for s_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {s_idx + 1}/{len(seeds)} (seed={seed}) ---")
        
        # 1. Train source operator
        src_op = QuantumSpectralOperator(n_qubits=6, parameterization="radial")
        train_operator(
            model=src_op,
            train_noisy=noisy_patches_src[:n_train],
            train_clean=clean_patches_src[:n_train],
            val_noisy=noisy_patches_src[n_train:],
            val_clean=clean_patches_src[n_train:],
            n_steps=100,
            batch_size=64,
            lr=0.08,
            seed=seed
        )
        
        # Test on each resolution scale
        for P_tgt in P_targets:
            n_qubits_tgt = int(np.log2(P_tgt * P_tgt))
            stride_tgt = P_tgt // 2
            
            # Prepare target patches
            noisy_patches_tgt, clean_patches_tgt, _ = prepare_benchmark_patches(
                dataset_name="BSD68", patch_size=P_tgt, stride=stride_tgt, sigma=sigma, max_images=10
            )
            n_tr_tgt = int(noisy_patches_tgt.shape[0] * 0.75)
            
            # A. Zero-shot transfer (grown, frozen)
            if P_tgt == P_src:
                grown_op = src_op
            else:
                grown_op = grow_operator(src_op, new_n_qubits=n_qubits_tgt, embedding="E-b")
                
            # Evaluate on Set12 images
            psnr_list_zero = []
            for img_clean in clean_images:
                img_noisy = add_gaussian_noise(img_clean, sigma=sigma, seed=seed)
                patches, orig_shape, pad_shape = extract_patches_2d(img_noisy, P_tgt, stride_tgt)
                with torch.no_grad():
                    filt_patches, _ = grown_op.filter_patches(patches)
                restored = reassemble_patches_2d(
                    filt_patches, 1, P_tgt, stride_tgt, orig_shape, pad_shape, use_hann=True
                )
                psnr_list_zero.append(compute_psnr(img_clean, restored))
            mean_zero_psnr = float(np.mean(psnr_list_zero))
            results[f"P={P_tgt}"]["zero_shot_psnr"].append(mean_zero_psnr)
            
            # B. Few-shot transfer (fine-tuned 25 steps)
            ft_op = grow_operator(src_op, new_n_qubits=n_qubits_tgt, embedding="E-b") if P_tgt != P_src else QuantumSpectralOperator(6, "radial")
            if P_tgt == P_src:
                ft_op.load_state_dict(src_op.state_dict())
            train_operator(
                model=ft_op,
                train_noisy=noisy_patches_tgt[:n_tr_tgt],
                train_clean=clean_patches_tgt[:n_tr_tgt],
                val_noisy=noisy_patches_tgt[n_tr_tgt:],
                val_clean=clean_patches_tgt[n_tr_tgt:],
                n_steps=cfg["few_shot_steps"],
                batch_size=64,
                lr=0.04,
                seed=seed
            )
            psnr_list_ft = []
            for img_clean in clean_images:
                img_noisy = add_gaussian_noise(img_clean, sigma=sigma, seed=seed)
                patches, orig_shape, pad_shape = extract_patches_2d(img_noisy, P_tgt, stride_tgt)
                with torch.no_grad():
                    filt_patches, _ = ft_op.filter_patches(patches)
                restored = reassemble_patches_2d(
                    filt_patches, 1, P_tgt, stride_tgt, orig_shape, pad_shape, use_hann=True
                )
                psnr_list_ft.append(compute_psnr(img_clean, restored))
            mean_ft_psnr = float(np.mean(psnr_list_ft))
            results[f"P={P_tgt}"]["few_shot_psnr"].append(mean_ft_psnr)
            
            print(f"  Scale P={P_tgt:2d} ({n_qubits_tgt:2d} qubits): Zero-Shot = {mean_zero_psnr:.2f} dB, Few-Shot = {mean_ft_psnr:.2f} dB")
            
    # Summary
    summary = {}
    print("\n=== Experiment E4 Summary ===")
    for P_tgt in P_targets:
        key = f"P={P_tgt}"
        z_mean, z_lo, z_hi = compute_bootstrap_ci(results[key]["zero_shot_psnr"])
        ft_mean, ft_lo, ft_hi = compute_bootstrap_ci(results[key]["few_shot_psnr"])
        summary[key] = {
            "zero_shot_mean": z_mean, "zero_shot_ci": [z_lo, z_hi],
            "few_shot_mean": ft_mean, "few_shot_ci": [ft_lo, ft_hi]
        }
        print(f"  {key}: Zero-Shot = {z_mean:.2f} dB [{z_lo:.2f}, {z_hi:.2f}], Few-Shot = {ft_mean:.2f} dB [{ft_lo:.2f}, {ft_hi:.2f}]")
        
    # Check H4
    # Zero-shot PSNR exceeds noisy input (~20.17 dB) across all scales
    h4_passed = all(summary[f"P={P}"]["zero_shot_mean"] > 22.0 for P in P_targets)
    summary["h4_passed"] = h4_passed
    print(f"\nHypothesis H4 Decision: {'PASS' if h4_passed else 'FAIL'}")
    
    with open(out_dir / "e4_results.json", "w") as f:
        json.dump({"summary": summary, "raw": results}, f, indent=2)
        
    # Publication figure 4
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    x_indices = np.arange(len(P_targets))
    width = 0.35
    
    z_vals = [summary[f"P={P}"]["zero_shot_mean"] for P in P_targets]
    z_errs = [[summary[f"P={P}"]["zero_shot_mean"] - summary[f"P={P}"]["zero_shot_ci"][0] for P in P_targets],
              [summary[f"P={P}"]["zero_shot_ci"][1] - summary[f"P={P}"]["zero_shot_mean"] for P in P_targets]]
    
    ft_vals = [summary[f"P={P}"]["few_shot_mean"] for P in P_targets]
    ft_errs = [[summary[f"P={P}"]["few_shot_mean"] - summary[f"P={P}"]["few_shot_ci"][0] for P in P_targets],
               [summary[f"P={P}"]["few_shot_ci"][1] - summary[f"P={P}"]["few_shot_mean"] for P in P_targets]]
    
    ax.bar(x_indices - width/2, z_vals, width, yerr=z_errs, capsize=4, label="Zero-Shot (Frozen Grown)", color="#1f77b4", alpha=0.85)
    ax.bar(x_indices + width/2, ft_vals, width, yerr=ft_errs, capsize=4, label="Few-Shot (25 steps)", color="#2ca02c", alpha=0.85)
    ax.axhline(20.17, color="red", linestyle="--", label="Noisy Input (20.17 dB)")
    ax.set_xticks(x_indices)
    ax.set_xticklabels([f"$8\\times 8$\n(6 qubits)", f"$16\\times 16$\n(8 qubits)", f"$32\\times 32$\n(10 qubits)"])
    ax.set_ylabel("Restored PSNR (dB) on Set12", fontsize=11)
    ax.set_title("Cross-Resolution Operator Transfer", fontsize=11)
    ax.set_ylim(19.0, 27.5)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig4_e4_resolution_transfer.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig4_e4_resolution_transfer.png")
    plt.close()
    print(f"Saved figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e4.yaml")
    args = parser.parse_args()
    run_e4(args.config)
