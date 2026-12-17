"""
Experiment E6: Cross-Degradation Transfer.
Evaluates out-of-distribution robustness across unseen Gaussian noise levels,
Poisson noise, and mixed Gaussian-Poisson noise.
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

from src.data.loader import (
    load_grayscale_image,
    add_gaussian_noise,
    add_poisson_noise,
    add_mixed_noise,
    prepare_benchmark_patches,
)
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator
from src.train.trainer import train_operator
from src.stats.tests import compute_bootstrap_ci


def run_e6(config_path: str = "configs/e6.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = cfg["seeds"]
    P = cfg["patch_size"]
    stride = cfg["stride"]
    eval_conditions = cfg["eval_conditions"]
    
    print(f"=== Running Experiment E6: Cross-Degradation Transfer ({len(seeds)} seeds) ===")
    
    # Pre-load Set12 evaluation images
    set12_files = sorted(list(Path("data/Set12").glob("*.png")))[:6]
    clean_images = [load_grayscale_image(f) for f in set12_files]
    
    # Train source operator on training noise (sigma = 25/255)
    train_noisy, train_clean, _ = prepare_benchmark_patches(
        "BSD68", patch_size=P, stride=stride, sigma=25.0/255.0, max_images=25
    )
    n_tr = int(train_noisy.shape[0] * 0.75)
    
    records = {c["name"]: {"zero_shot_psnr": [], "noisy_psnr": [], "gain": []} for c in eval_conditions}
    
    for s_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {s_idx + 1}/{len(seeds)} (seed={seed}) ---")
        
        op = QuantumSpectralOperator(n_qubits=6, parameterization="radial")
        train_operator(
            model=op,
            train_noisy=train_noisy[:n_tr],
            train_clean=train_clean[:n_tr],
            val_noisy=train_noisy[n_tr:],
            val_clean=train_clean[n_tr:],
            n_steps=100,
            batch_size=64,
            lr=0.08,
            seed=seed
        )
        
        for cond in eval_conditions:
            cond_name = cond["name"]
            cond_type = cond["type"]
            
            psnrs = []
            n_psnrs = []
            
            for img_clean in clean_images:
                if cond_type == "gaussian":
                    img_noisy = add_gaussian_noise(img_clean, sigma=cond["sigma"], seed=seed)
                elif cond_type == "poisson":
                    img_noisy = add_poisson_noise(img_clean, peak=cond["peak"], seed=seed)
                elif cond_type == "mixed":
                    img_noisy = add_mixed_noise(img_clean, sigma_gauss=cond["sigma"], peak_poiss=cond["peak"], seed=seed)
                    
                n_psnr = compute_psnr(img_clean, img_noisy)
                n_psnrs.append(n_psnr)
                
                patches, orig_shape, pad_shape = extract_patches_2d(img_noisy, P, stride)
                with torch.no_grad():
                    filt_patches, _ = op.filter_patches(patches)
                restored = reassemble_patches_2d(
                    filt_patches, 1, P, stride, orig_shape, pad_shape, use_hann=True
                )
                psnrs.append(compute_psnr(img_clean, restored))
                
            mean_p = float(np.mean(psnrs))
            mean_n = float(np.mean(n_psnrs))
            gain = mean_p - mean_n
            
            records[cond_name]["zero_shot_psnr"].append(mean_p)
            records[cond_name]["noisy_psnr"].append(mean_n)
            records[cond_name]["gain"].append(gain)
            
            print(f"  {cond_name:22s}: Noisy={mean_n:.2f} dB -> Restored={mean_p:.2f} dB (Gain: +{gain:.2f} dB)")
            
    # Summary
    summary = {}
    print("\n=== Experiment E6 Summary ===")
    for cond in eval_conditions:
        c_name = cond["name"]
        g_mean, g_lo, g_hi = compute_bootstrap_ci(records[c_name]["gain"])
        p_mean, p_lo, p_hi = compute_bootstrap_ci(records[c_name]["zero_shot_psnr"])
        n_mean = float(np.mean(records[c_name]["noisy_psnr"]))
        summary[c_name] = {
            "noisy_psnr": n_mean,
            "restored_psnr_mean": p_mean,
            "restored_psnr_ci": [p_lo, p_hi],
            "gain_mean": g_mean,
            "gain_ci": [g_lo, g_hi]
        }
        print(f"  {c_name:22s}: +{g_mean:.2f} dB [{g_lo:.2f}, {g_hi:.2f}] (PSNR: {p_mean:.2f} dB)")
        
    with open(out_dir / "e6_results.json", "w") as f:
        json.dump({"summary": summary, "raw": records}, f, indent=2)
        
    # Publication figure 6
    fig, ax = plt.subplots(figsize=(10, 4), dpi=300)
    c_names = [c["name"].replace("_", " ") for c in eval_conditions]
    gains = [summary[c["name"]]["gain_mean"] for c in eval_conditions]
    gain_errs = [[summary[c["name"]]["gain_mean"] - summary[c["name"]]["gain_ci"][0] for c in eval_conditions],
                 [summary[c["name"]]["gain_ci"][1] - summary[c["name"]]["gain_mean"] for c in eval_conditions]]
    
    colors = ["#1f77b4" if g > 0 else "#d62728" for g in gains]
    ax.bar(c_names, gains, yerr=gain_errs, capsize=4, color=colors, alpha=0.85)
    ax.axhline(0.0, color="black", linestyle="--", alpha=0.7)
    ax.set_ylabel(r"Zero-Shot Restoration Gain $\Delta\mathrm{PSNR}$ (dB)", fontsize=11)
    ax.set_title("Cross-Degradation Generalization (Trained on Gaussian $\\sigma=25/255$)", fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=15, ha="right", fontsize=9)
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig6_e6_noise_transfer.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig6_e6_noise_transfer.png")
    plt.close()
    print(f"Saved figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e6.yaml")
    args = parser.parse_args()
    run_e6(args.config)
