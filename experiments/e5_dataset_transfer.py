"""
Experiment E5: Cross-Dataset and Cross-Domain Transfer.
Evaluates generalization from BSD68 to Set12, Kodak24, Smooth, and Textured domains.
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

from src.data.loader import load_grayscale_image, add_gaussian_noise, compute_high_frequency_ratio, prepare_benchmark_patches
from src.encoding.patching import extract_patches_2d, reassemble_patches_2d
from src.eval.metrics import compute_psnr, compute_ssim
from src.operators.spectral_op import QuantumSpectralOperator
from src.train.trainer import train_operator
from src.stats.tests import compute_bootstrap_ci


def run_e5(config_path: str = "configs/e5.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    
    seeds = cfg["seeds"]
    sigma = cfg["sigma"]
    P = cfg["patch_size"]
    stride = cfg["stride"]
    
    print(f"=== Running Experiment E5: Cross-Dataset Transfer ({len(seeds)} seeds) ===")
    
    # 1. Prepare target datasets
    # Set12
    set12_files = sorted(list(Path("data/Set12").glob("*.png")))[:8]
    set12_imgs = [load_grayscale_image(f) for f in set12_files]
    
    # Kodak24
    kodak_files = sorted(list(Path("data/Kodak24").glob("*.png")))[:8]
    kodak_imgs = [load_grayscale_image(f) for f in kodak_files]
    
    # Partition BSD68 images into Smooth vs Textured domains based on high_frequency_ratio
    all_bsd_files = sorted(list(Path("data/BSD68").glob("*.png")))
    scored_imgs = []
    for f in all_bsd_files:
        img = load_grayscale_image(f)
        hf_ratio = compute_high_frequency_ratio(img)
        scored_imgs.append((hf_ratio, img))
    scored_imgs.sort(key=lambda x: x[0])
    
    # Top 8 smoothest and top 8 most textured
    smooth_imgs = [item[1] for item in scored_imgs[:8]]
    textured_imgs = [item[1] for item in scored_imgs[-8:]]
    
    datasets = {
        "Set12": set12_imgs,
        "Kodak24": kodak_imgs,
        "Smooth Domain": smooth_imgs,
        "Textured Domain": textured_imgs
    }
    
    # Prepare BSD68 training patches for source
    train_noisy, train_clean, _ = prepare_benchmark_patches(
        "BSD68", patch_size=P, stride=stride, sigma=sigma, max_images=25
    )
    n_tr = int(train_noisy.shape[0] * 0.75)
    
    records = {d_name: {"zero_shot_psnr": [], "zero_shot_ssim": [], "noisy_psnr": []} for d_name in datasets}
    
    for s_idx, seed in enumerate(seeds):
        print(f"\n--- Seed {s_idx + 1}/{len(seeds)} (seed={seed}) ---")
        
        # Train source operator on BSD68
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
        
        # Evaluate zero-shot transfer across datasets
        for d_name, img_list in datasets.items():
            psnrs = []
            ssims = []
            n_psnrs = []
            for img_clean in img_list:
                img_noisy = add_gaussian_noise(img_clean, sigma=sigma, seed=seed)
                n_psnr = compute_psnr(img_clean, img_noisy)
                n_psnrs.append(n_psnr)
                
                patches, orig_shape, pad_shape = extract_patches_2d(img_noisy, P, stride)
                with torch.no_grad():
                    filt_patches, _ = op.filter_patches(patches)
                restored = reassemble_patches_2d(
                    filt_patches, 1, P, stride, orig_shape, pad_shape, use_hann=True
                )
                
                psnrs.append(compute_psnr(img_clean, restored))
                ssims.append(compute_ssim(img_clean, restored))
                
            mean_psnr = float(np.mean(psnrs))
            mean_ssim = float(np.mean(ssims))
            mean_noisy = float(np.mean(n_psnrs))
            records[d_name]["zero_shot_psnr"].append(mean_psnr)
            records[d_name]["zero_shot_ssim"].append(mean_ssim)
            records[d_name]["noisy_psnr"].append(mean_noisy)
            
            print(f"  {d_name:16s}: Noisy={mean_noisy:.2f} dB -> Restored={mean_psnr:.2f} dB (Gain: +{mean_psnr - mean_noisy:.2f} dB), SSIM={mean_ssim:.4f}")
            
    # Summary
    summary = {}
    print("\n=== Experiment E5 Summary ===")
    for d_name in datasets:
        p_mean, p_lo, p_hi = compute_bootstrap_ci(records[d_name]["zero_shot_psnr"])
        s_mean, s_lo, s_hi = compute_bootstrap_ci(records[d_name]["zero_shot_ssim"])
        n_mean = float(np.mean(records[d_name]["noisy_psnr"]))
        gain = p_mean - n_mean
        summary[d_name] = {
            "noisy_psnr": n_mean,
            "restored_psnr_mean": p_mean,
            "restored_psnr_ci": [p_lo, p_hi],
            "gain": gain,
            "ssim_mean": s_mean,
            "ssim_ci": [s_lo, s_hi]
        }
        print(f"  {d_name:16s}: +{gain:.2f} dB gain (PSNR: {p_mean:.2f} [{p_lo:.2f}, {p_hi:.2f}], SSIM: {s_mean:.4f})")
        
    with open(out_dir / "e5_results.json", "w") as f:
        json.dump({"summary": summary, "raw": records}, f, indent=2)
        
    # Publication figure 5
    fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
    x = np.arange(len(datasets))
    width = 0.35
    
    d_names = list(datasets.keys())
    noisy_vals = [summary[d]["noisy_psnr"] for d in d_names]
    restored_vals = [summary[d]["restored_psnr_mean"] for d in d_names]
    restored_errs = [[summary[d]["restored_psnr_mean"] - summary[d]["restored_psnr_ci"][0] for d in d_names],
                     [summary[d]["restored_psnr_ci"][1] - summary[d]["restored_psnr_mean"] for d in d_names]]
    
    ax.bar(x - width/2, noisy_vals, width, label="Noisy Observation", color="#7f7f7f", alpha=0.7)
    ax.bar(x + width/2, restored_vals, width, yerr=restored_errs, capsize=4, label="Zero-Shot QSO Transfer", color="#1f77b4", alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels(d_names, fontsize=10)
    ax.set_ylabel("Restoration PSNR (dB)", fontsize=11)
    ax.set_title("Cross-Dataset Zero-Shot Generalization", fontsize=11)
    ax.set_ylim(18.0, 28.0)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    fig_path = paper_assets_dir / "fig5_e5_dataset_transfer.pdf"
    plt.savefig(fig_path)
    plt.savefig(paper_assets_dir / "fig5_e5_dataset_transfer.png")
    plt.close()
    print(f"Saved figure to {fig_path}")
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e5.yaml")
    args = parser.parse_args()
    run_e5(args.config)
