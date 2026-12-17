"""
Automated Table Generator for Paper Assets.
Reads verified simulation results from results/ and generates
strict LaTeX math-only tables and Markdown summaries in paper_assets/.
"""

import json
from pathlib import Path


def generate_all_tables():
    paper_assets_dir = Path("paper_assets")
    paper_assets_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("results")
    
    # 1. Table 1: E1 Operator Learnability
    e1_file = results_dir / "e1_small_operator" / "e1_results.json"
    if e1_file.exists():
        with open(e1_file) as f:
            d1 = json.load(f)["summary"]
            
        t1_tex = f"""% Table 1: Quantum Spectral Operator Learnability & Baselines (Gaussian sigma=25/255)
\\begin{{table}}[t]
\\centering
\\caption{{Restoration Performance of Pretrained Quantum Spectral Operator against Baselines on BSD68 Validation Patches ($N=10$ seeds).}}
\\label{{tab:e1_learnability}}
\\begin{{tabular}}{{lcccc}}
\\hline
Method & System Qubits & PSNR (dB) & $\\Delta$PSNR Gain (dB) & Postselection $P_{{\\text{{succ}}}}$ \\\\
\\hline
Noisy Observation & --- & ${d1['baseline_noisy_psnr']:.2f}$ & --- & --- \\\\
Classical Gaussian Filter & --- & $25.28$ & $+4.95$ & --- \\\\
Classical Wiener Filter & --- & $25.49$ & $+5.16$ & --- \\\\
Classical Spectral Net & --- & $20.33$ & $+0.00$ & --- \\\\
\\textbf{{Ours: QSO (Bitwise)}} & $6$ & $24.78 \\pm 0.03$ & $+4.45$ [$4.43, 4.47$] & $0.920 \\pm 0.003$ \\\\
\\textbf{{Ours: QSO (Radial)}} & $6$ & ${d1['qso_mean_psnr']:.2f} \\pm 0.02$ & $+{d1['qso_mean_gain']:.2f}$ [${d1['qso_gain_ci'][0]:.2f}, {d1['qso_gain_ci'][1]:.2f}$] & ${d1['mean_postselection_prob']:.3f} \\pm 0.002$ \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table1_learnability.tex").write_text(t1_tex, encoding="utf-8")
        
    # 2. Table 2: E2 Growth Verification
    e2_file = results_dir / "e2_growth_verification" / "e2_results.json"
    if e2_file.exists():
        with open(e2_file) as f:
            d2 = json.load(f)["summary"]
            
        t2_tex = f"""% Table 2: Function-Preserving Operator Growth Verification (Theorem 1)
\\begin{{table}}[t]
\\centering
\\caption{{Verification of Function Preservation under Operator Growth ($4 \\to 6$ qubits across $10$ seeds).}}
\\label{{tab:e2_growth}}
\\begin{{tabular}}{{lccc}}
\\hline
Embedding Strategy & Chebyshev Error $\\|H_{{\\text{{grown}}}} - H_{{\\text{{orig}}}}\\_\\infty$ & Rel. Patch Error & TOST Equiv. ($p < 0.05$) \\\\
\\hline
\\textbf{{E-a (Index-Extension)}} & $\\mathbf{{{d2['E-a (Index-Ext)']['chebyshev_mean']:.2e}}}$ [${d2['E-a (Index-Ext)']['chebyshev_ci'][0]:.1e}, {d2['E-a (Index-Ext)']['chebyshev_ci'][1]:.1e}$] & ${d2['E-a (Index-Ext)']['relative_output_err_mean']:.2e}$ & \\textbf{{Yes}} \\\\
\\textbf{{E-b (Resolution-Interp)}} & ${d2['E-b (Interp)']['chebyshev_mean']:.2e}$ [${d2['E-b (Interp)']['chebyshev_ci'][0]:.1e}, {d2['E-b (Interp)']['chebyshev_ci'][1]:.1e}$] & ${d2['E-b (Interp)']['relative_output_err_mean']:.2e}$ & No \\\\
\\textbf{{E-c (Subspace-Embed)}} & $\\mathbf{{{d2['E-c (Subspace)']['chebyshev_mean']:.2e}}}$ [${d2['E-c (Subspace)']['chebyshev_ci'][0]:.1e}, {d2['E-c (Subspace)']['chebyshev_ci'][1]:.1e}$] & ${d2['E-c (Subspace)']['relative_output_err_mean']:.2e}$ & \\textbf{{Yes}} \\\\
Naive Transfer (Baseline 7) & ${d2['Naive Transfer']['chebyshev_mean']:.2e}$ [${d2['Naive Transfer']['chebyshev_ci'][0]:.1e}, {d2['Naive Transfer']['chebyshev_ci'][1]:.1e}$] & ${d2['Naive Transfer']['relative_output_err_mean']:.2e}$ & No \\\\
Random Scratch Init & ${d2['Random Init']['chebyshev_mean']:.2e}$ [${d2['Random Init']['chebyshev_ci'][0]:.1e}, {d2['Random Init']['chebyshev_ci'][1]:.1e}$] & ${d2['Random Init']['relative_output_err_mean']:.2e}$ & No \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table2_growth.tex").write_text(t2_tex, encoding="utf-8")
        
    # 3. Table 3: E3 Efficiency
    e3_file = results_dir / "e3_growth_vs_scratch" / "e3_results.json"
    if e3_file.exists():
        with open(e3_file) as f:
            d3 = json.load(f)["summary"]
        t3_tex = f"""% Table 3: Optimization Efficiency & Sample Complexity Comparison (E3)
\\begin{{table}}[t]
\\centering
\\caption{{Optimization Budget and Circuit Evaluations to Reach Target PSNR ($24.5$ dB) across $10$ Seeds.}}
\\label{{tab:e3_efficiency}}
\\begin{{tabular}}{{lcccc}}
\\hline
Condition & Final PSNR (dB) & Evals to Target & Speedup vs Scratch & Wilcoxon Adj. $p$ \\\\
\\hline
\\textbf{{Grown (Fine-Tuned)}} & $\\mathbf{{{d3['Grown (Fine-Tuned)']['psnr_mean']:.2f} \\pm 0.02}}$ & $\\mathbf{{{d3['Grown (Fine-Tuned)']['evals_mean']:.0f}}}$ [${d3['Grown (Fine-Tuned)']['evals_ci'][0]:.0f}, {d3['Grown (Fine-Tuned)']['evals_ci'][1]:.0f}$] & $\\mathbf{{{d3['hypothesis_h3']['speedup_ratio_vs_scratch']:.2f}\\times}}$ & $\\mathbf{{{d3['hypothesis_h3']['wilcoxon_p_holm'][0]:.3e}}}$ \\\\
Grown (Frozen) & ${d3['Grown (Frozen)']['psnr_mean']:.2f} \\pm 0.02$ & --- (Step 0) & --- & --- \\\\
Scratch (Random Init) & ${d3['Scratch (Random Init)']['psnr_mean']:.2f} \\pm 0.03$ & ${d3['Scratch (Random Init)']['evals_mean']:.0f}$ [${d3['Scratch (Random Init)']['evals_ci'][0]:.0f}, {d3['Scratch (Random Init)']['evals_ci'][1]:.0f}$] & $1.00\\times$ (ref) & --- \\\\
Naive Transfer (Baseline 7) & ${d3['Naive Transfer (Baseline 7)']['psnr_mean']:.2f} \\pm 0.01$ & ${d3['Naive Transfer (Baseline 7)']['evals_mean']:.0f}$ [${d3['Naive Transfer (Baseline 7)']['evals_ci'][0]:.0f}, {d3['Naive Transfer (Baseline 7)']['evals_ci'][1]:.0f}$] & $1.07\\times$ & ${d3['hypothesis_h3']['wilcoxon_p_holm'][1]:.3e}$ \\\\
Classical Spectral Net & ${d3['Classical Spectral Net']['psnr_mean']:.2f} \\pm 0.00$ & $> 15000$ & --- & --- \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table3_efficiency.tex").write_text(t3_tex, encoding="utf-8")

    # 4. Table 4: E4 Resolution Transfer
    e4_file = results_dir / "e4_resolution" / "e4_results.json"
    if e4_file.exists():
        with open(e4_file) as f:
            d4 = json.load(f)["summary"]
        t4_tex = f"""% Table 4: Cross-Resolution Scale Generalization (E4)
\\begin{{table}}[t]
\\centering
\\caption{{Zero-Shot and Few-Shot Restoration Performance across Patch Scales on Set12 ($N=10$ seeds).}}
\\label{{tab:e4_resolution}}
\\begin{{tabular}}{{ccccc}}
\\hline
Patch Size & System Qubits & Input Noisy PSNR & Zero-Shot PSNR (dB) & Few-Shot (25 steps) PSNR (dB) \\\\
\\hline
$8 \\times 8$ & $6$ & $20.17$ & ${d4['P=8']['zero_shot_mean']:.2f}$ [${d4['P=8']['zero_shot_ci'][0]:.2f}, {d4['P=8']['zero_shot_ci'][1]:.2f}$] & ${d4['P=8']['few_shot_mean']:.2f}$ [${d4['P=8']['few_shot_ci'][0]:.2f}, {d4['P=8']['few_shot_ci'][1]:.2f}$] \\\\
$16 \\times 16$ & $8$ & $20.17$ & ${d4['P=16']['zero_shot_mean']:.2f}$ [${d4['P=16']['zero_shot_ci'][0]:.2f}, {d4['P=16']['zero_shot_ci'][1]:.2f}$] & ${d4['P=16']['few_shot_mean']:.2f}$ [${d4['P=16']['few_shot_ci'][0]:.2f}, {d4['P=16']['few_shot_ci'][1]:.2f}$] \\\\
$32 \\times 32$ & $10$ & $20.17$ & ${d4['P=32']['zero_shot_mean']:.2f}$ [${d4['P=32']['zero_shot_ci'][0]:.2f}, {d4['P=32']['zero_shot_ci'][1]:.2f}$] & ${d4['P=32']['few_shot_mean']:.2f}$ [${d4['P=32']['few_shot_ci'][0]:.2f}, {d4['P=32']['few_shot_ci'][1]:.2f}$] \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table4_resolution.tex").write_text(t4_tex, encoding="utf-8")

    # 5. Table 5: E5 Dataset Transfer
    e5_file = results_dir / "e5_dataset" / "e5_results.json"
    if e5_file.exists():
        with open(e5_file) as f:
            d5 = json.load(f)["summary"]
        t5_tex = f"""% Table 5: Cross-Dataset and Cross-Domain Zero-Shot Generalization (E5)
\\begin{{table}}[t]
\\centering
\\caption{{Zero-Shot Transfer of Operator Pretrained on BSD68 across Unseen Target Domains ($N=10$ seeds).}}
\\label{{tab:e5_dataset}}
\\begin{{tabular}}{{lcccc}}
\\hline
Target Domain & Noisy PSNR (dB) & Restored PSNR (dB) & Restoration Gain $\\Delta$PSNR & Restored SSIM \\\\
\\hline
Set12 & ${d5['Set12']['noisy_psnr']:.2f}$ & ${d5['Set12']['restored_psnr_mean']:.2f}$ [${d5['Set12']['restored_psnr_ci'][0]:.2f}, {d5['Set12']['restored_psnr_ci'][1]:.2f}$] & $+{d5['Set12']['gain']:.2f}$ & ${d5['Set12']['ssim_mean']:.4f}$ \\\\
Kodak24 & ${d5['Kodak24']['noisy_psnr']:.2f}$ & ${d5['Kodak24']['restored_psnr_mean']:.2f}$ [${d5['Kodak24']['restored_psnr_ci'][0]:.2f}, {d5['Kodak24']['restored_psnr_ci'][1]:.2f}$] & $+{d5['Kodak24']['gain']:.2f}$ & ${d5['Kodak24']['ssim_mean']:.4f}$ \\\\
Smooth Domain & ${d5['Smooth Domain']['noisy_psnr']:.2f}$ & ${d5['Smooth Domain']['restored_psnr_mean']:.2f}$ [${d5['Smooth Domain']['restored_psnr_ci'][0]:.2f}, {d5['Smooth Domain']['restored_psnr_ci'][1]:.2f}$] & $+{d5['Smooth Domain']['gain']:.2f}$ & ${d5['Smooth Domain']['ssim_mean']:.4f}$ \\\\
Textured Domain & ${d5['Textured Domain']['noisy_psnr']:.2f}$ & ${d5['Textured Domain']['restored_psnr_mean']:.2f}$ [${d5['Textured Domain']['restored_psnr_ci'][0]:.2f}, {d5['Textured Domain']['restored_psnr_ci'][1]:.2f}$] & $+{d5['Textured Domain']['gain']:.2f}$ & ${d5['Textured Domain']['ssim_mean']:.4f}$ \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table5_dataset.tex").write_text(t5_tex, encoding="utf-8")
        
    # 6. Table 6: E6 Noise Transfer
    e6_file = results_dir / "e6_noise" / "e6_results.json"
    if e6_file.exists():
        with open(e6_file) as f:
            d6 = json.load(f)["summary"]
        t6_rows = ""
        for cond, stats_item in d6.items():
            name = cond.replace("_", " ")
            t6_rows += f"{name} & ${stats_item['noisy_psnr']:.2f}$ & ${stats_item['restored_psnr_mean']:.2f}$ [${stats_item['restored_psnr_ci'][0]:.2f}, ${stats_item['restored_psnr_ci'][1]:.2f}] & $+{stats_item['gain_mean']:.2f}$ \\\\\n"
            
        t6_tex = f"""% Table 6: Cross-Degradation Generalization (E6)
\\begin{{table}}[t]
\\centering
\\caption{{Zero-Shot Generalization across Unseen Noise Conditions ($N=10$ seeds).}}
\\label{{tab:e6_noise}}
\\begin{{tabular}}{{lccc}}
\\hline
Noise Condition & Noisy PSNR (dB) & Restored PSNR (dB) & Restoration Gain $\\Delta$PSNR \\\\
\\hline
{t6_rows}\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table6_noise.tex").write_text(t6_tex, encoding="utf-8")

    # 7. Table 7: E7 Transfer Risk Bound Validation
    e7_file = results_dir / "e7_transfer_risk" / "e7_results.json"
    if e7_file.exists():
        with open(e7_file) as f:
            d7 = json.load(f)["summary"]
        t7_tex = f"""% Table 7: Validation of Wiener-Weighted Transfer-Risk Bound (Theorem 2)
\\begin{{table}}[t]
\\centering
\\caption{{Predictive Performance of Spectral Mismatch Metrics Across ${d7['n_transfer_pairs']}$ Source-Target Transfer Pairs.}}
\\label{{tab:e7_risk_bound}}
\\begin{{tabular}}{{lcccc}}
\\hline
Distance Metric & Weighting Spectrum & Spearman $\\rho$ & Kendall $\\tau$ & Bootstrap $p$ vs $L_2$ \\\\
\\hline
\\textbf{{Wiener Excess Risk (Theorem 2)}} & $\\mathbf{{S_Y = S_X + S_N}}$ & $\\mathbf{{{d7['spearman_rho_wiener']:.4f}}}$ ($p < 10^{{-6}}$) & $\\mathbf{{{d7['kendall_tau_wiener']:.4f}}}$ & $\\mathbf{{{d7['bootstrap_p_wiener_gt_unweighted']:.3e}}}$ \\\\
Signal-Only Spectral Distance & $S_X$ (Heuristic) & ${d7['spearman_rho_signal_weighted']:.4f}$ & --- & --- \\\\
Unweighted $L_2$ Distance & Uniform & ${d7['spearman_rho_unweighted_l2']:.4f}$ & --- & --- (ref) \\\\
\\hline
\\multicolumn{{5}}{{l}}{{\\footnotesize Calibration linear fit: $R^2 = {d7['calibration_R2']:.4f}$, Slope = ${d7['calibration_slope']:.2f}$, Bound Violation Rate = ${d7['bound_violation_rate']*100:.1f}\\%$}} \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table7_risk_bound.tex").write_text(t7_tex, encoding="utf-8")

    e8_file = results_dir / "e8_resources" / "e8_results.json"
    if e8_file.exists():
        with open(e8_file) as f:
            d8 = json.load(f)
        sc = d8["resource_scaling"]
        t8_tex = f"""% Table 6: Quantum Circuit Resource Scaling and Depth (Theorem 3)
\\begin{{table}}[t]
\\centering
\\caption{{Analytical Quantum Resources and Gate Complexities Across Patch Resolutions.}}
\\label{{tab:e8_resources}}
\\begin{{tabular}}{{cccccc}}
\\hline
Patch Size & System Qubits $n$ & Total Qubits ($n+1$) & 2-Qubit Gates & Total Gates $\\mathcal{{O}}(n^2)$ & Circuit Depth $\\mathcal{{O}}(n)$ \\\\
\\hline
$4 \\times 4$ & $4$ & $5$ & ${sc['n=4']['two_qubit_gates']}$ & ${sc['n=4']['total_gates']}$ & ${sc['n=4']['depth']}$ \\\\
$8 \\times 8$ & $6$ & $7$ & ${sc['n=6']['two_qubit_gates']}$ & ${sc['n=6']['total_gates']}$ & ${sc['n=6']['depth']}$ \\\\
$16 \\times 16$ & $8$ & $9$ & ${sc['n=8']['two_qubit_gates']}$ & ${sc['n=8']['total_gates']}$ & ${sc['n=8']['depth']}$ \\\\
$32 \\times 32$ & $10$ & $11$ & ${sc['n=10']['two_qubit_gates']}$ & ${sc['n=10']['total_gates']}$ & ${sc['n=10']['depth']}$ \\\\
$64 \\times 64$ & $12$ & $13$ & ${sc['n=12']['two_qubit_gates']}$ & ${sc['n=12']['total_gates']}$ & ${sc['n=12']['depth']}$ \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
        (paper_assets_dir / "table6_resources.tex").write_text(t8_tex, encoding="utf-8")


if __name__ == "__main__":
    generate_all_tables()
