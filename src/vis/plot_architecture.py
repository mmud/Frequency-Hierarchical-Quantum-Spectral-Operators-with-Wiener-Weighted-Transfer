"""
Generate Figure 0: Comprehensive Architecture Overview of Frequency-Hierarchical
Quantum Spectral Operator (QSO) for Image Restoration.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import os

def create_architecture_figure():
    fig = plt.figure(figsize=(14, 8.2), dpi=300)
    
    # Palette definition
    c_img_bg   = '#EDF2F7'
    c_img_box  = '#4A5568'
    c_q_bg     = '#EBF8FF'
    c_q_box    = '#2B6CB0'
    c_qft_bg   = '#E6FFFA'
    c_qft_box  = '#234E52'
    c_qso_bg   = '#FEFCBF'
    c_qso_box  = '#B7791F'
    c_post_bg  = '#FED7D7'
    c_post_box = '#C53030'
    
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(100)
    ax.axis('off')
    
    # Title
    ax.text(50, 97.5, "Frequency-Hierarchical Quantum Spectral Operator (QSO) Architecture", 
            ha='center', va='center', fontsize=16, fontweight='bold', color='#1A202C')
    ax.text(50, 95.0, "End-to-End Image Restoration Pipeline, Qubit Growth Embedding (Theorem 1), and Quantum Circuit Topology",
            ha='center', va='center', fontsize=11, fontstyle='italic', color='#4A5568')

    # =========================================================================
    # PANEL A: End-to-End Image Restoration Pipeline (Top Half: y in [50, 92])
    # =========================================================================
    pA_bg = FancyBboxPatch((2, 51), 96, 41, boxstyle="round,pad=0.5,rounding_size=1.0",
                           ec="#CBD5E0", fc="#FAFAFA", lw=1.2, zorder=0)
    ax.add_patch(pA_bg)
    ax.text(4, 90, "A   End-to-End Quantum Image Restoration Pipeline", 
            fontsize=12, fontweight='bold', color='#2D3748')

    def draw_block(x, y, w, h, title, subtitle, fc, ec, math_txt=None):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.6",
                             ec=ec, fc=fc, lw=1.5, zorder=2)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.75, title, ha='center', va='center', 
                fontsize=9.5, fontweight='bold', color=ec, zorder=3)
        ax.text(x + w/2, y + h*0.45, subtitle, ha='center', va='center', 
                fontsize=8, color='#4A5568', zorder=3)
        if math_txt:
            ax.text(x + w/2, y + h*0.20, math_txt, ha='center', va='center', 
                    fontsize=8.5, fontweight='semibold', color='#1A202C', zorder=3)

    # 1. Noisy Image & Overlap-Add
    draw_block(4, 55, 12, 28, "Noisy Image $Y$", "Raised-Cosine\n$P \\times P$ Patches", 
               c_img_bg, c_img_box, "$Y = X + N$")
    
    # Arrow 1 -> 2
    ax.annotate('', xy=(19.5, 69), xytext=(16.2, 69),
                arrowprops=dict(arrowstyle="-|>", lw=2, color='#718096', mutation_scale=15))
    ax.text(17.85, 71.5, "Stride $P/2$", ha='center', fontsize=7.5, color='#4A5568')

    # 2. Amplitude Encoding
    draw_block(19.8, 55, 13, 28, "Quantum Encoding", "$n = \\log_2(P^2)$ Qubits\nState Preparation", 
               c_q_bg, c_q_box, r"$|\psi_{\mathrm{img}}\rangle = \sum x_k |k\rangle$")

    # Arrow 2 -> 3
    ax.annotate('', xy=(36.0, 69), xytext=(33.0, 69),
                arrowprops=dict(arrowstyle="-|>", lw=2, color='#718096', mutation_scale=15))

    # 3. 2D Quantum Fourier Transform
    draw_block(36.3, 55, 13.5, 28, "2D QFT", "Dyadic Frequency\nOctave Mapping", 
               c_qft_bg, c_qft_box, r"$|\psi_{\mathrm{freq}}\rangle = \sum X_k |k\rangle$")

    # Arrow 3 -> 4
    ax.annotate('', xy=(53.0, 69), xytext=(50.0, 69),
                arrowprops=dict(arrowstyle="-|>", lw=2, color='#718096', mutation_scale=15))

    # 4. Trainable Quantum Spectral Operator
    draw_block(53.3, 55, 15, 28, "Spectral Operator", "1-Ancilla Block Encoding\nDiagonal Attenuation", 
               c_qso_bg, c_qso_box, r"$\mathcal{F}_\theta^{(n)}: H(k) \in [0, 1]$")

    # Arrow 4 -> 5
    ax.annotate('', xy=(71.5, 69), xytext=(68.5, 69),
                arrowprops=dict(arrowstyle="-|>", lw=2, color='#718096', mutation_scale=15))

    # 5. 2D Inverse QFT & Postselection
    draw_block(71.8, 55, 13.5, 28, "2D IQFT & Postsel.", "Ancilla $|0\\rangle$ Projection\n$P_{\\mathrm{succ}} \\geq 0.90$", 
               c_post_bg, c_post_box, r"$\mathcal{U}_{\mathrm{QFT}}^\dagger \circ \Pi_{|0\rangle}$")

    # Arrow 5 -> 6
    ax.annotate('', xy=(88.5, 69), xytext=(85.5, 69),
                arrowprops=dict(arrowstyle="-|>", lw=2, color='#718096', mutation_scale=15))

    # 6. Overlap-Add Reassembly
    draw_block(88.8, 55, 8.5, 28, "Restored $\\hat{X}$", "Lossless Overlap-Add\nPartition of Unity", 
               c_img_bg, c_img_box, r"$\Delta\mathrm{PSNR} > 0$")

    # =========================================================================
    # PANEL B: Frequency-Hierarchical Qubit Growth (Bottom Left: [2, 48] x [2, 48])
    # =========================================================================
    pB_bg = FancyBboxPatch((2, 3), 46.5, 46, boxstyle="round,pad=0.5,rounding_size=1.0",
                           ec="#CBD5E0", fc="#FAFAFA", lw=1.2, zorder=0)
    ax.add_patch(pB_bg)
    ax.text(4, 46.5, "B   Frequency-Hierarchical Operator Growth (Theorem 1)", 
            fontsize=11.5, fontweight='bold', color='#2D3748')

    # Coarse 4-qubit operator
    box_c = FancyBboxPatch((4.5, 25), 18, 18, boxstyle="round,pad=0.3,rounding_size=0.5",
                           ec="#2B6CB0", fc="#EBF8FF", lw=1.2, zorder=2)
    ax.add_patch(box_c)
    ax.text(13.5, 40.5, "Coarse Operator $\\mathcal{F}^{(n)}_{\\theta^*}$", 
            ha='center', fontsize=9, fontweight='bold', color='#2B6CB0')
    ax.text(13.5, 37.5, "$n = 4$ Qubits ($4 \\times 4$ Patches)", ha='center', fontsize=7.5, color='#4A5568')
    ax.text(13.5, 32.5, "Coarse Modes: $k \\in \\{0, 1, 2, 3\\}$\n$H^{(4)}(k) = \\cos(\\alpha_{\\theta^*}(k)/2)$", 
            ha='center', fontsize=8, color='#1A202C')
    ax.text(13.5, 27.5, "Trained Parameters: $\\theta^* \\in \\mathbb{R}^{d_n}$", 
            ha='center', fontsize=7.5, fontweight='semibold', color='#2B6CB0')

    # Growth Arrow
    ax.annotate('', xy=(27.5, 34), xytext=(23.0, 34),
                arrowprops=dict(arrowstyle="-|>", lw=2.5, color='#C53030', mutation_scale=18))
    ax.text(25.25, 37.5, "Qubit Growth", ha='center', fontsize=8, fontweight='bold', color='#C53030')
    ax.text(25.25, 35.5, "$V|k\\rangle = |k\\rangle |0\\rangle^{\\otimes m}$", ha='center', fontsize=7.5, color='#4A5568')

    # Expanded (n+m)-qubit operator
    box_exp = FancyBboxPatch((28.0, 25), 19, 18, boxstyle="round,pad=0.3,rounding_size=0.5",
                             ec="#B7791F", fc="#FEFCBF", lw=1.2, zorder=2)
    ax.add_patch(box_exp)
    ax.text(37.5, 40.5, "Expanded $\\mathcal{F}^{(n+m)}_{(\\theta^*, \\phi_0)}$", 
            ha='center', fontsize=9, fontweight='bold', color='#B7791F')
    ax.text(37.5, 37.5, "$n+m = 6$ Qubits ($8 \\times 8$ Patches)", ha='center', fontsize=7.5, color='#4A5568')
    ax.text(37.5, 32.5, "Coarse: $k \\cdot 2^m \\to$ Inherited $\\theta^*$\nFine Sub-bands: $\\phi_0 = 0$", 
            ha='center', fontsize=8, color='#1A202C')
    ax.text(37.5, 27.5, "Exact: $\\mathcal{F}^{(n+m)} V = V \\mathcal{F}^{(n)}$", 
            ha='center', fontsize=7.5, fontweight='bold', color='#9B2C2C')

    # Explanatory text box in panel B
    box_thm = FancyBboxPatch((4.5, 5.5), 42.5, 17, boxstyle="round,pad=0.3,rounding_size=0.5",
                             ec="#CBD5E0", fc="#FFFFFF", lw=1.0, zorder=2)
    ax.add_patch(box_thm)
    ax.text(6.0, 19.5, "Theorem 1: Function-Preserving Invariance & Sub-band Hierarchy", 
            fontsize=8.5, fontweight='bold', color='#2D3748')
    ax.text(6.0, 15.5, "• Dyadic QFT Ordering: MSBs encode spatial octaves; LSBs encode fine sub-bands.", fontsize=7.5, color='#4A5568')
    ax.text(6.0, 12.5, "• Preserves coarse transfer function to machine precision (Chebyshev error $< 2 \\times 10^{-17}$).", fontsize=7.5, color='#4A5568')
    ax.text(6.0, 9.5, "• Preserves gradient variance (4.8x higher initial variance than random scratch).", fontsize=7.5, color='#4A5568')
    ax.text(6.0, 6.8, "• Yields 2.74x optimization speedup (p = 1.95e-3, Cohen's d = 9.49).", fontsize=7.5, color='#4A5568')

    # =========================================================================
    # PANEL C: Gate-Level Circuit Topology (Bottom Right: [50.5, 98] x [2, 48])
    # =========================================================================
    pC_bg = FancyBboxPatch((50.5, 3), 47.5, 46, boxstyle="round,pad=0.5,rounding_size=1.0",
                           ec="#CBD5E0", fc="#FAFAFA", lw=1.2, zorder=0)
    ax.add_patch(pC_bg)
    ax.text(52.5, 46.5, "C   Quantum Circuit Topology & 1-Ancilla Block Encoding", 
            fontsize=11.5, fontweight='bold', color='#2D3748')

    # Quantum wires
    wire_y = [39, 33, 27, 21, 15, 9]
    wire_labels = [
        r"$|x_0\rangle$ (MSB)",
        r"$|x_1\rangle$",
        r"$|x_{n-2}\rangle$",
        r"$|x_{n-1}\rangle$ (LSB)",
        r"$\dots$ (Added)",
        r"$|0\rangle_{\mathrm{anc}}$"
    ]

    for y, label in zip(wire_y, wire_labels):
        ax.plot([54, 95], [y, y], color='#4A5568', lw=1.2, zorder=1)
        ax.text(53.5, y, label, ha='right', va='center', fontsize=7.5, color='#2D3748')

    # 1. 2D QFT Box spanning system qubits (wires 0 to 4)
    qft_box = FancyBboxPatch((56, 12), 8, 30, boxstyle="square,pad=0.1",
                             ec="#234E52", fc="#E6FFFA", lw=1.3, zorder=2)
    ax.add_patch(qft_box)
    ax.text(60, 27, "2D\nQFT", ha='center', va='center', fontsize=9, fontweight='bold', color='#234E52', zorder=3)

    # 2. Spectral Filter Rotations
    ry0 = FancyBboxPatch((66, 7.5), 4, 3, boxstyle="square,pad=0.1",
                         ec="#B7791F", fc="#FEFCBF", lw=1.2, zorder=2)
    ax.add_patch(ry0)
    ax.text(68, 9, "$R_y(a_0)$", ha='center', va='center', fontsize=6.8, fontweight='bold', color='#B7791F', zorder=3)

    # Single-controlled Ry
    ax.plot([73, 73], [9, 39], color='#B7791F', lw=1.2, zorder=2)
    ax.scatter([73], [39], color='#B7791F', s=25, zorder=3)
    ry1 = FancyBboxPatch((71.5, 7.5), 3, 3, boxstyle="square,pad=0.1",
                         ec="#B7791F", fc="#FEFCBF", lw=1.2, zorder=2)
    ax.add_patch(ry1)
    ax.text(73, 9, "$R_y(a_j)$", ha='center', va='center', fontsize=6.5, fontweight='bold', color='#B7791F', zorder=3)

    # Doubly-controlled Ry
    ax.plot([78, 78], [9, 33], color='#B7791F', lw=1.2, zorder=2)
    ax.scatter([78, 78], [33, 27], color='#B7791F', s=25, zorder=3)
    ry2 = FancyBboxPatch((76.5, 7.5), 3, 3, boxstyle="square,pad=0.1",
                         ec="#B7791F", fc="#FEFCBF", lw=1.2, zorder=2)
    ax.add_patch(ry2)
    ax.text(78, 9, "$R_y(b)$", ha='center', va='center', fontsize=6.5, fontweight='bold', color='#B7791F', zorder=3)

    ax.text(73, 43, "Trainable Spectral Filter $U_\\theta$", ha='center', fontsize=8, fontweight='bold', color='#B7791F')

    # 3. 2D Inverse QFT Box
    iqft_box = FancyBboxPatch((82, 12), 7, 30, boxstyle="square,pad=0.1",
                              ec="#234E52", fc="#E6FFFA", lw=1.3, zorder=2)
    ax.add_patch(iqft_box)
    ax.text(85.5, 27, "2D\nIQFT", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#234E52', zorder=3)

    # 4. Measurement & Postselection on Ancilla
    meas_box = FancyBboxPatch((91, 7.5), 3.5, 3, boxstyle="square,pad=0.1",
                              ec="#C53030", fc="#FED7D7", lw=1.2, zorder=2)
    ax.add_patch(meas_box)
    ax.text(92.75, 9, r"$\Pi_{|0\rangle}$", ha='center', va='center', fontsize=8, fontweight='bold', color='#C53030', zorder=3)
    ax.text(92.75, 12.5, "Postselect", ha='center', fontsize=7, color='#C53030')

    ax.text(95.5, 27, r"$|\hat{\psi}_{\mathrm{out}}\rangle$", ha='left', va='center', fontsize=9, fontweight='bold', color='#2B6CB0')

    os.makedirs('paper_assets', exist_ok=True)
    os.makedirs('paper/figures', exist_ok=True)
    os.makedirs('paper', exist_ok=True)
    
    out_pdf = 'paper_assets/fig0_architecture_overview.pdf'
    out_png = 'paper_assets/fig0_architecture_overview.png'
    
    plt.savefig(out_pdf, bbox_inches='tight', dpi=300)
    plt.savefig(out_png, bbox_inches='tight', dpi=300)
    
    plt.savefig('paper/fig0_architecture_overview.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('paper/fig0_architecture_overview.png', bbox_inches='tight', dpi=300)
    plt.savefig('paper/figures/fig0_architecture_overview.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('paper/figures/fig0_architecture_overview.png', bbox_inches='tight', dpi=300)
    
    print('Generated architecture visual successfully!')
    plt.close()

if __name__ == '__main__':
    create_architecture_figure()
