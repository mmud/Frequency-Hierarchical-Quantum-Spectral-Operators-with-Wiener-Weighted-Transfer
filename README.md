# Frequency-Hierarchical Quantum Spectral Operators with Transfer Guarantees for Image Restoration

Implementation and experimental suite for **Frequency-Hierarchical Quantum Spectral Operators (QSO)** with function-preserving qubit growth and Wiener-weighted transfer-risk bounds.

## Repository Structure

```text
code/
├── configs/                 # YAML experiment configurations (e1.yaml - e8.yaml)
├── experiments/             # Reproducible experiment scripts (E1 - E8)
├── src/
│   ├── baselines/           # Classical Wiener, standard filters, and spectral net baselines
│   ├── data/                # Dataset downloaders and patch loaders (BSD68, Kodak24, Set12)
│   ├── encoding/            # 2D patching and raised-cosine overlap-add reconstruction
│   ├── eval/                # PSNR, SSIM, and LaTeX table generation
│   ├── operators/           # QuantumSpectralOperator and function-preserving growth
│   ├── qsim/                # 2D QFT and block-encoded quantum circuit simulator
│   ├── stats/               # Statistical tests (Wilcoxon, bootstrap CI, TOST)
│   ├── theory/              # Wiener-weighted transfer-risk bound computation
│   ├── train/               # Training loop and optimization utilities
│   └── vis/                 # Architecture and figure plotting utilities
├── tests/                   # Unit tests for simulator, growth, patching, baselines, and risk
├── Makefile                 # One-command targets for tests and experiments
├── requirements.txt         # Python package dependencies
└── requirements.lock        # Exact dependency lockfile
```

## Setup

```bash
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Running Experiments

First download the benchmark datasets (`BSD68`, `Kodak24`, `Set12`):

```bash
python src/data/download_data.py
```

Then run individual experiments via `Makefile` or directly with Python:

```bash
make e1   # Small quantum operator learnability
make e2   # Function-preserving growth verification (Theorem 1)
make e3   # Growth vs. scratch optimization efficiency
make e4   # Cross-resolution transfer
make e5   # Cross-dataset transfer
make e6   # Cross-degradation (Gaussian / Poisson / mixed) transfer
make e7   # Wiener-weighted transfer-risk bound validation (Theorem 2)
make e8   # Quantum resource scaling & depolarizing noise (Theorem 3)
```
