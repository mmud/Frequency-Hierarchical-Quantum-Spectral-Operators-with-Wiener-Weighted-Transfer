"""
Statistical Testing and Reporting Suite.
Implements Wilcoxon signed-rank tests, Holm-Bonferroni corrections,
Bootstrap 95% confidence intervals, Cohen's d, and TOST equivalence testing.
"""

from typing import List, Tuple, Dict, Any
import numpy as np
from scipy import stats


def compute_bootstrap_ci(
    data: List[float],
    n_bootstraps: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """Compute mean and bootstrap confidence interval [ci_lower, ci_upper]."""
    rng = np.random.RandomState(seed)
    arr = np.array(data, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    
    boot_means = []
    for _ in range(n_bootstraps):
        resample = rng.choice(arr, size=n, replace=True)
        boot_means.append(np.mean(resample))
        
    alpha = (1.0 - confidence_level) / 2.0
    ci_lower = float(np.percentile(boot_means, 100.0 * alpha))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))
    return mean_val, ci_lower, ci_upper


def compute_cohens_d(x: List[float], y: List[float]) -> float:
    """Compute Cohen's d effect size between two groups."""
    x_arr = np.array(x, dtype=np.float64)
    y_arr = np.array(y, dtype=np.float64)
    n1, n2 = len(x_arr), len(y_arr)
    var1, var2 = np.var(x_arr, ddof=1), np.var(y_arr, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return float((np.mean(x_arr) - np.mean(y_arr)) / (pooled_sd + 1e-12))


def paired_wilcoxon_test(
    group_a: List[float],
    group_b: List[float],
    alternative: str = "two-sided"
) -> Tuple[float, float]:
    """Compute paired Wilcoxon signed-rank test statistic and p-value."""
    a = np.array(group_a, dtype=np.float64)
    b = np.array(group_b, dtype=np.float64)
    diff = a - b
    # Check if differences are all zero
    if np.all(diff == 0):
        return 0.0, 1.0
    res = stats.wilcoxon(diff, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def holm_bonferroni_correction(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted_p = [0.0] * m
    running_max = 0.0
    
    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        multiplier = m - rank
        adj = min(1.0, p_val * multiplier)
        running_max = max(running_max, adj)
        adjusted_p[orig_idx] = float(running_max)
        
    return adjusted_p


def tost_equivalence_test(
    diff: List[float],
    margin: float = 0.01
) -> Tuple[bool, float, float]:
    """Two One-Sided Tests (TOST) for equivalence testing:
    Tests H0: |mean(diff)| >= margin against H1: -margin < mean(diff) < margin.
    Returns (is_equivalent, p_lower, p_upper).
    """
    arr = np.array(diff, dtype=np.float64)
    n = len(arr)
    mean_diff = np.mean(arr)
    se = np.std(arr, ddof=1) / np.sqrt(n)
    
    # Lower test: mean - (-margin) > 0
    t_lower = (mean_diff - (-margin)) / (se + 1e-12)
    p_lower = 1.0 - stats.t.cdf(t_lower, df=n - 1)
    
    # Upper test: mean - (margin) < 0
    t_upper = (mean_diff - margin) / (se + 1e-12)
    p_upper = stats.t.cdf(t_upper, df=n - 1)
    
    max_p = max(p_lower, p_upper)
    is_equivalent = bool(max_p < 0.05)
    return is_equivalent, float(p_lower), float(p_upper)
