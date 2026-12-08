"""Participant-level statistics shared by all analyses.

The unit of analysis is the participant (n = 15): every paired comparison is a
vector of per-participant differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

FAMILY_ORDER = ["baseline_lr", "abl_lr_physio", "abl_gbm_base", "advanced"]
MODE_ORDER = ["eda", "bvp", "feature_fusion", "prediction_fusion"]
TIE = 1e-9


def bootstrap_ci(x, n_boot: int = 10_000, seed: int = 2026) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x) -> float:
    x = np.asarray(x, dtype=float)
    if np.all(np.abs(x) < TIE):
        return 1.0
    return float(wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)


def paired_summary(delta) -> dict:
    d = np.asarray(delta, dtype=float)
    lo, hi = bootstrap_ci(d)
    return {"n": d.size, "mean_delta": d.mean(), "sd_delta": d.std(ddof=1),
            "n_improved": int((d > TIE).sum()), "n_same": int((np.abs(d) <= TIE).sum()),
            "n_worse": int((d < -TIE).sum()), "ci95_low": lo, "ci95_high": hi,
            "wilcoxon_p": wilcoxon_p(d)}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (p.size - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def add_holm(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    df = df.copy()
    if by:
        df["wilcoxon_p_holm"] = df.groupby(by)["wilcoxon_p"].transform(lambda s: holm(s.values))
    else:
        df["wilcoxon_p_holm"] = holm(df["wilcoxon_p"].values)
    return df


def floor_f1(n: int, n_stress: int) -> float:
    """Macro-F1 of the all-Stress prediction (Non-stress F1 = 0)."""
    return 0.5 * 2 * n_stress / (n + n_stress)
