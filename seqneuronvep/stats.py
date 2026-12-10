"""Significance and interval estimation for the recovery comparisons.

Recovery comparisons use paired per-assay differences and two-sided Wilcoxon
signed-rank tests. Reported 95% intervals use 10,000 bootstrap resamples. Holm
step-down correction is applied to the two backbone recovery tests as one
family. Enrichment of annotated residues is a Mann-Whitney probability.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

__all__ = [
    "paired_difference",
    "wilcoxon_paired",
    "bootstrap_ci",
    "holm_adjust",
    "mannwhitney_auroc",
]

N_BOOTSTRAP = 10_000


def paired_difference(treatment, reference) -> np.ndarray:
    """Per-setting differences, keeping only settings scored by both arms."""
    a = np.asarray(treatment, dtype=float).ravel()
    b = np.asarray(reference, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"treatment and reference must match in shape, got {a.shape} and {b.shape}"
        )
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep] - b[keep]


def wilcoxon_paired(treatment, reference) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired per-setting differences."""
    diff = paired_difference(treatment, reference)
    n_improved = int((diff > 0).sum())
    result = {
        "n": int(diff.size),
        "n_improved": n_improved,
        "mean_difference": float(diff.mean()) if diff.size else float("nan"),
        "statistic": float("nan"),
        "p_value": float("nan"),
    }
    # The test is undefined when every difference is zero, and scipy raises
    # rather than returning nan.
    if diff.size == 0 or np.allclose(diff, 0.0):
        return result

    statistic, p_value = wilcoxon(diff, alternative="two-sided")
    result["statistic"] = float(statistic)
    result["p_value"] = float(p_value)
    return result


def bootstrap_ci(
    values,
    n_resamples: int = N_BOOTSTRAP,
    confidence: float = 0.95,
    clusters: Sequence | None = None,
    seed: int | None = 0,
) -> tuple:
    """Percentile bootstrap interval for the mean.

    When ``clusters`` is given, whole clusters are resampled with replacement
    rather than individual settings, which is the protocol the source analysis
    uses for regime comparisons: settings drawn from one protein cluster are
    not independent.
    """
    arr = np.asarray(values, dtype=float).ravel()
    if clusters is None:
        arr = arr[np.isfinite(arr)]
    else:
        labels = np.asarray(list(clusters)).ravel()
        if labels.shape != arr.shape:
            raise ValueError(
                f"clusters must match values in shape, got {labels.shape} and {arr.shape}"
            )
        keep = np.isfinite(arr)
        arr, labels = arr[keep], labels[keep]

    if arr.size == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)

    if clusters is None:
        idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
        means = arr[idx].mean(axis=1)
    else:
        groups = [arr[labels == c] for c in np.unique(labels)]
        n_groups = len(groups)
        for i in range(n_resamples):
            picked = rng.integers(0, n_groups, size=n_groups)
            means[i] = np.concatenate([groups[j] for j in picked]).mean()

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def holm_adjust(p_values: Iterable[float]) -> list:
    """Holm step-down adjusted p-values, in the order the inputs were given."""
    p = np.asarray(list(p_values), dtype=float).ravel()
    m = p.size
    if m == 0:
        return []

    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        # Step down: each p-value is scaled by the number of hypotheses still
        # under test, and the sequence is held non-decreasing.
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return [float(v) for v in adjusted]


def mannwhitney_auroc(annotated, unannotated) -> dict:
    """Probability that an annotated residue ranks more sensitive than an
    unannotated one, with the two-sided test of that probability against 0.5."""
    a = np.asarray(annotated, dtype=float).ravel()
    b = np.asarray(unannotated, dtype=float).ravel()
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"auroc": float("nan"), "p_value": float("nan"), "n_annotated": int(a.size)}

    statistic, p_value = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "auroc": float(statistic / (a.size * b.size)),
        "p_value": float(p_value),
        "n_annotated": int(a.size),
        "n_unannotated": int(b.size),
    }
