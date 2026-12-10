"""Checks for the evaluation utilities.

Run with ``python -m pytest`` from the repository root, or ``python
tests/test_seqneuronvep.py`` without pytest installed.
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seqneuronvep import (  # noqa: E402
    bootstrap_ci,
    holm_adjust,
    macro_average,
    mannwhitney_auroc,
    residue_sensitivity,
    signed_spearman,
    wilcoxon_paired,
)


def test_signed_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=50)
        b = 0.6 * a + rng.normal(size=50)
        assert math.isclose(signed_spearman(a, b), spearmanr(a, b).statistic, rel_tol=1e-9)


def test_signed_spearman_keeps_its_sign():
    a = np.arange(20, dtype=float)
    assert signed_spearman(a, -a) == -1.0
    assert signed_spearman(a, a) == 1.0


def test_signed_spearman_handles_ties_and_missing():
    # Average ranks for ties: a constant block must not break the ranking.
    a = np.array([1.0, 1.0, 2.0, 3.0])
    b = np.array([5.0, 6.0, 7.0, 8.0])
    assert -1.0 <= signed_spearman(a, b) <= 1.0

    with_nan = np.array([1.0, np.nan, 3.0, 4.0])
    paired = np.array([2.0, 5.0, 6.0, 9.0])
    # Dropping the nan pair leaves three strictly increasing pairs.
    assert math.isclose(signed_spearman(with_nan, paired), 1.0)

    assert math.isnan(signed_spearman([1.0], [2.0]))
    assert math.isnan(signed_spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


def test_macro_average_ignores_nan():
    assert math.isclose(macro_average([0.1, 0.3, np.nan]), 0.2)
    assert math.isnan(macro_average([]))


def test_residue_sensitivity_flips_sign():
    # Position 1 carries the most damaging (most negative) scores, so after the
    # sign flip it must come out as the most sensitive residue.
    positions = np.array([1, 1, 2, 2])
    scores = np.array([-2.0, -2.0, 2.0, 2.0])
    out = residue_sensitivity(positions, scores)
    assert out[1] > 0 > out[2]


def test_wilcoxon_reports_counts_and_handles_zero_differences():
    treatment = np.array([0.4, 0.5, 0.6, 0.7])
    reference = np.array([0.1, 0.2, 0.3, 0.4])
    out = wilcoxon_paired(treatment, reference)
    assert out["n"] == 4 and out["n_improved"] == 4
    assert math.isclose(out["mean_difference"], 0.3)
    assert 0.0 < out["p_value"] <= 1.0

    flat = wilcoxon_paired([0.2, 0.2], [0.2, 0.2])
    assert flat["n_improved"] == 0 and math.isnan(flat["p_value"])


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    rng = np.random.default_rng(1)
    values = rng.normal(loc=0.33, scale=0.1, size=40)
    lo, hi = bootstrap_ci(values, n_resamples=2000, seed=7)
    assert lo < values.mean() < hi
    assert (lo, hi) == bootstrap_ci(values, n_resamples=2000, seed=7)


def test_cluster_bootstrap_widens_when_clusters_differ():
    # Eight clusters whose means are spread far wider than the scatter within
    # any one of them. Treating the 40 values as independent understates the
    # uncertainty; resampling whole clusters has to recover it.
    rng = np.random.default_rng(2)
    centres = rng.normal(0.0, 0.5, size=8)
    values = np.concatenate([c + rng.normal(0.0, 0.02, size=5) for c in centres])
    clusters = np.repeat(np.arange(8), 5)

    naive_lo, naive_hi = bootstrap_ci(values, n_resamples=2000, seed=7)
    clust_lo, clust_hi = bootstrap_ci(values, n_resamples=2000, clusters=clusters, seed=7)
    assert (clust_hi - clust_lo) > (naive_hi - naive_lo)


def test_holm_is_step_down_and_order_preserving():
    # Sorted, the inputs are 0.01, 0.03, 0.04 and the multipliers 3, 2, 1,
    # giving 0.03, 0.06, 0.04. Holding the sequence non-decreasing lifts the
    # last to 0.06, so in input order the result is 0.03, 0.06, 0.06.
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert math.isclose(adjusted[0], 0.03)
    assert math.isclose(adjusted[1], 0.06)
    assert math.isclose(adjusted[2], 0.06)

    # Monotonicity: an adjusted value never falls below an earlier, smaller one.
    adjusted = holm_adjust([0.5, 0.001])
    assert adjusted[1] <= adjusted[0]
    assert all(0.0 <= v <= 1.0 for v in holm_adjust([0.9, 0.95, 0.99]))
    assert holm_adjust([]) == []


def test_mannwhitney_auroc_is_a_probability():
    annotated = np.array([3.0, 4.0, 5.0])
    unannotated = np.array([0.0, 1.0, 2.0])
    out = mannwhitney_auroc(annotated, unannotated)
    assert math.isclose(out["auroc"], 1.0)
    assert out["n_annotated"] == 3

    flipped = mannwhitney_auroc(unannotated, annotated)
    assert math.isclose(flipped["auroc"], 0.0)
    assert math.isnan(mannwhitney_auroc([], [1.0])["auroc"])


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok    {name}")
            except AssertionError as exc:
                failures += 1
                print(f"  FAIL  {name}: {exc}")
    print("all checks passed" if not failures else f"{failures} failed")
    sys.exit(1 if failures else 0)
