"""Correlation metrics used to score SeqNeuronVEP predictions.

The primary metric is signed Spearman correlation, computed as the Pearson
correlation between rank vectors with average ranks for ties. Correlations keep
their sign throughout: a negative correlation is reported as negative and is
never folded to its absolute value.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = ["signed_spearman", "macro_average", "residue_sensitivity"]


def signed_spearman(prediction, measurement) -> float:
    """Signed Spearman correlation between a prediction and a measurement.

    Parameters
    ----------
    prediction, measurement:
        One-dimensional arrays of equal length. Pairs in which either entry is
        not finite are dropped before ranking.

    Returns
    -------
    float
        The correlation, in ``[-1, 1]``, or ``nan`` when fewer than two pairs
        survive or either rank vector is constant.
    """
    pred = np.asarray(prediction, dtype=float).ravel()
    meas = np.asarray(measurement, dtype=float).ravel()
    if pred.shape != meas.shape:
        raise ValueError(
            f"prediction and measurement must match in shape, "
            f"got {pred.shape} and {meas.shape}"
        )

    keep = np.isfinite(pred) & np.isfinite(meas)
    if keep.sum() < 2:
        return float("nan")

    pred_rank = rankdata(pred[keep])
    meas_rank = rankdata(meas[keep])
    if pred_rank.std() == 0 or meas_rank.std() == 0:
        return float("nan")

    return float(np.corrcoef(pred_rank, meas_rank)[0, 1])


def macro_average(values) -> float:
    """Mean over settings, ignoring ``nan``.

    Panel summaries in the manuscript are macro-averages across settings rather
    than correlations pooled over variants, so that an assay contributing many
    variants cannot dominate a panel.
    """
    arr = np.asarray(list(values), dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def residue_sensitivity(positions, scores) -> dict:
    """Mean sign-flipped standardized score per residue position.

    Standardized scores are flipped in sign so that a larger value means a more
    sensitive residue, then averaged over the substitutions observed at each
    position. The same reduction is applied to the measurement and to the
    prediction, which keeps the two residue profiles comparable.
    """
    pos = np.asarray(positions).ravel()
    val = np.asarray(scores, dtype=float).ravel()
    if pos.shape != val.shape:
        raise ValueError(
            f"positions and scores must match in shape, got {pos.shape} and {val.shape}"
        )

    keep = np.isfinite(val)
    pos, val = pos[keep], val[keep]
    if val.size == 0:
        return {}

    spread = val.std()
    standardized = (val - val.mean()) / spread if spread > 0 else np.zeros_like(val)

    out = {}
    for p in np.unique(pos):
        out[p.item() if hasattr(p, "item") else p] = float(-standardized[pos == p].mean())
    return out
