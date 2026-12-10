"""Evaluation utilities for SeqNeuronVEP.

This package currently holds the metric and statistics layer used to score and
compare readouts. The readout itself, the representation-extraction scripts and
the panel manifests are part of the full release; see the README.
"""

from .metrics import macro_average, residue_sensitivity, signed_spearman
from .stats import (
    bootstrap_ci,
    holm_adjust,
    mannwhitney_auroc,
    paired_difference,
    wilcoxon_paired,
)

__version__ = "0.1.0"

__all__ = [
    "signed_spearman",
    "macro_average",
    "residue_sensitivity",
    "paired_difference",
    "wilcoxon_paired",
    "bootstrap_ci",
    "holm_adjust",
    "mannwhitney_auroc",
]
