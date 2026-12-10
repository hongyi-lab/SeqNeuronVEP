# SeqNeuronVEP

Recovering assay-relevant variant-effect signals beyond protein language model
likelihood.

Protein language model likelihood can correlate weakly with an experimental
assay. SeqNeuronVEP tests whether the frozen representation still supports
prediction of the measured effects: assay labels select and orient native
hidden coordinates, whose standardized responses are averaged with equal
weights to score unseen variants. No backbone update, no fitted regression
coefficients.

## What is here now

This is a partial release accompanying a manuscript under review.

| | |
|---|---|
| `seqneuronvep/metrics.py` | signed Spearman correlation, macro-averaging, per-residue sensitivity |
| `seqneuronvep/stats.py` | paired Wilcoxon signed-rank, bootstrap intervals, Holm correction, Mann-Whitney enrichment |
| `tests/` | checks for the above, including agreement with SciPy |
| `requirements.txt` | the versions used for the reported experiments |

These are the metric and statistics layer: the part that turns predictions into
the numbers reported in the manuscript.

## What is not here yet

**The readout itself is not in this repository.** Neither are the
representation-extraction scripts, the panel manifests, or the derived
per-variant predictions. Those follow in the full release, which is what the
manuscript's availability statement refers to. Until then this repository
cannot reproduce any reported result on its own.

## Running the checks

```
pip install -r requirements.txt
python -m pytest            # or: python tests/test_seqneuronvep.py
```

## Data

All measurements come from public benchmarks: ProteinGym, TAPE, FLIP and its
GB1 splits, and FLIP2. No new experimental data were generated.

## License

MIT. See [LICENSE](LICENSE).
