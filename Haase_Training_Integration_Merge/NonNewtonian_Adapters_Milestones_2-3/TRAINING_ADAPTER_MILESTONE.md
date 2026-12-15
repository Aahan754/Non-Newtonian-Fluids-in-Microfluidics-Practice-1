# Training adapters — Haase benchmark

This is an overlay update for the existing `NonNewtonian_Adapters_Milestones_2-3/` folder. Copy its contents over the same folder in the repository and allow the new files to be added. It does not replace either original neural-network script.

## What this adds

- `data_tools/training.py`: grouped train/validation/test splitting, train-only standardization, optional explicitly requested log10 input transform, NPZ arrays, and JSON provenance manifest.
- `scripts/prepare_tube_training.py`: prepares the first supervised benchmark from the Haase power-law tube CSVs.
- `scripts/train_tube_mlp_baseline.py`: small PyTorch MLP baseline with validation-based early stopping and test metrics.
- `tests/test_training.py`: verifies group separation, train-only normalization metadata, and log-transform safeguards.

## First training benchmark

The first benchmark is deliberately narrow: power-law tube slip at porosity epsilon = 0.5. Inputs are `log10(L/R)` and the explicitly filename-encoded power-law index `n`; target is dimensionless slip length `b/R`. Entire `n` groups are held out, so standard/high-resolution exports of the same `n` cannot leak across partitions. Normalization parameters are fitted on training rows only and recorded in the manifest.

Files without explicit `n` or epsilon metadata are not assigned guessed values and are excluded from this first bundle. Negative source slip values are not clipped or removed.

This tests held-out constitutive-index generalization at fixed porosity. It does **not** test unseen geometry, new porosity, or new fluid models. The current published tube data do not provide a complete explicit feature set to claim those broader tests.

## Bubble-mattress boundary

The six workbooks contain 977 non-empty numerical rows, but they are not yet combined into a cross-case training table. Their raw worksheet labels and source expressions need to be represented as well-defined physical condition inputs before cross-case learning. The adapter should preserve the exact headers and sheet names; do not treat a sheet label as a physical quantity without checking the authors' analysis code.

## Run from repository root

```bash
python -m pip install -r NonNewtonian_Adapters_Milestones_2-3/requirements-data.txt
python -m pip install torch
python scripts/prepare_tube_training.py
python scripts/train_tube_mlp_baseline.py
python -m unittest discover -s NonNewtonian_Adapters_Milestones_2-3/tests -v
```

The scripts assume they are run with the adapter package directory as the current working directory, consistent with the existing package scripts. If running from repository root, use:

```bash
cd NonNewtonian_Adapters_Milestones_2-3
python scripts/prepare_tube_training.py
python scripts/train_tube_mlp_baseline.py
python -m unittest discover -s tests -v
```

Training metrics are a baseline diagnostic, not evidence that the surrogate is physically valid. Compare against simple interpolation and a held-out CFD reference before making accuracy claims.
