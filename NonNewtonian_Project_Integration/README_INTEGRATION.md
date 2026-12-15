# Non-Newtonian microfluidics project: data integration drop-in

This folder is designed to be copied into the root of
`Aahan754/Non-Newtonian-Fluids-in-Microfluidics-Practice-1` on branch
`Edit-Branch`. It adds a reproducible external-data pipeline without modifying
or replacing the existing neural-network scripts.

## What is included

- `data/external/haase_2017/`: selected source CSV/XLSX files and source README.
- `data/processed/haase_2017/`: normalized, traceable derived CSV tables.
- `data_tools/haase_2017.py`: readers that preserve source identifiers and do
  not silently interpolate, deduplicate, clip, or merge records.
- `scripts/process_haase_2017.py`: reproducible processing entry point.
- `tests/`: parser and metadata regression tests.
- `DATA_QUALITY_REPORT.md`: first-pass audit and interpretation boundaries.

The two source COMSOL `.mph` models are intentionally not included in this
lightweight drop-in. They are large, binary source files and should remain in
an external archive or a separate research-data storage location. The selected
CSV/XLSX source exports are included so the pipeline runs immediately.

## Install and reproduce

From the repository root:

```bash
python -m pip install -r requirements-data.txt
python scripts/process_haase_2017.py --raw-dir data/external/haase_2017
python -m unittest discover -s tests -v
```

Expected processed outputs:

- `data/processed/haase_2017/tube_slip_curves.csv` — 851 records.
- `data/processed/haase_2017/bubble_mattress_pressure_velocity.csv` — 977 records.

The processing command can be rerun; it regenerates the derived CSVs from the
source exports.

## Scientific separation is intentional

Do not concatenate these tables into one supervised-learning target. The tube
study contains dimensionless power-law-fluid slip curves; the bubble-mattress
study contains Carreau-fluid average-velocity and pressure-gradient results.
They represent different geometries, constitutive descriptions, and outputs.
They can share software infrastructure, provenance conventions, and later
physics-validation utilities, but any joint model would need an explicitly
defined multi-task formulation and compatible input/output semantics.

## Existing model code

The existing neural-network files are deliberately untouched. These processed
records are not spatial velocity fields, so they cannot be used as direct
labels for a fixed 400-point spatial-field output. Keep the old model as a
baseline and first validate each data family independently.

## Source and citation

Haase, A. S., Wood, J. A., Sprakel, L. M. J., & Lammertink, R. G. H. (2017),
*Inelastic non-Newtonian flow over heterogeneously slippery surfaces*.
Dataset DOI: https://doi.org/10.4121/uuid:80c13923-cb2a-421b-b2ee-eb724a578fa9
Associated article: https://doi.org/10.1103/PhysRevE.95.023105

These normalized files are derived copies of published simulation exports,
not independently reproduced or newly validated CFD results.
