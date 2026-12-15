# Haase 2017 dataset integration — first pass

## What is included

- `data_tools/haase_2017.py`: isolated readers for the two published data families.
- `scripts/process_haase_2017.py`: reproducible conversion into two normalized CSV tables.
- `tests/test_haase_2017.py`: parser and filename-condition tests.
- `data/external/haase_2017/README.md`: expected raw-data layout and provenance.

## Why two tables, not one

The source README identifies two different numerical studies: Carreau-fluid flow
over a two-dimensional bubble mattress, and power-law-fluid slip through a
periodic tube. They have different geometries, constitutive models, and target
quantities. The pipeline therefore writes separate outputs:

1. `bubble_mattress_pressure_velocity.csv`
2. `tube_slip_curves.csv`

A later model can share common preprocessing utilities while retaining a
`problem_family`/geometry identity. Do not concatenate these targets into one
training matrix without a deliberate multi-task formulation.

## Semantic safeguards

- Tube CSV headers are generic (`r,Height`). The companion MATLAB script
  explicitly interprets column 1 as `L/R` and column 2 as `b/R`; the reader
  uses those names and preserves source filenames and COMSOL metadata.
- Tube porosity and power-law index are read only when encoded in filenames.
  Missing conditions remain missing; they are not inferred.
- Bubble-mattress Excel columns are interpreted using the authors' MATLAB
  analysis: protrusion angle in radians, average velocity in m/s, and pressure
  gradient in Pa/m. Sheet names are preserved as condition labels.
- Raw rows are not interpolated, deduplicated, rescaled, or silently filtered.

## Run

Install `openpyxl`, then run from the project root:

```bash
python scripts/process_haase_2017.py --raw-dir data/external/haase_2017
python -m unittest discover -s tests
```

The output tables are generated under `data/processed/haase_2017/` and should
be treated as derived artifacts. Keep the source archive and cite the paper
and dataset DOI in any downstream report.

## Not yet done

This is a data-ingestion layer, not a validated CFD/PINN benchmark. The COMSOL
models and MATLAB finite-difference solver still need independent execution
and verification before using their outputs as ground truth. The bubble-
mattress and tube-flow data must be evaluated as separate test problems.
