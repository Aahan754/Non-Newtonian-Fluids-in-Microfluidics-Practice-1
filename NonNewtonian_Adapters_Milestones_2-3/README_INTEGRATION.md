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

## New common dataset adapter (first milestone)

- `data_tools/dataset.py` provides a provenance-preserving `Dataset` interface.
  Selection, filtering, explicit unit conversion, normalization, and numeric
  training-matrix export create derived datasets rather than mutating source rows.
- `data_tools/comsol.py` reads COMSOL table exports with headers and units,
  retaining comment metadata and original column names. It does not assume that
  a scalar field named `u` is a particular velocity component or magnitude.
- `tests/test_dataset.py` checks transformation and export behavior.

Unit conversions are explicit (factor and optional offset); the adapter does not
guess conversions or physical meanings. Normalization parameters can be retained
and reused on validation/test data to avoid data leakage.


## Common Dataset adapters (Milestones 2–3)

### Haase source adapters

`data_tools/haase_adapters.py` wraps the existing Haase readers and returns
one common `Dataset` per source file:

```python
from data_tools.haase_adapters import (
    load_haase_tube_directory, load_haase_bubble_directory
)

tube_cases = load_haase_tube_directory(
    "data/external/haase_2017/MaximumSlipTubeFlow"
)
bubble_cases = load_haase_bubble_directory(
    "data/external/haase_2017/NonNewtonianFlowBubbleMattress"
)
```

Each file remains a separate Dataset. Tube `segment_id`, dimensionless
coordinates, filename-derived conditions, and COMSOL metadata are retained.
Bubble workbook sheet names are retained verbatim. No interpolation, resampling,
or cross-family concatenation is performed.

### COMSOL spatial tables

`data_tools/comsol.py` returns coordinate and field variables through the same
Dataset interface. Coordinate columns are matched case-insensitively against
the requested names while exact source headers remain the record keys. Header
units and COMSOL comment metadata are retained. A scalar field named `u` is
not automatically identified as velocity magnitude or a vector component.

### Rheology tables

`data_tools/rheology.py` provides a delimited-table loader that requires an
explicit source-header-to-variable mapping and explicit unit declarations.
Example:

```python
from data_tools.rheology import load_rheology_table

rheology = load_rheology_table(
    "measurements.tsv",
    column_map={
        "Shear rate [1/s]": "shear_rate",
        "Shear stress [Pa]": "shear_stress",
        "Viscosity [Pa.s]": "viscosity",
    },
    units={
        "shear_rate": "1/s",
        "shear_stress": "Pa",
        "viscosity": "Pa.s",
    },
)
```

This generic loader is tested with a synthetic TSV fixture. The rheology
measurement archive itself was not included in this ZIP, so its exact headers,
metadata rows, instrument status fields, and replicate structure still need
validation against the original rheology files before using this loader on them.
Likewise, the ZIP contains no COMSOL spatial exports; COMSOL parsing is covered
by a synthetic fixture, not by a real spatial export in this archive.

### Validation boundary

The adapter tests verify the included Haase source files and synthetic fixtures.
Passing tests establish parsing and data-structure behavior, not physical
validation of the published simulations or rheometer measurements. The two
Haase physical systems remain separate and should be modeled/evaluated
independently unless a justified multi-task design is developed.


## Adapter hardening and verification

The COMSOL reader accepts the actual COMSOL 6 text-export layout, including
metadata lines written as `% Key: value` and the comment-prefixed column header
(e.g. `% X Y u (m/s)`). It validates the declared node count and assigns the
`Length unit` metadata to coordinate variables when the header does not provide
coordinate units. The included `data/external/comsol/H2O_100x096.txt` is a
real-export regression fixture (3116 rows).

The rheology reader supports comma-, tab-, semicolon-, and whitespace-delimited
tables, skips leading blank/comment metadata lines, requires exact source-header
mappings and explicit units, and retains mapped instrument status/quality
columns as strings when appropriate. It does not fit constitutive parameters,
remove suspect low-shear points, or merge replicate series.

Run the complete checks:

```bash
python -m unittest discover -s tests -v
```

The rheology adapter currently has synthetic format tests. The original
`DMEM_FBS_rheology.zip` is not present in this upload, so the exact rheometer
headers and all four original measurement files have not been revalidated
against this final loader. Re-upload that archive for source-level verification
before using those measurements for fitting.
