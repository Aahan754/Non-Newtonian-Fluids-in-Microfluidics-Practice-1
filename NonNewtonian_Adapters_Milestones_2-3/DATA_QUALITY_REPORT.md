# First-pass data audit

Generated from the uploaded 4TU archive. This is a structural audit, not a claim that the simulation results have been physically validated.

| Family | Source files | Rows parsed | Numeric finite checks |
|---|---:|---:|---|
| Tube slip (power-law) | 20 CSV | 851 | All parsed numeric values finite |
| Bubble mattress (Carreau) | 6 XLSX workbooks / 16 sheets | 977 | All parsed numeric values finite |

## Items deliberately flagged

- **Five negative dimensionless slip-length values** occur in `b_L001to1000_e050_nn12.csv` (filename encodes `n = 0.12`, `epsilon = 0.50`). They are preserved in the processed table. They need investigation against the paper/model and should not be silently clipped to zero.
- **Three standard-resolution tube exports** (`nn08`, `nn10`, `nn12`) contain a reset in the first coordinate after the first sweep. The reader preserves both runs using `segment_id`; it does not drop repeated coordinate values.
- The COMSOL CSV header is generic (`r,Height`). The labels `L/R` and `b/R` are based on the authors' companion MATLAB plotting script, which explicitly assigns columns 1 and 2 to those variables.
- The bubble-mattress workbook sheet names are retained as-is. They appear to encode operating conditions, but the ingestion layer does not reinterpret them into physical labels.

## Interpretation boundary

No `.mph` model was executed here. No MATLAB solver was re-run. The generated CSVs are normalized copies of published tables, not newly computed ground truth. Keep the bubble-mattress and tube-flow families separate during model development and evaluation.


## Common-adapter verification update

- Haase adapters were exercised against the included source archive: 20 tube
  CSV files and 6 bubble-mattress workbooks load as separate `Dataset` objects.
- COMSOL parser was corrected for actual COMSOL 6 comment-prefixed headers and
  colon-form metadata. The included H2O export parses to 3116 records, with
  X/Y units taken from `Length unit: mm` and `u` retaining its declared `m/s`.
- Rheology parsing supports common delimited and whitespace formats and
  requires explicit header mappings and units. Its tests use synthetic
  representative tables; the original rheology archive was not included in
  the latest upload and therefore has not been rechecked byte-for-byte.
- These checks validate ingestion and metadata preservation, not physical
  correctness of the source simulations or rheometer measurements.
