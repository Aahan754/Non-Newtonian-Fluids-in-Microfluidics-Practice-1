# Haase archive audit for adapter/training integration

Inspected the uploaded nested `data.zip` and read the supplied research README and the authors' MATLAB scripts. Selected tabular source files were extracted for validation; the two large COMSOL `.mph` models were not extracted or executed.

## Actual tabular source inventory

- Tube-flow family: 20 CSV files, 851 numeric rows in total.
- Bubble-mattress family: 6 Excel workbooks, 977 non-empty numeric rows in total, across 16 worksheets.
- The six workbooks do not all use identical second-column headers. Some use `uav`; the 100 µm / 0.2 wt% workbook uses an expression header such as `intop1(u)/intop1(1) (m/s)`. Updated adapter records preserve all three exact source headers and each original worksheet label.
- The third bubble-mattress column is exported with units `N/m^3`, equivalent to `Pa/m`; the common adapter records the physical pressure-gradient unit as `Pa/m` while retaining the original header expression.
- The authors' `maximumslip_nn.m` explicitly maps CSV column 1 to `L/R`, column 2 to `b/R`, and constructs exponent filenames using `n*100`. The existing filename conversion `nnNN -> NN/100` is therefore retained (e.g. `nn08` -> 0.08; `nn125` -> 1.25).
- The MATLAB analysis plots `L/R` on a logarithmic axis; the first training adapter therefore adds a documented `log10(L/R)` input transform while leaving raw source values unchanged.

## First training subset

The tube training preparation currently retains 576 rows with explicit epsilon=0.5 and an explicit filename-encoded power-law index. It groups by the full power-law-index value, so all resolution variants for a given `n` stay in the same partition. With seed 17, the split is:

- Train: 372 rows; n = 0.08, 0.10, 0.12, 0.75, 1.25, 1.50.
- Validation: 102 rows; n = 1.00.
- Test: 102 rows; n = 0.50.

The test is a held-out constitutive-index group at fixed porosity, not a held-out geometry or independent CFD validation. Data files without explicit `n` are not assigned guessed values.

## Initial MLP diagnostic

A 2-32-32-1 tanh MLP with Adam and validation-based early stopping was run on this split. It stopped at epoch 74 (174 epochs run, patience 100). Test R² on normalized target values was approximately 0.30; normalized RMSE was approximately 1.83. This is a weak preliminary result, not a validated surrogate. The current feature set and sparse set of distinct n groups are insufficient to claim generalization. The result is retained as a diagnostic and should motivate baseline comparisons and better experimental design, not be presented as success.

## Not validated

The COMSOL models were not run. The MATLAB finite-difference code was inspected but not executed. No claim is made that the tabular exports have been independently reproduced or that the trained MLP is physically accurate.

## Adapter regression check

The updated adapter was exercised against all extracted tabular source files: 20/20 tube CSVs loaded (851 rows) and 6/6 bubble workbooks loaded (977 rows). Five negative `b/R` values remain present. Five focused unit tests passed in the update package; the original four Haase reader regression cases were also re-run successfully.
