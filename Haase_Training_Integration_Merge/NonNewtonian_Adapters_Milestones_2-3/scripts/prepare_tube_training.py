"""Prepare the first Haase tube-flow training benchmark (no model is trained here)."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Make direct execution work from the package root without requiring PYTHONPATH.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_tools.haase_2017 import load_tube_slip_csv
from data_tools.training import prepare_training_bundle, save_training_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/external/haase_2017/MaximumSlipTubeFlow")
    parser.add_argument("--output-dir", default="data/processed/haase_2017/training")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    records = []
    for path in sorted(raw_dir.glob("*.csv")):
        records.extend(load_tube_slip_csv(path))
    # The source files without an explicitly encoded n are excluded rather than
    # assigning them an assumed constitutive index. This benchmark is epsilon=0.5.
    records = [r for r in records
               if r.get("porosity_epsilon") == 0.5
               and r.get("power_law_index_n") is not None]
    if not records:
        raise SystemExit(f"No eligible tube records found in {raw_dir}")
    bundle = prepare_training_bundle(
        records,
        input_columns=["length_over_radius", "power_law_index_n"],
        target_columns=["slip_length_over_radius"],
        group_column="power_law_index_n",
        transform_log10=["length_over_radius"],
        seed=args.seed,
    )
    bundle.manifest.update({
        "benchmark": "Haase 2017 power-law tube slip, epsilon=0.5",
        "scientific_scope": "held-out power-law-index generalization at fixed porosity; not unseen-geometry validation",
        "excluded_records_reason": "files without explicit filename-encoded power-law index or epsilon=0.5",
        "target_note": "Dimensionless slip length b/R; source values retained, including negative values if present.",
    })
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_training_bundle(bundle, str(output / "tube_powerlaw_training.npz"),
                         str(output / "tube_powerlaw_training_manifest.json"))
    print(f"Prepared {bundle.manifest['rows_total']} rows")
    print("Rows by partition:", bundle.manifest["rows_by_partition"])
    print("Held-out n groups:", bundle.manifest["groups_by_partition"])
    print("Saved to:", output)


if __name__ == "__main__":
    main()
