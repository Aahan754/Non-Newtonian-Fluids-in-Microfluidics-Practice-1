"""Create traceable, normalized CSV tables from an extracted Haase et al. archive."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_tools.haase_2017 import (  # noqa: E402
    load_bubble_mattress_xlsx, load_tube_slip_csv, write_records_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="Extracted directory containing MaximumSlipTubeFlow/ and NonNewtonianFlowBubbleMattress/")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "haase_2017")
    args = parser.parse_args()

    tube_dir = args.raw_dir / "MaximumSlipTubeFlow"
    bubble_dir = args.raw_dir / "NonNewtonianFlowBubbleMattress"
    tube_files = sorted(tube_dir.glob("*.csv"))
    bubble_files = sorted(bubble_dir.glob("*.xlsx"))
    if not tube_files or not bubble_files:
        raise SystemExit("Expected CSV files in MaximumSlipTubeFlow/ and XLSX files in NonNewtonianFlowBubbleMattress/")

    tube_rows = [row for path in tube_files for row in load_tube_slip_csv(path)]
    bubble_rows = [row for path in bubble_files for row in load_bubble_mattress_xlsx(path)]
    write_records_csv(tube_rows, args.output_dir / "tube_slip_curves.csv")
    write_records_csv(bubble_rows, args.output_dir / "bubble_mattress_pressure_velocity.csv")
    print(f"Tube-flow rows: {len(tube_rows)} from {len(tube_files)} CSV files")
    print(f"Bubble-mattress rows: {len(bubble_rows)} from {len(bubble_files)} Excel files")
    print(f"Processed tables written to: {args.output_dir}")


if __name__ == "__main__":
    main()
