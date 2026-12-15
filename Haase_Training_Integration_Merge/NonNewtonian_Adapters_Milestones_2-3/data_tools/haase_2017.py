"""Readers for the two distinct Haase et al. (2017) simulation families."""
from __future__ import annotations
import csv
import re
from pathlib import Path
from typing import Any


def _number(value: str) -> float:
    return float(value.strip().replace("D", "E").replace("d", "e"))


def parse_comsol_csv(path: str | Path) -> tuple[dict[str, str], list[tuple[float, float]]]:
    """Read numeric two-column COMSOL exports while retaining comment metadata."""
    path = Path(path)
    metadata: dict[str, str] = {}
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("%"):
                payload = stripped[1:].strip()
                if "," in payload:
                    key, value = payload.split(",", 1)
                    metadata[key.strip()] = value.strip().strip('"')
                continue
            cells = next(csv.reader([stripped]))
            if len(cells) < 2:
                continue
            try:
                rows.append((_number(cells[0]), _number(cells[1])))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric two-column rows found in {path}")
    declared = metadata.get("Nodes")
    if declared and int(declared) != len(rows):
        raise ValueError(f"Node count mismatch in {path.name}: declared {declared}, parsed {len(rows)}")
    return metadata, rows


def tube_conditions_from_name(filename: str) -> dict[str, Any]:
    """Extract only parameters explicitly encoded in published filenames."""
    result: dict[str, Any] = {"source_filename": filename}
    epsilon = re.search(r"_e(\d{3})(?:_|\.)", filename)
    exponent = re.search(r"_nn(\d+)(?:_|\.)", filename)
    if epsilon:
        result["porosity_epsilon"] = int(epsilon.group(1)) / 100
    if exponent:
        # The source MATLAB code constructs names from num2str(n*100), so
        # nn08 means n=0.08 and nn125 means n=1.25.
        result["power_law_index_n"] = int(exponent.group(1)) / 100
    result["resolution_label"] = "highres" if "_highres" in filename else "standard"
    return result


def load_tube_slip_csv(path: str | Path) -> list[dict[str, Any]]:
    """Load dimensionless L/R and b/R values; preserve sweep resets."""
    path = Path(path)
    metadata, pairs = parse_comsol_csv(path)
    conditions = tube_conditions_from_name(path.name)
    output = []
    segment_id = 0
    previous_length = None
    for index, (length_over_radius, slip_over_radius) in enumerate(pairs):
        if previous_length is not None and length_over_radius <= previous_length:
            segment_id += 1
        previous_length = length_over_radius
        output.append({
            **conditions, "row_index": index, "segment_id": segment_id,
            "length_over_radius": length_over_radius,
            "slip_length_over_radius": slip_over_radius,
            "comsol_version": metadata.get("Version"),
            "comsol_model": metadata.get("Model"),
            "comsol_export_date": metadata.get("Date"),
        })
    return output


def load_bubble_mattress_xlsx(path: str | Path) -> list[dict[str, Any]]:
    """Read all sheets; preserve original headers and sheet labels verbatim.

    The source MATLAB analysis identifies the three data columns as alpha,
    average velocity, and pressure gradient. The exact Excel header expressions
    are retained in each record because not all workbooks use identical labels.
    Pressure gradient is reported as N/m^3, dimensionally equivalent to Pa/m.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("Install openpyxl to read the Excel simulation exports") from exc
    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    records: list[dict[str, Any]] = []
    try:
        for sheet in workbook.worksheets:
            iterator = sheet.iter_rows(values_only=True)
            headers = next(iterator, None)
            if not headers or len(headers) < 3 or any(h is None for h in headers[:3]):
                raise ValueError(f"Expected three named columns in {path.name}:{sheet.title}")
            header_names = [str(h).strip() for h in headers[:3]]
            for row_index, row in enumerate(iterator, start=2):
                if row is None or all(value is None for value in row[:3]):
                    continue
                if any(value is None for value in row[:3]):
                    raise ValueError(f"Incomplete row {row_index} in {path.name}:{sheet.title}")
                records.append({
                    "source_filename": path.name,
                    "source_sheet": str(sheet.title),
                    "row_index": row_index,
                    "source_header_1": header_names[0],
                    "source_header_2": header_names[1],
                    "source_header_3": header_names[2],
                    "protrusion_angle_rad": float(row[0]),
                    "average_velocity_m_s": float(row[1]),
                    "pressure_gradient_pa_per_m": float(row[2]),
                })
    finally:
        workbook.close()
    return records


def write_records_csv(records: list[dict[str, Any]], destination: str | Path) -> None:
    if not records:
        raise ValueError("Refusing to write an empty processed dataset")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for record in records:
        for key in record:
            if key not in columns:
                columns.append(key)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(records)
