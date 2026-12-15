"""Readers for the Haase et al. (2017) supplementary simulation dataset.

The two physical studies are intentionally kept separate:
- bubble mattress: Carreau-fluid COMSOL results in Excel workbooks;
- tube flow: power-law-fluid COMSOL results in CSV exports.

No raw data are silently resampled, interpolated, or merged by this module.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any


def _number(value: str) -> float:
    return float(value.strip().replace("D", "E").replace("d", "e"))


def parse_comsol_csv(path: str | Path) -> tuple[dict[str, str], list[tuple[float, float]]]:
    """Read a two-column COMSOL text/CSV export and retain its comment metadata."""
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
                # Ignore a possible non-numeric column header, but never coerce it.
                continue
    if not rows:
        raise ValueError(f"No numeric two-column rows found in {path}")
    declared = metadata.get("Nodes")
    if declared and int(declared) != len(rows):
        raise ValueError(
            f"COMSOL node count mismatch in {path.name}: metadata says {declared}, "
            f"parsed {len(rows)} rows"
        )
    return metadata, rows


def tube_conditions_from_name(filename: str) -> dict[str, Any]:
    """Extract only conditions explicitly encoded in the published filename."""
    result: dict[str, Any] = {"source_filename": filename}
    epsilon = re.search(r"_e(\d{3})(?:_|\.)", filename)
    exponent = re.search(r"_nn(\d+)(?:_|\.)", filename)
    if epsilon:
        result["porosity_epsilon"] = int(epsilon.group(1)) / 100
    if exponent:
        result["power_law_index_n"] = int(exponent.group(1)) / 100
    result["resolution_label"] = "highres" if "_highres" in filename else "standard"
    return result


def load_tube_slip_csv(path: str | Path) -> list[dict[str, Any]]:
    """Return tube-flow rows with labels grounded by the authors' MATLAB script.

    The CSV header itself says ``r,Height``. The companion MATLAB script
    explicitly assigns column 1 to L/R and column 2 to b/R; those are the
    semantic names used here. Values remain dimensionless.
    """
    path = Path(path)
    metadata, pairs = parse_comsol_csv(path)
    conditions = tube_conditions_from_name(path.name)
    output = []
    segment_id = 0
    previous_length = None
    for index, (length_over_radius, slip_over_radius) in enumerate(pairs):
        # Some standard-resolution exports contain multiple consecutive sweeps
        # whose first-column coordinate resets. Preserve each sweep explicitly.
        if previous_length is not None and length_over_radius <= previous_length:
            segment_id += 1
        previous_length = length_over_radius
        output.append({
            **conditions,
            "row_index": index,
            "segment_id": segment_id,
            "length_over_radius": length_over_radius,
            "slip_length_over_radius": slip_over_radius,
            "comsol_version": metadata.get("Version"),
            "comsol_model": metadata.get("Model"),
            "comsol_export_date": metadata.get("Date"),
        })
    return output


def load_bubble_mattress_xlsx(path: str | Path) -> list[dict[str, Any]]:
    """Read every sheet in a bubble-mattress workbook without combining cases.

    Requires openpyxl. Column meanings and units are cross-checked against
    the accompanying MATLAB analysis script: alpha [rad], u_av [m/s],
    dP/dx [Pa/m]. Original sheet names are preserved as condition labels.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("Install openpyxl to read the Excel simulation exports") from exc

    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    records: list[dict[str, Any]] = []
    try:
        for sheet in workbook.worksheets:
            iterator = sheet.iter_rows(values_only=True)
            headers = next(iterator, None)
            if not headers or len(headers) < 3:
                raise ValueError(f"Expected three columns in {path.name}:{sheet.title}")
            for row_index, row in enumerate(iterator, start=2):
                if row is None or all(value is None for value in row[:3]):
                    continue
                if any(value is None for value in row[:3]):
                    raise ValueError(
                        f"Incomplete row {row_index} in {path.name}:{sheet.title}"
                    )
                records.append({
                    "source_filename": path.name,
                    "source_sheet": sheet.title,
                    "row_index": row_index,
                    "protrusion_angle_rad": float(row[0]),
                    "average_velocity_m_s": float(row[1]),
                    "pressure_gradient_pa_per_m": float(row[2]),
                })
    finally:
        workbook.close()
    return records


def write_records_csv(records: list[dict[str, Any]], destination: str | Path) -> None:
    """Write records with stable first-seen column ordering."""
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
