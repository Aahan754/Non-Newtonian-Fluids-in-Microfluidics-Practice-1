"""Reader for COMSOL text/table exports with coordinates and field variables.

Supports COMSOL comment metadata in both ``% Key: value`` and ``% Key,value``
forms, including the common comment-prefixed column header. Source headers are
retained verbatim; physical meanings are never inferred from names alone.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from .dataset import Dataset, Variable

_HEADER_UNIT = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")


def _split(line: str, *, header: bool = False) -> list[str]:
    stripped = line.lstrip("%").strip() if header else line.strip()
    if "," in stripped:
        return [v.strip() for v in next(csv.reader([stripped]))]
    if header:
        return re.findall(r"\S+(?:\s+\([^)]*\))?", stripped)
    return re.split(r"\s+", stripped)


def _metadata_entry(payload: str) -> tuple[str, str] | None:
    payload = payload.strip()
    if not payload:
        return None
    if ":" in payload:
        key, value = payload.split(":", 1)
    elif "," in payload:
        key, value = payload.split(",", 1)
    else:
        return None
    key = key.strip()
    value = value.strip().strip('"')
    if not key or not value:
        return None
    return key, value


def load_comsol_table(
    path: str | Path,
    *,
    coordinate_columns: tuple[str, str] = ("x", "y"),
    field_roles: dict[str, str] | None = None,
) -> Dataset:
    """Load a COMSOL export and validate its declared node count.

    COMSOL's ``Length unit`` metadata is applied to coordinate columns only.
    Field units are read from parenthesized header annotations, e.g. ``u (m/s)``.
    A field named ``u`` is not assumed to be velocity magnitude or a vector
    component.
    """
    path = Path(path)
    metadata: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[dict[str, Any]] = []

    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("%"):
            payload = line[1:].strip()
            entry = _metadata_entry(payload)
            if entry is not None:
                key, value = entry
                metadata[key] = value
                continue
            # COMSOL commonly prefixes its column header with '%' as well.
            candidate = _split(payload, header=True)
            if len(candidate) >= 2 and any(not _is_float(cell) for cell in candidate):
                header = candidate
            continue

        if header is None:
            candidate = _split(line, header=True)
            if candidate and all(_is_float(cell) for cell in candidate):
                raise ValueError(f"Missing column header in COMSOL export: {path.name}")
            header = candidate
            continue

        cells = _split(line)
        if len(cells) != len(header):
            raise ValueError(
                f"Column count mismatch in {path.name}: expected {len(header)}, got {len(cells)}"
            )
        try:
            values = [float(v.replace("D", "E").replace("d", "e")) for v in cells]
        except ValueError as exc:
            raise ValueError(f"Non-numeric data row in {path.name}: {line}") from exc
        rows.append(dict(zip(header, values)))

    if not rows or header is None:
        raise ValueError(f"No tabular data found in {path}")

    normalized = {column.strip().lower(): column for column in header}
    matched_coordinates: list[str] = []
    for requested in coordinate_columns:
        actual = normalized.get(requested.strip().lower())
        if actual is None:
            raise ValueError(
                f"Requested coordinate column {requested!r} not found in {path.name}; "
                f"available columns: {header}"
            )
        matched_coordinates.append(actual)

    declared_nodes = metadata.get("Nodes")
    if declared_nodes:
        try:
            expected_nodes = int(declared_nodes)
        except ValueError as exc:
            raise ValueError(f"Invalid COMSOL Nodes metadata in {path.name}: {declared_nodes!r}") from exc
        if expected_nodes != len(rows):
            raise ValueError(
                f"COMSOL node count mismatch in {path.name}: metadata says {expected_nodes}, "
                f"parsed {len(rows)} rows"
            )

    coordinate_unit = metadata.get("Length unit")
    variables: dict[str, Variable] = {}
    for source_name in header:
        match = _HEADER_UNIT.match(source_name)
        name, unit = (match.group(1).strip(), match.group(2).strip()) if match else (source_name, None)
        if source_name in matched_coordinates:
            role = "coordinate"
            unit = unit or coordinate_unit
        else:
            role = (field_roles or {}).get(name, "field")
        variables[source_name] = Variable(
            source_name, unit, role, "Original COMSOL column header"
        )

    return Dataset(
        path.stem,
        rows,
        variables,
        {
            "source_file": path.name,
            "source_format": "COMSOL table export",
            "comsol_metadata": metadata,
            "coordinate_columns": matched_coordinates,
            "coordinate_unit": coordinate_unit,
            "source_columns": header,
        },
    )


def _is_float(value: str) -> bool:
    try:
        float(value.replace("D", "E").replace("d", "e"))
        return True
    except ValueError:
        return False
