"""Explicitly mapped rheometer-table ingestion.

The reader accepts comma-, tab-, semicolon-, and whitespace-delimited tables.
It skips blank/comment metadata lines before the header and preserves declared
measurement columns, including instrument status/quality fields when mapped.
It never guesses the physical meaning or units of a source column.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Mapping, Any

from .dataset import Dataset, Variable


def _detect_delimiter(header_line: str, requested: str | None) -> str:
    if requested is not None:
        return requested
    counts = {delimiter: header_line.count(delimiter) for delimiter in ("\t", ",", ";")}
    best = max(counts, key=counts.get)
    return best if counts[best] else "whitespace"


def _split_row(line: str, delimiter: str) -> list[str]:
    if delimiter == "whitespace":
        return re.split(r"\s+", line.strip())
    return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]


def load_rheology_table(
    path: str | Path,
    *,
    column_map: Mapping[str, str],
    units: Mapping[str, str],
    delimiter: str | None = None,
    skip_rows: int = 0,
    comment_prefixes: tuple[str, ...] = ("#", "%", "//"),
) -> Dataset:
    """Load one rheology measurement table.

    ``column_map`` maps exact source header text to stable variable names.
    ``units`` maps those stable names to explicitly declared units. Rows and
    replicate/series identifiers are retained; no smoothing, fitting, or
    removal of instrument-status rows is performed.
    """
    path = Path(path)
    if not column_map:
        raise ValueError("column_map must explicitly map at least one source column")
    if set(column_map.values()) - set(units):
        raise ValueError(
            "Missing unit declarations for mapped variables: "
            f"{sorted(set(column_map.values()) - set(units))}"
        )

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if skip_rows:
        lines = lines[skip_rows:]
    content_lines = [
        line.strip() for line in lines
        if line.strip() and not line.lstrip().startswith(comment_prefixes)
    ]
    if len(content_lines) < 2:
        raise ValueError(f"No header and data rows found in {path}")

    chosen = _detect_delimiter(content_lines[0], delimiter)
    headers = _split_row(content_lines[0], chosen)
    if len(headers) != len(set(headers)):
        raise ValueError(f"Duplicate source headers in {path.name}: {headers}")
    missing = set(column_map) - set(headers)
    if missing:
        raise ValueError(
            f"Mapped source headers not found in {path.name}: {sorted(missing)}; "
            f"available headers: {headers}"
        )

    index_map = {source: headers.index(source) for source in column_map}
    records: list[dict[str, Any]] = []
    for source_row_index, line in enumerate(content_lines[1:], start=1):
        cells = _split_row(line, chosen)
        if len(cells) != len(headers):
            raise ValueError(
                f"Column count mismatch in {path.name}, data row {source_row_index}: "
                f"expected {len(headers)}, got {len(cells)}"
            )
        record: dict[str, Any] = {
            "source_filename": path.name,
            "row_index": source_row_index,
        }
        for source_name, canonical in column_map.items():
            raw = cells[index_map[source_name]].strip()
            if not raw:
                record[canonical] = None
                continue
            try:
                record[canonical] = float(raw.replace("D", "E").replace("d", "e"))
            except ValueError:
                # Status/quality labels are intentionally retained as strings.
                record[canonical] = raw
        records.append(record)

    if not records:
        raise ValueError(f"No data rows found in {path}")

    variables = {
        "source_filename": Variable("source_filename", role="metadata"),
        "row_index": Variable("row_index", role="metadata"),
    }
    for source_name, canonical in column_map.items():
        variables[canonical] = Variable(
            canonical,
            units[canonical],
            "measurement",
            f"Mapped from exact source header {source_name!r}",
        )

    return Dataset(
        path.stem,
        records,
        variables,
        {
            "source_file": path.name,
            "source_format": "delimited rheometer export",
            "source_delimiter": chosen,
            "source_headers": headers,
            "source_header_mapping": dict(column_map),
            "unit_declarations": dict(units),
            "interpretation_note": (
                "Column meanings and units are caller-declared; inspect instrument "
                "documentation before fitting or filtering measurements."
            ),
        },
    )
