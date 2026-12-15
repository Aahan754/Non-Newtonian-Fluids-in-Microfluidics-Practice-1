"""A small, provenance-preserving common interface for scientific datasets.

Transformations return new Dataset objects. The source records are never
modified in place. This module deliberately does not infer physical meaning.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, Callable, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Variable:
    name: str
    unit: str | None = None
    role: str | None = None  # coordinate, input, target, condition, metadata
    description: str | None = None


@dataclass
class Dataset:
    name: str
    records: list[dict[str, Any]]
    variables: dict[str, Variable]
    metadata: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.records = deepcopy(self.records)
        self.metadata = deepcopy(self.metadata)
        self.history = deepcopy(self.history)
        if not self.records:
            raise ValueError("Dataset cannot be empty")
        columns = set().union(*(row.keys() for row in self.records))
        unknown = columns - set(self.variables)
        if unknown:
            raise ValueError(f"Variables missing definitions: {sorted(unknown)}")

    @property
    def columns(self) -> list[str]:
        return list(self.variables)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": len(self.records),
            "columns": self.columns,
            "metadata": deepcopy(self.metadata),
            "transformations": deepcopy(self.history),
        }

    def select(self, columns: Sequence[str]) -> "Dataset":
        missing = set(columns) - set(self.variables)
        if missing:
            raise KeyError(f"Unknown columns: {sorted(missing)}")
        rows = [{key: row.get(key) for key in columns} for row in self.records]
        return self._derive(rows, {key: self.variables[key] for key in columns},
                            {"operation": "select", "columns": list(columns)})

    def filter(self, predicate: Callable[[Mapping[str, Any]], bool], *, description: str) -> "Dataset":
        rows = [row for row in self.records if predicate(row)]
        if not rows:
            raise ValueError("Filter removed every row")
        return self._derive(rows, self.variables,
                            {"operation": "filter", "description": description,
                             "rows_before": len(self.records), "rows_after": len(rows)})

    def convert_unit(self, column: str, target_unit: str, factor: float, offset: float = 0.0) -> "Dataset":
        """Convert with an explicitly supplied affine map: target = value*factor+offset."""
        if column not in self.variables:
            raise KeyError(column)
        source_unit = self.variables[column].unit
        rows = deepcopy(self.records)
        for row in rows:
            value = row.get(column)
            if value is not None:
                row[column] = float(value) * factor + offset
        variables = dict(self.variables)
        old = variables[column]
        variables[column] = Variable(old.name, target_unit, old.role, old.description)
        return self._derive(rows, variables, {"operation": "unit_conversion", "column": column,
                            "from": source_unit, "to": target_unit, "factor": factor, "offset": offset})

    def normalize(self, columns: Sequence[str], *, method: str = "zscore",
                  parameters: Mapping[str, Mapping[str, float]] | None = None
                  ) -> tuple["Dataset", dict[str, dict[str, float]]]:
        """Normalize numeric columns. Pass fitted parameters to transform validation data."""
        if method not in {"zscore", "minmax"}:
            raise ValueError("method must be 'zscore' or 'minmax'")
        params: dict[str, dict[str, float]] = {}
        rows = deepcopy(self.records)
        for column in columns:
            if column not in self.variables:
                raise KeyError(column)
            vals = [float(r[column]) for r in rows if r.get(column) is not None]
            if not vals:
                raise ValueError(f"No numeric values in {column}")
            if parameters is not None:
                p = dict(parameters[column])
            elif method == "zscore":
                mean = sum(vals) / len(vals)
                scale = (sum((v-mean)**2 for v in vals) / len(vals)) ** 0.5
                p = {"center": mean, "scale": scale or 1.0}
            else:
                low, high = min(vals), max(vals)
                p = {"min": low, "scale": (high-low) or 1.0}
            params[column] = p
            for row in rows:
                if row.get(column) is not None:
                    if method == "zscore":
                        row[column] = (float(row[column])-p["center"])/p["scale"]
                    else:
                        row[column] = (float(row[column])-p["min"])/p["scale"]
        derived = self._derive(rows, self.variables,
                    {"operation": "normalize", "method": method, "columns": list(columns), "parameters": params})
        return derived, params

    def to_xy(self, input_columns: Sequence[str], target_columns: Sequence[str]) -> tuple[list[list[float]], list[list[float]]]:
        """Create numeric matrices; does not shuffle or split data."""
        required = list(input_columns) + list(target_columns)
        missing = set(required) - set(self.variables)
        if missing:
            raise KeyError(f"Unknown columns: {sorted(missing)}")
        x, y = [], []
        for index, row in enumerate(self.records):
            try:
                x.append([float(row[c]) for c in input_columns])
                y.append([float(row[c]) for c in target_columns])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Non-numeric or missing training value at row {index}: {exc}") from exc
        return x, y

    def _derive(self, records: list[dict[str, Any]], variables: dict[str, Variable], event: dict[str, Any]) -> "Dataset":
        return Dataset(self.name, records, variables, self.metadata, self.history + [event])
