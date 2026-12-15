"""Adapters that expose Haase et al. (2017) data through the common Dataset API."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
from .dataset import Dataset, Variable
from .haase_2017 import load_tube_slip_csv, load_bubble_mattress_xlsx


def load_haase_tube_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    records = load_tube_slip_csv(path)
    variables = {
        "source_filename": Variable("source_filename", role="metadata"),
        "row_index": Variable("row_index", role="metadata"),
        "segment_id": Variable("segment_id", role="condition", description="Sweep segment; coordinate resets are retained."),
        "length_over_radius": Variable("length_over_radius", "1", "input", "Dimensionless L/R; semantic mapping documented by companion MATLAB script."),
        "slip_length_over_radius": Variable("slip_length_over_radius", "1", "target", "Dimensionless b/R; semantic mapping documented by companion MATLAB script."),
        "comsol_version": Variable("comsol_version", role="metadata"),
        "comsol_model": Variable("comsol_model", role="metadata"),
        "comsol_export_date": Variable("comsol_export_date", role="metadata"),
        "resolution_label": Variable("resolution_label", role="condition"),
    }
    for key in ("porosity_epsilon", "power_law_index_n"):
        if key in records[0]:
            variables[key] = Variable(key, "1", "condition", "Parsed only when explicitly encoded in source filename.")
    return Dataset(path.stem, records, variables, {
        "source_file": path.name, "source_family": "Haase 2017 maximum-slip tube flow",
        "fluid_model": "power-law", "source_format": "COMSOL CSV export",
        "interpretation_note": "Dimensionless quantities; do not merge with bubble-mattress outputs."
    })


def load_haase_bubble_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    records = load_bubble_mattress_xlsx(path)
    variables = {
        "source_filename": Variable("source_filename", role="metadata"),
        "source_sheet": Variable("source_sheet", role="condition", description="Original worksheet name; preserved verbatim."),
        "row_index": Variable("row_index", role="metadata"),
        "protrusion_angle_rad": Variable("protrusion_angle_rad", "rad", "input", "Column alpha; interpretation from accompanying MATLAB analysis."),
        "average_velocity_m_s": Variable("average_velocity_m_s", "m/s", "target", "Column uav; interpretation from accompanying MATLAB analysis."),
        "pressure_gradient_pa_per_m": Variable("pressure_gradient_pa_per_m", "Pa/m", "target", "Source expression has units N/m^3; retained as pressure-gradient quantity per existing reader documentation."),
    }
    return Dataset(path.stem, records, variables, {
        "source_file": path.name, "source_family": "Haase 2017 bubble mattress",
        "fluid_model": "Carreau", "source_format": "Excel workbook",
        "interpretation_note": "Separate physical system from tube-flow power-law data."
    })


def load_haase_tube_directory(directory: str | Path) -> list[Dataset]:
    paths = sorted(Path(directory).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No tube-flow CSV files found in {directory}")
    return [load_haase_tube_dataset(path) for path in paths]


def load_haase_bubble_directory(directory: str | Path) -> list[Dataset]:
    paths = sorted(Path(directory).glob("*.xlsx"))
    if not paths:
        raise FileNotFoundError(f"No bubble-mattress XLSX files found in {directory}")
    return [load_haase_bubble_dataset(path) for path in paths]
