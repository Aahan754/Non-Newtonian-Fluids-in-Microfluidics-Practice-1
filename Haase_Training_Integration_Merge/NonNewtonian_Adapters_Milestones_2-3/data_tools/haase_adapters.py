"""Common Dataset wrappers for Haase's distinct Carreau and power-law cases."""
from __future__ import annotations
from pathlib import Path
from .dataset import Dataset, Variable
from .haase_2017 import load_tube_slip_csv, load_bubble_mattress_xlsx


def load_haase_tube_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    records = load_tube_slip_csv(path)
    variables = {
        "source_filename": Variable("source_filename", role="metadata"),
        "row_index": Variable("row_index", role="metadata"),
        "segment_id": Variable("segment_id", role="condition", description="Sweep segment; coordinate resets are retained."),
        "length_over_radius": Variable("length_over_radius", "1", "input", "Dimensionless L/R."),
        "slip_length_over_radius": Variable("slip_length_over_radius", "1", "target", "Dimensionless b/R."),
        "comsol_version": Variable("comsol_version", role="metadata"),
        "comsol_model": Variable("comsol_model", role="metadata"),
        "comsol_export_date": Variable("comsol_export_date", role="metadata"),
        "resolution_label": Variable("resolution_label", role="condition"),
    }
    for key in ("porosity_epsilon", "power_law_index_n"):
        if key in records[0]:
            variables[key] = Variable(key, "1", "condition", "Parsed only when explicitly encoded in source filename.")
    return Dataset(path.stem, records, variables, {
        "source_file": path.name,
        "source_family": "Haase 2017 maximum-slip tube flow",
        "fluid_model": "power-law",
        "source_format": "COMSOL CSV export",
        "physical_problem": "dimensionless slip length in a periodically patterned tube",
        "interpretation_note": "Keep separate from Carreau bubble-mattress data.",
    })


def load_haase_bubble_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    records = load_bubble_mattress_xlsx(path)
    variables = {
        "source_filename": Variable("source_filename", role="metadata"),
        "source_sheet": Variable("source_sheet", role="condition", description="Original worksheet label, preserved verbatim."),
        "row_index": Variable("row_index", role="metadata"),
        "source_header_1": Variable("source_header_1", role="metadata"),
        "source_header_2": Variable("source_header_2", role="metadata"),
        "source_header_3": Variable("source_header_3", role="metadata"),
        "protrusion_angle_rad": Variable("protrusion_angle_rad", "rad", "input", "Source column alpha; radians as used by the authors' analysis."),
        "average_velocity_m_s": Variable("average_velocity_m_s", "m/s", "target", "Source second data column; original header retained separately."),
        "pressure_gradient_pa_per_m": Variable("pressure_gradient_pa_per_m", "Pa/m", "target", "Source unit N/m^3, equivalent to Pa/m."),
    }
    return Dataset(path.stem, records, variables, {
        "source_file": path.name,
        "source_family": "Haase 2017 bubble mattress",
        "fluid_model": "Carreau",
        "source_format": "Excel workbook",
        "physical_problem": "average flow and pressure-gradient response over a two-dimensional bubble mattress",
        "interpretation_note": "Do not merge with power-law tube data; preserve sheet labels and exact source expressions.",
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
