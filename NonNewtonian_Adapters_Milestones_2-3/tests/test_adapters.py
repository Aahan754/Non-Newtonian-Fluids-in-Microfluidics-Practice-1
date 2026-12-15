import tempfile
import unittest
from pathlib import Path
from data_tools.haase_adapters import (
    load_haase_tube_dataset, load_haase_bubble_dataset,
    load_haase_tube_directory, load_haase_bubble_directory,
)
from data_tools.rheology import load_rheology_table
from data_tools.comsol import load_comsol_table


BASE = Path(__file__).resolve().parents[1]


class AdapterIntegrationTests(unittest.TestCase):
    def test_real_tube_file_adapts_and_preserves_segments(self):
        folder = BASE / "data/external/haase_2017/MaximumSlipTubeFlow"
        ds = load_haase_tube_dataset(folder / "b_L001to1000_e050_nn12.csv")
        self.assertGreater(len(ds.records), 0)
        self.assertIn("segment_id", ds.columns)
        self.assertIn("power_law_index_n", ds.columns)
        self.assertEqual(ds.records[0]["power_law_index_n"], 0.12)
        self.assertTrue(any(r["slip_length_over_radius"] < 0 for r in ds.records))

    def test_real_bubble_file_adapts_and_preserves_sheets(self):
        folder = BASE / "data/external/haase_2017/NonNewtonianFlowBubbleMattress"
        ds = load_haase_bubble_dataset(folder / "Carreau_50um_XG_01wt_Jeff.xlsx")
        self.assertGreater(len(ds.records), 0)
        self.assertIn("source_sheet", ds.columns)
        self.assertEqual(ds.variables["pressure_gradient_pa_per_m"].unit, "Pa/m")
        self.assertTrue(all(r["source_sheet"] for r in ds.records))

    def test_directory_loaders_keep_each_physical_case_separate(self):
        base = BASE / "data/external/haase_2017"
        tube = load_haase_tube_directory(base / "MaximumSlipTubeFlow")
        bubble = load_haase_bubble_directory(base / "NonNewtonianFlowBubbleMattress")
        self.assertEqual(len(tube), 20)
        self.assertEqual(len(bubble), 6)
        self.assertTrue(all(ds.metadata["fluid_model"] == "power-law" for ds in tube))
        self.assertTrue(all(ds.metadata["fluid_model"] == "Carreau" for ds in bubble))

    def test_rheology_loader_requires_explicit_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rheo.tsv"
            path.write_text("Shear rate [1/s]\tShear stress [Pa]\n1.0\t2.0\n", encoding="utf-8")
            ds = load_rheology_table(path,
                column_map={"Shear rate [1/s]": "shear_rate", "Shear stress [Pa]": "shear_stress"},
                units={"shear_rate": "1/s", "shear_stress": "Pa"})
            self.assertEqual(ds.records[0]["shear_rate"], 1.0)

    def test_rheology_loader_supports_whitespace_and_comment_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rheology.txt"
            path.write_text(
                "# Instrument: MCR 502\n"
                "ShearRate ShearStress Viscosity Status\n"
                "0.1 0.25 2.5 OK\n"
                "1.0 1.2 1.2 VALID\n",
                encoding="utf-8",
            )
            ds = load_rheology_table(
                path,
                column_map={
                    "ShearRate": "shear_rate",
                    "ShearStress": "shear_stress",
                    "Viscosity": "viscosity",
                    "Status": "instrument_status",
                },
                units={
                    "shear_rate": "1/s",
                    "shear_stress": "Pa",
                    "viscosity": "Pa.s",
                    "instrument_status": "category",
                },
            )
            self.assertEqual(ds.records[0]["instrument_status"], "OK")
            self.assertEqual(ds.records[1]["viscosity"], 1.2)
            self.assertEqual(ds.metadata["source_delimiter"], "whitespace")

    def test_comsol_adapter_retains_field_name_and_units(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "field.txt"
            path.write_text("% Version,COMSOL 6.0\n% Nodes,2\nX Y u (m/s)\n0 0 0\n1 0.5 1e-6\n", encoding="utf-8")
            ds = load_comsol_table(path)
            self.assertIn("u (m/s)", ds.columns)
            self.assertEqual(ds.variables["u (m/s)"].unit, "m/s")
            self.assertEqual(ds.variables["X"].role, "coordinate")
            self.assertEqual(ds.metadata["comsol_metadata"]["Nodes"], "2")

    def test_real_h2o_comsol_export_parses_comment_header_and_length_unit(self):
        path = BASE / "data/external/comsol/H2O_100x096.txt"
        if not path.exists():
            self.skipTest("Real COMSOL source export is not mounted in this environment")
        ds = load_comsol_table(path)
        self.assertEqual(len(ds.records), 3116)
        self.assertEqual(ds.variables["X"].unit, "mm")
        self.assertEqual(ds.variables["Y"].unit, "mm")
        self.assertEqual(ds.variables["u (m/s)"].unit, "m/s")
        self.assertEqual(ds.metadata["comsol_metadata"]["Version"], "COMSOL 6.0.0.405")
        self.assertEqual(ds.metadata["comsol_metadata"]["Dimension"], "2")


if __name__ == "__main__":
    unittest.main()
