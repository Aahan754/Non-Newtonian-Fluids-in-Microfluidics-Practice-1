import tempfile
import unittest
from pathlib import Path
from data_tools.haase_2017 import parse_comsol_csv, tube_conditions_from_name, load_tube_slip_csv


class HaaseReaderTests(unittest.TestCase):
    def test_parse_comsol_metadata_and_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            path.write_text(
                '% Model,test.mph\n% Version,COMSOL 5.2\n% Nodes,2\n% r,Height\n'
                '0.1,0.2\n0.3,0.4\n', encoding="utf-8"
            )
            metadata, rows = parse_comsol_csv(path)
            self.assertEqual(metadata["Version"], "COMSOL 5.2")
            self.assertEqual(rows, [(0.1, 0.2), (0.3, 0.4)])

    def test_filename_conditions(self):
        conditions = tube_conditions_from_name("b_L001to1000_e050_nn125_highres.csv")
        self.assertEqual(conditions["porosity_epsilon"], 0.5)
        self.assertEqual(conditions["power_law_index_n"], 1.25)
        self.assertEqual(conditions["resolution_label"], "highres")

    def test_coordinate_resets_are_preserved_as_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b_L001to1000_e050_nn100.csv"
            path.write_text(
                "% Nodes,4\n% r,Height\n0.1,0.01\n0.2,0.02\n"
                "0.1,0.03\n0.2,0.04\n", encoding="utf-8"
            )
            rows = load_tube_slip_csv(path)
            self.assertEqual([r["segment_id"] for r in rows], [0, 0, 1, 1])

    def test_unknown_conditions_are_not_guessed(self):
        conditions = tube_conditions_from_name("b_L001to1000_e025.csv")
        self.assertEqual(conditions["porosity_epsilon"], 0.25)
        self.assertNotIn("power_law_index_n", conditions)


if __name__ == "__main__":
    unittest.main()
