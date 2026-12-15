import tempfile
import unittest
from pathlib import Path
from openpyxl import Workbook
from data_tools.haase_2017 import load_bubble_mattress_xlsx, load_tube_slip_csv
from data_tools.haase_adapters import load_haase_bubble_dataset, load_haase_tube_dataset

class HaaseAdapterTests(unittest.TestCase):
    def test_bubble_headers_and_sheet_labels_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"Carreau_sample.xlsx"
            w=Workbook(); s=w.active; s.title="1e-05_water"
            s.append(["alpha","intop1(u)/intop1(1) (m/s)","dp expression (N/m^3)"])
            s.append([0.2,1e-5,-10.0]); w.save(p)
            records=load_bubble_mattress_xlsx(p)
            self.assertEqual(records[0]["source_sheet"],"1e-05_water")
            self.assertEqual(records[0]["source_header_2"],"intop1(u)/intop1(1) (m/s)")
            ds=load_haase_bubble_dataset(p)
            self.assertEqual(ds.variables["pressure_gradient_pa_per_m"].unit,"Pa/m")

    def test_tube_adapter_has_separate_problem_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"b_L001to1000_e050_nn100.csv"
            p.write_text("% Nodes,2\n% r,Height\n0.1,0.01\n0.2,0.02\n")
            ds=load_haase_tube_dataset(p)
            self.assertEqual(ds.metadata["fluid_model"],"power-law")
            self.assertEqual(ds.records[0]["power_law_index_n"],1.0)

if __name__=="__main__": unittest.main()
