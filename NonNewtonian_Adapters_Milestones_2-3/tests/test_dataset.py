import unittest
from data_tools.dataset import Dataset, Variable

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.ds = Dataset("toy", [{"x": 0.0, "u": 2.0}, {"x": 1.0, "u": 4.0}],
                          {"x": Variable("x", "mm", "coordinate"), "u": Variable("u", "m/s", "target")})

    def test_filter_does_not_mutate_source(self):
        out = self.ds.filter(lambda r: r["x"] > 0, description="x positive")
        self.assertEqual(len(out.records), 1)
        self.assertEqual(len(self.ds.records), 2)

    def test_unit_conversion_is_explicit_and_tracked(self):
        out = self.ds.convert_unit("x", "m", 0.001)
        self.assertAlmostEqual(out.records[1]["x"], 0.001)
        self.assertEqual(out.variables["x"].unit, "m")
        self.assertEqual(out.history[-1]["operation"], "unit_conversion")

    def test_normalization_returns_fit_parameters(self):
        out, params = self.ds.normalize(["u"])
        self.assertAlmostEqual(out.records[0]["u"], -1.0)
        self.assertIn("u", params)

    def test_xy_export(self):
        x, y = self.ds.to_xy(["x"], ["u"])
        self.assertEqual(x, [[0.0], [1.0]])
        self.assertEqual(y, [[2.0], [4.0]])

if __name__ == "__main__":
    unittest.main()
