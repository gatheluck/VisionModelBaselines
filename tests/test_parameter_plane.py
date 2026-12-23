"""Test model-size controls against independent family-held-out fits."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
class Plane(unittest.TestCase):
    def test_predictions(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.parameter_plane"))
        from downstream.parameter_plane import report
        result = report()
        for mode, task, base, count in [
                ("global", "ade20k", .721359, .846495),
                ("global", "nyuv2", .716601, .804673),
                ("local", "ade20k", .743599, .878132),
                ("local", "nyuv2", .772376, .813392)]:
            row = result[mode][task]
            self.assertAlmostEqual(row["agreement"], base, places=5)
            self.assertAlmostEqual(row["parameters"], count, places=5)
        for name, delta in zip(["supervised", "vssl", "both"], [-.013842, .001833, -.185983]):
            self.assertAlmostEqual(result["omit"][name], delta, places=5)
        for mode, exp in [("global", (-.000971, -.001600)), ("local", (.000807, .003282))]:
            for field, expected in zip(["log_effective_rank", "log_stable_rank"], exp):
                rows = result[mode].values()
                self.assertAlmostEqual(max(r[field]-r["parameters"] for r in rows), expected, places=5)
            self.assertEqual(result[mode]["coco"]["n"], 102)

    def test_alignment(self):
        from downstream.parameter_plane import DATA, report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in DATA.glob("plane*.csv"):
                shutil.copy(path, root)
            path = root / "plane_ranks.csv"
            lines = path.read_text().splitlines()
            for pos, value in [(0, "VAE"), (1, "0"), (1, "1.1"), (2, "nan"), (2, "-inf"), (3, "0.1")]:
                fields = lines[1].split(",")
                fields[pos] = value
                path.write_text("\n".join([lines[0], ",".join(fields), *lines[2:]]))
                with self.assertRaisesRegex(ValueError, "finite log" if pos >= 2 else "."):
                    report(root)
