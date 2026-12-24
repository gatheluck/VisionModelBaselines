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

    def test_power(self):
        import numpy as np
        from downstream import parameter_plane as plane
        self.assertTrue(hasattr(plane, "power_law"))
        s = np.random.default_rng(7).lognormal(size=46)
        x = np.sort(s**2)
        candidates = []
        for i in range(37):
            z = x[i:]/x[i]
            a = 1/np.log(z).mean()
            cdf = 1-z**(-a)
            lo = np.arange(len(z))/len(z)
            candidates.append((max(abs(cdf-lo)), max(max(cdf-lo), max(lo+1/len(z)-cdf)), 1+a))
        for mode, index in [("left",0), ("two_sided",1), ("fixed",None)]:
            a = (candidates[-1] if index is None else min(candidates,key=lambda r:r[index]))[2]
            np.testing.assert_allclose(plane.power_law(s, mode), [a,a*np.log10(x[-1])])
        for bad in (s[:31], -s, np.ones(32), s*float("nan"), s[:,None],
                    np.r_[s, -1], np.r_[s, np.nan]):
            with self.assertRaises(ValueError):
                plane.power_law(bad, "left")
        with self.assertRaises(ValueError):
            plane.power_law(s, "unknown")

    def test_augmented(self):
        from downstream import parameter_plane as plane
        self.assertTrue(hasattr(plane, "power_report"))
        rows = plane._rows(plane.DATA, "plane_ranks", 104)
        panel = {r["model"]:(10+float(r["log_effective_rank"]),float(r["log_stable_rank"]))
                 for r in rows}
        expected = plane.report()
        actual = plane.power_report(panel)
        for mode in ("global","local"):
            for task in ("imagenet","ade20k","coco","nyuv2","ssv2"):
                reference = expected[mode][task]
                for column, key in zip(("alpha","weighted"),plane.RANKS):
                    self.assertAlmostEqual(actual[mode][task][column],reference[key]-reference["parameters"])
        panel.pop(rows[0]["model"])
        with self.assertRaises(ValueError):
            plane.power_report(panel)
