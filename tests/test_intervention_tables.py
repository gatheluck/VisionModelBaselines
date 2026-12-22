"""Verify Tables 43-45 with independent ranks, ties and subsets."""
import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
class InterventionTables(unittest.TestCase):
    def test_rank_before_rounding_on_common_population(self):
        from downstream.intervention_tables import compare
        x = dict(a=1.001, b=1.002, c=3., d=4.)
        y = dict(a=1., b=2., c=2., d=0.)
        z = dict(a=1., b=2., c=3.)
        raw, std = compare(x, y, z)
        self.assertAlmostEqual(raw, 1.)
        self.assertAlmostEqual(std, 3**.5 / 2)
        for bad in [dict(a=1., b=1.), dict(x, a=float("nan")), dict(z, e=4.)]:
            with self.assertRaises(ValueError):
                compare(x, y, bad)

    def test_archive(self):
        import csv
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "docs/arxiv54/interventions.csv"
        self.assertTrue(path.is_file())
        with path.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({(r["task"], r["condition"]) for r in rows}), 78)
        rows = {(r['task'],r['condition']):r for r in rows}
        self.assertEqual(rows['ade','center']['SwAV'], '24.88')
        self.assertEqual(rows['nyu','sgd_raw']['SimCLR v1'], '0.938')
        self.assertEqual(rows['ssv2','std']['rho_raw'], '0.71')

    def test_remove_four_exactly(self):
        from downstream.intervention_tables import removal
        import csv
        from pathlib import Path
        folder = Path(__file__).resolve().parents[1] / "docs/arxiv54"
        def values(name):
            with (folder / (name + ".csv")).open() as f:
                return {r["method"]: float(r["ade20k"]) for r in csv.DictReader(f)
                        if r["epochs"] == "300"}
        raw, std = values('raw'), values('controlled')
        report = removal(raw, std)
        self.assertEqual(report["other_subsets"], 35959)
        self.assertAlmostEqual(report["without_four"], .96223316913)
        self.assertAlmostEqual(report["best_other"], .95292829776)
        self.assertEqual(report["matching_or_better"], 0)
        with self.assertRaises(ValueError):
            removal(raw, {})
