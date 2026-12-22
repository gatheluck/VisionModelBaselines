"""Exercise Appendix H on synthetic runs with known ordering."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class CheckpointReport(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(410)
        self.scores = self.rng.normal(size=(24, 4))

    def test_epoch_cli(self):
        panel = np.tile(np.eye(3, 128), (24, 1, 1))
        runs = np.repeat(np.eye(24, 128)[:, None], 3, axis=1)
        arrays = {f"{variant}_{size}": a for variant, a in
                  (("published", panel), ("equalized", runs))
                  for size in ("200M", "1B", "3B")}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "epoch.npz"
            np.savez(path, **arrays)
            output = subprocess.run([sys.executable, "-m", "downstream.checkpoint_report",
                                     str(path), "--table", "46"], capture_output=True, text=True)
            self.assertEqual(output.returncode, 0, output.stderr)
            rows = json.loads(output.stdout)
        self.assertEqual(set(rows), set(arrays))
        for name, row in rows.items():
            clock = name.startswith("published")
            self.assertEqual(row["same_epoch"], float(clock))
            self.assertEqual(row["own_run"], float(not clock))
            self.assertAlmostEqual(row["accuracy"], 1 if clock else 1 / 3)
            # Each centered epoch axis has eigenvalue 23, with penalty 2/3.
            gap = 100 * 23 / (23 + 2 / 3) if clock else 0
            np.testing.assert_allclose(row["mean_epochs"], [200 - gap, 200, 200 + gap],
                                       atol=1e-10)

    def test_summary_blocks(self):
        from downstream.checkpoint_report import report
        balance = self.rng.normal(size=(72, 121))
        function = self.rng.normal(size=(72, 120))
        # Encode the target in the residual and all effective ranks at epoch 300.
        value = np.arange(24, dtype=float) ** 2
        balance[2::3, 0] = value
        function[2::3, :] = value[:, None]
        scores = np.outer(value, [1, 2, -3, 4])
        rows = report(dict(balance=balance, function=function, scores=scores), 48)
        self.assertEqual({k: v["coordinates"] for k, v in rows.items()},
                         dict(balance=121, function=120, combined=241,
                              mean_log_effective_rank=1, residual=1))
        for name in ("residual", "mean_log_effective_rank"):
            self.assertAlmostEqual(rows[name]["mean"], 1)
            self.assertGreater(rows[name]["rho"], .999)
        self.assertLess(rows["balance"]["mean"], 1)
        self.assertNotEqual(rows["balance"]["own_run"], rows["function"]["own_run"])

    def test_nested_refits(self):
        from downstream.checkpoint_report import nested_row
        from downstream.weight_diagnostics import nested_pairs
        x, y = self.rng.normal(size=(9, 5)), self.scores[:9]
        row = nested_row(x, y)
        self.assertEqual(row["pairs"], 36)
        self.assertEqual(row["concordance"], nested_pairs(x, y)["concordance"])
        drops = [nested_pairs(np.delete(x, i, 0), np.delete(y, i, 0))["mean"] for i in range(9)]
        self.assertGreater(row["se"], .01)
        self.assertAlmostEqual(row["se"], np.sqrt(8) * np.std(drops))

    def test_cosine_and_profile_on_last_checkpoint(self):
        from downstream.checkpoint_report import embedding_row
        from downstream.weight_uncertainty import compare_embeddings
        x = self.rng.normal(size=(7, 3, 8))
        x[:, 1] = x[:, 0] * 3
        y = self.scores[:7]
        row = embedding_row(x, y)
        self.assertGreaterEqual(row["own_run"], 2 / 3)
        ref = compare_embeddings(x[:, 2], x[:, 0], y)["first"]
        np.testing.assert_allclose([row["mean"], row["rho"]], ref["estimate"])
        np.testing.assert_allclose([row["se"], row["rho_se"]], ref["se"])

    def test_bad_panels(self):
        from downstream.checkpoint_report import report
        arrays = {"scores": self.scores}
        for size in ("200M", "1B", "3B"):
            arrays["published_" + size] = self.rng.normal(size=(24, 3, 128))
        for name, width in (("spectra", 1200), ("log_ln", 50), ("global_norm", 1)):
            arrays[name] = self.rng.normal(size=(24, width))
        for name, value in (("scores", self.scores[:23]), ("global_norm", np.ones((24, 2))),
                            ("log_ln", np.full((24, 50), np.inf)),
                            ("published_1B", np.ones((72, 128)))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                report({**arrays, name: value}, 47)
        with self.assertRaisesRegex(ValueError, "equalized_200M"):
            report(arrays, 49)
        with self.assertRaises(ValueError):
            report(arrays, 50)

    def test_null_draws(self):
        from unittest.mock import patch
        from downstream import checkpoint_report as ck

        data = dict(scores=self.scores, balance=self.rng.normal(size=(72, 121)),
                    function=self.rng.normal(size=(72, 120)))
        with patch.object(ck, "summary_row", side_effect=lambda block, scores:
                          dict(own_run=block.flat[0], mean=block.flat[1], rho=block.flat[2])) as run:
            rows = ck.report(data, 48, null_seed=78)
            self.assertIn("gaussian_null", rows)
            result = rows["gaussian_null"]
            self.assertEqual(run.call_count, 205)
        draws = np.random.default_rng(78).normal(size=(200, 72, 121))
        for i, key in enumerate(("own_run", "mean", "rho")):
            values = draws[:, 0, i]
            self.assertAlmostEqual(result[key]["mean"], np.mean(values))
            self.assertAlmostEqual(result[key]["p95"], np.percentile(values, 95))
        self.assertEqual(result["seed"], 78)
        with self.assertRaises(ValueError):
            ck.report(data, 47, null_seed=78)

    def test_table_panels(self):
        from unittest.mock import patch
        from downstream import checkpoint_report as ck

        arrays = {f"{arm}_{size}": self.rng.normal(size=(24, 3, 128))
                  for arm in ("published", "canonical", "equalized")
                  for size in ("200M", "1B", "3B")}
        inputs = dict(arrays, scores=self.scores, spectra=self.rng.normal(size=(24, 1200)),
                      log_ln=self.rng.normal(size=(24, 50)), global_norm=self.rng.normal(size=(24, 1)))
        with patch.object(ck, "nested_row", side_effect=lambda x, y: (x, y)):
            rows = ck.report(inputs, 47)
            self.assertEqual(set(rows), {"published_1B", "published_200M", "published_3B",
                                         "spectra", "log_ln", "global_norm"})
            for name, (x, scores) in rows.items():
                expected = arrays[name][:, -1] if name in arrays else inputs[name]
                np.testing.assert_array_equal(x, expected)
                np.testing.assert_array_equal(scores, self.scores)
        with patch.object(ck, "embedding_row", side_effect=lambda x, y: x):
            rows = ck.report(inputs, 49)
            self.assertEqual(set(rows), set(arrays))
            for name in rows:
                np.testing.assert_array_equal(rows[name], arrays[name])
