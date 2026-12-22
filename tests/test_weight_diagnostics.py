"""Regression tests for nearest checkpoints and nested pair predictions."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires numpy")
class WeightDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        from downstream import weight_diagnostics
        self.w = weight_diagnostics

    def test_own_run_and_epoch(self):
        values = np.array([[1, 1], [1, 2], [1, 3], [10, 1], [10, 2], [10, 3.]])
        runs = [0, 0, 0, 1, 1, 1]
        got = self.w.neighbour_rates(values, runs)
        self.assertEqual(got["own_run"], 1.)
        reverse = self.w.neighbour_rates(values, [0, 1, 2, 0, 1, 2])
        self.assertEqual(reverse["own_run"], 0.)
        unit = np.vstack([np.eye(3), 2 * np.eye(3)])
        rates = self.w.neighbour_rates(unit, runs, [100, 200, 300] * 2)
        self.assertEqual(rates, {"same_epoch": 1., "own_run": 0.})

    def test_pairs(self):
        x = np.arange(9.)[:, None]
        y = np.column_stack([x, -x, x * 2, x + 100])
        result = self.w.nested_pairs(x, y)
        self.assertEqual(result["pairs"], 36)
        self.assertEqual(result["concordance"], [1.] * 4)
        self.assertAlmostEqual(result["mean"], 1.)
        self.assertEqual(self.w.nested_pairs(x * 8 + 2, y), result)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            self.w.nested_pairs(np.ones((24, 4)), np.eye(24, 4))
        with self.assertRaises(ValueError):
            self.w.neighbour_rates(np.zeros((2, 2)), [1, 2])
        with self.assertRaises(ValueError):
            self.w.neighbour_rates(np.eye(4), [1, 2])

    def test_reference_nested_grid(self):
        x = np.random.default_rng(0).normal(size=(24, 37))
        y = np.random.default_rng(10).normal(size=(24, 4))
        scores = self.w.nested_pairs(x, y)
        np.testing.assert_allclose(np.array(scores["concordance"]) * 276, [135, 128, 105, 154])

    def test_summary_groups(self):
        run = np.repeat(np.arange(24), 3)
        g = np.tile(run[:, None], (1, 121)).astype(float)
        f = np.tile(np.arange(72)[:, None] % 3, (1, 120)).astype(float)
        g[:, 0] = f[:, 0]
        got = self.w.summary_rates(g, f, run)
        self.assertEqual(got["balance"], 1.)
        self.assertEqual(got["function"], 0.)
        self.assertEqual(got["residual"], 0.)
        self.assertEqual(got["combined"], 0.)
        with self.assertRaises(ValueError):
            self.w.summary_rates(g[:, :-1], f, run)
