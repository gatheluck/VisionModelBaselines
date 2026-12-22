"""Measurement regressions for the final LayerNorm and head gradients."""
import unittest

try:
    import torch
    import numpy as np
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch and NumPy")
class ReadoutDiagnostics(unittest.TestCase):
    def setUp(self):
        from downstream import readout_diagnostics
        self.rd = readout_diagnostics

    def test_shifts_use_training_variance_and_lower_median(self):
        from downstream.standardized_readout import fit_channels
        row = torch.tensor([[3., 1., 2., 4.]])
        stats = fit_channels([row, -row])
        scale = (30 + 4e-6) ** .5
        shift = self.rd.shift_vector(stats, "axis")
        torch.testing.assert_close(shift, torch.tensor([0., 0., 10 * scale, 0.]))
        for k in (3, 10, 30):
            u = np.random.default_rng(20261215).standard_normal(4)
            expected = torch.tensor(k * scale * u / np.linalg.norm(u)).float()
            torch.testing.assert_close(self.rd.shift_vector(stats, "dense", k), expected)
        for args in [("none", 10), ("axis", 3), ("dense", -1)]:
            with self.assertRaises(ValueError):
                self.rd.shift_vector(stats, *args)

    def test_layer_norm_uses_token_weighted_mean(self):
        layer = torch.nn.LayerNorm(2, eps=1e-6)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([2., -1.]))
            layer.bias.copy_(torch.tensor([1., -1.]))
        x = torch.tensor([[2., -2.], [1., -1.], [-2., 2.]])
        r = self.rd.layer_norm_report(layer, [x[:2], x[2:]])
        mu = layer(x).mean(0).detach()
        self.assertAlmostEqual(r["offset_gain"], (2/5)**.5, places=6)
        self.assertAlmostEqual(r["residual"], float((mu-layer.bias.detach()).norm()/mu.norm()), places=6)
        self.assertAlmostEqual(r["energy"], 1/9, places=6)

    def test_gradient_ratio_matches_recentered_network(self):
        mean = torch.tensor([3., -1.])
        meter = self.rd.GradientRatio(mean)
        full, centered = [], []
        layer = torch.nn.Linear(2, 2)
        for x in (torch.tensor([[4., 2.]]), torch.tensor([[3., -2.], [5., 0.]])):
            layer.zero_grad()
            d = torch.tensor([2., -1.]).expand(len(x), -1)
            layer(x).backward(d)
            meter.update(layer)
            full.append(layer.weight.grad.clone())
            layer.zero_grad()
            layer(x-mean).backward(d)
            centered.append(layer.weight.grad.clone())
        expected = torch.stack(centered).norm(dim=0) / torch.stack(full).norm(dim=0)
        torch.testing.assert_close(meter.ratios().float(), expected)

    def test_one_by_one_small_column_and_invalid_gradient(self):
        layer = torch.nn.Conv2d(2, 3, 1)
        meter = self.rd.GradientRatio(torch.tensor([2., 0.]))
        with self.assertRaises(ValueError):
            meter.ratios()
        x = torch.tensor([[[[2.]], [[4.]]]])
        layer(x).sum().backward()
        meter.update(layer)
        r = meter.report()
        self.assertEqual(r["small_columns"], 1)
        self.assertEqual(r["small_fraction"], .5)
        self.assertEqual(r["median"], .5)
        layer.weight.grad.fill_(float("nan"))
        with self.assertRaises(ValueError):
            meter.update(layer)
        self.assertEqual(r, meter.report())

    def test_zero_gradient_is_missing(self):
        layer = torch.nn.Linear(2, 1)
        meter = self.rd.GradientRatio(torch.tensor([1., 0.]))
        layer(torch.tensor([[0., 0.]])).sum().backward()
        meter.update(layer)
        with self.assertRaises(ValueError):
            meter.ratios()
        layer.zero_grad()
        layer(torch.tensor([[0., 1.]])).sum().backward()
        meter.update(layer)
        r = meter.report()
        self.assertEqual(r["zero_columns"], 1)
        self.assertEqual(r["zero_coordinates"], 1)
        self.assertEqual(r["median"], 1.)
        self.assertEqual(r["small_fraction"], 0.)

    def test_invalid_layer_norm(self):
        layer = torch.nn.LayerNorm(2)
        with torch.no_grad():
            layer.weight[0] = 0
        with self.assertRaises(ValueError):
            self.rd.layer_norm_report(layer, [torch.ones(3, 2)])

    def test_method_population_is_unweighted(self):
        rows = {str(i): dict(median=i / 32, small_fraction=(i % 2))
                for i in range(32)}
        r = self.rd.population(rows)
        self.assertEqual(r["median"], 15.5 / 32)
        self.assertEqual(r["small_percent"], 50)
        self.assertEqual((r["minimum"], r["maximum"]), (0, 31/32))
        rows.pop("0")
        with self.assertRaises(ValueError):
            self.rd.population(rows)
