"""Frozen-feature experiments for the revised readout comparison."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class ReadoutTests(unittest.TestCase):
    def setUp(self):
        from downstream import standardized_readout as rd
        self.rd = rd

    def test_population_and_training_split(self):
        part = torch.tensor([[[1., 7.], [2., 7.]]])
        other = torch.tensor([[[3., 7.], [4., 7.], [5., 7.]]])
        stats = self.rd.fit_channels([part.half(), other.half()])
        self.assertEqual(stats.count, 5)
        self.assertEqual(stats.mean.tolist(), [3., 7.])
        self.assertEqual(stats.variance.tolist(), [2., 0.])
        out = stats.apply(torch.tensor([[5., 8.]]))
        torch.testing.assert_close(out, torch.tensor([[2 / (2.000001 ** .5), 1000.]]))
        self.assertEqual(stats.mean.tolist(), [3., 7.])

    def test_counts_before_regularization(self):
        x = torch.tensor([[0., 1e-3, 5e-3, .1]], dtype=torch.double)
        stats = self.rd.fit_channels([x, -x])
        self.assertEqual(stats.low_variance(), {1e-8: 1, 1e-6: 2, 1e-4: 3})

    def test_invalid_streams(self):
        for batches in ([], [torch.zeros(0, 2)], [torch.ones(2, 2), torch.ones(1, 3)],
                        [torch.tensor([[float("inf")]])], [torch.ones(2, 2, requires_grad=True)]):
            with self.assertRaises(ValueError):
                self.rd.fit_channels(batches)

    def test_interventions(self):
        x = torch.tensor([[2., 1., 3.], [4., 1., 7.]])
        stats = self.rd.fit_channels([x])
        torch.testing.assert_close(stats.apply(x, "center"), x - x.mean(0))
        torch.testing.assert_close(stats.apply(x, "scale"), x / (x.var(0, unbiased=False) + 1e-6).sqrt())
        torch.testing.assert_close(stats.apply(x, "rms"), x / x.square().mean().sqrt())
        reflected = stats.apply(x, "householder")
        torch.testing.assert_close(reflected @ reflected.T, x @ x.T)
        torch.testing.assert_close(reflected.mean(0), torch.tensor([35.**.5, 0., 0.]))
        with self.assertRaises(ValueError):
            stats.apply(x, "centered-bad")

    def test_paired_initialization_and_sgd(self):
        base = torch.nn.Linear(3, 2)
        probe = self.rd.ImageNetReadouts(base)
        x = torch.tensor([[2., 1., 5.], [4., 3., 8.], [6., 4., 2.]])
        target = torch.tensor([0, 1, 0])
        unit = torch.nn.functional.normalize(x)
        def bn(t):
            return (t - t.mean(0)) / (t.var(0, unbiased=False) + 1e-6).sqrt()
        inputs = [unit, bn(x), bn(unit)]
        out = probe(x)
        self.assertEqual(list(out), ["l2", "bn", "l2bn"])
        opt, scheduler = probe.optimization(1)
        self.assertEqual(len(opt.param_groups[0]["params"]), 6)
        self.assertEqual(opt.param_groups[0]["momentum"], .9)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .1)
        before = base.weight.detach().clone()
        probe.loss(out, target).backward()
        opt.step()
        for key, z in zip(out, inputs):
            torch.testing.assert_close(out[key], base(z))
            grad = (base(z).softmax(1) - torch.nn.functional.one_hot(target, 2)).T @ z / 3
            torch.testing.assert_close(probe.heads[key].weight, before - .1 * grad)
        for _ in range(50):
            scheduler.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .05)
        probe.eval()
        self.assertEqual(probe(x[:1])["bn"].shape, (1, 2))
        torch.testing.assert_close(probe(x[:1])["bn"], probe(x)["bn"][:1])

    def test_frozen_raw_only(self):
        for x in (torch.ones(3, 2), torch.eye(2), torch.zeros(2, 2),
                  torch.ones(3, 2, requires_grad=True), torch.randn(3, 2).half()):
            with self.assertRaises(ValueError):
                self.rd.ImageNetReadouts(torch.nn.Linear(2, 3))(x)

    def test_paired_training_update(self):
        stats = self.rd.fit_channels([torch.tensor([[1., 2.], [2., 4.]])])
        features = torch.tensor([[1., 2.], [2., 4.]])
        labels = torch.tensor([0, 1])
        original = torch.nn.Linear(2, 2)
        expected = torch.nn.functional.cross_entropy(original(features), labels)
        pair = self.rd.ControlledPair(original, stats)
        losses = pair.step(features, labels, torch.nn.functional.cross_entropy)
        torch.testing.assert_close(losses['raw'], expected.detach())
        torch.testing.assert_close(losses['standardize'], torch.nn.functional.cross_entropy(
            original(stats.apply(features)), labels).detach())
        self.assertFalse(torch.equal(pair.heads['raw'].weight, original.weight))
        self.assertEqual(pair.optimizer.param_groups[0]['lr'], .001)
        self.assertEqual(pair.optimizer.param_groups[0]['weight_decay'], .01)

    def test_global_batch_statistics(self):
        from unittest.mock import patch
        dist = torch.distributed
        base = torch.nn.Linear(3, 2)
        reference = self.rd.ImageNetReadouts(base)
        probe = self.rd.ImageNetReadouts(base)
        x = torch.arange(12).reshape(4, 3).float()
        expected = reference(x)
        def gather(blocks, local):
            torch.testing.assert_close(local, x[2:])
            for dest, src in zip(blocks, x.chunk(2)):
                dest.copy_(src)
        with patch.object(dist, "is_initialized", return_value=True), \
             patch.object(dist, "get_rank", return_value=1), \
             patch.object(dist, "get_world_size", return_value=2), \
             patch.object(dist, "all_gather", side_effect=gather):
            actual = probe(x[2:])
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key][2:])
        for key in reference.norms:
            torch.testing.assert_close(probe.norms[key].running_mean, reference.norms[key].running_mean)

    def test_rank_change_full_split(self):
        import csv
        from pathlib import Path
        folder = Path(__file__).resolve().parents[1] / "docs/arxiv54"
        with (folder / "raw.csv").open() as a, (folder / "controlled.csv").open() as b:
            raw, std = list(csv.DictReader(a)), list(csv.DictReader(b))
        result = self.rd.rank_comparison(raw, reversed(std))
        self.assertEqual(list(result), [100, 200, 300])
        panel = result[300]
        for task, expected in zip(("ade20k", "nyuv2", "ssv2"), (.75, .81, .72)):
            self.assertAlmostEqual(panel[task]["rho"], expected, places=2)
        self.assertAlmostEqual(panel["ssv2"]["rho_without_four"], .917, places=3)
        self.assertAlmostEqual(panel["nyuv2"]["rho_without_four"], .98480, places=5)
        self.assertEqual(panel["ade20k"]["ranks"]["SwAV"], (32., 6.))
        self.assertEqual(panel["nyuv2"]["ranks"]["SwAV"], (32., 4.))
        for broken in (raw[:-1], raw + raw[:1], [dict(raw[0], ade20k="nan")] + raw[1:],
                       [dict(raw[0], method="unknown")] + raw[1:]):
            with self.assertRaises(ValueError):
                self.rd.rank_comparison(broken, std)

    def test_intervention_summary(self):
        raw, dense, axis = {"A": 5., "B": 4.}, {"A": 7., "B": 6.}, {"A": 6., "B": 4.}
        result = self.rd.shift_summary("nyuv2", raw, dense, axis)
        self.assertEqual(result, dict(median=1.5, dense_worse=2, largest=2.,
                                      dense_change=2., axis_change=.5))
        self.assertEqual(self.rd.shift_summary("ade20k", raw, dense, axis)["dense_worse"], 0)
        with self.assertRaises(ValueError):
            self.rd.shift_summary("nyuv2", raw, dense, {"B": 4.})

    def test_diagnostic_split_is_separate(self):
        rows = [
            dict(epoch="300", seed="0", task="ssv2", set=group,
                 recipe="S_truth" + suffix, method=str(i), value=str(score))
            for group, suffix, sign in (("v3", "", 1), ("v3", "_std", -1),
                                        ("geom", "_shift10", 1), ("geom", "_shiftaxis10", 1))
            for i in range(32) for score in [45 + i * sign]
        ]
        report = self.rd.intervention_report(rows, "ssv2")
        self.assertAlmostEqual(report["rho"], -1.)
        self.assertEqual(report["shift"]["dense_worse"], 0)
        with self.assertRaises(ValueError):
            self.rd.intervention_report(rows[1:], "ssv2")
        with self.assertRaises(ValueError):
            self.rd.intervention_report(rows + rows[:1], "ssv2")
