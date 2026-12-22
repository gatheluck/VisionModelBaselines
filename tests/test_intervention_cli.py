"""Exercise optimizer comparisons with small feature banks."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class InterventionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.x = np.random.default_rng(53).normal(size=(10, 4)).astype("float32")
        self.y = np.arange(10) % 3
        self.save(self.x, self.y)

    def save(self, x, y):
        for part, stop in (("train", 10), ("val", 3)):
            np.save(self.cache / (part + "_x.npy"), x[:stop])
            np.save(self.cache / (part + "_y.npy"), y[:stop])

    def trial(self, optimizer, task="ssv2", smoke=True):
        from downstream.intervention_cli import main
        out = self.cache / (task + optimizer)
        main([task, optimizer, "--cache", str(self.cache), "--out", str(out)]
             + (["--smoke"] if smoke else []))
        return json.loads((out / "metrics.json").read_text())

    def test_adam_ratios(self):
        report = self.trial("adam")
        self.assertEqual(report["updates_per_head"], 2)
        self.assertEqual(set(report["scores"]), {"raw", "dense10", "axis10"})
        self.assertLess(report["ratios"]["dense10"]["median"], .25)
        self.assertGreater(report["ratios"]["raw"]["median"], .5)
        with self.assertRaises(FileExistsError):
            self.trial("adam")

    def test_sgd_excludes_held_rows_and_selects_by_task(self):
        from downstream.intervention_cli import choose
        with self.assertRaises(FileNotFoundError):
            self.trial("sgd")
        np.save(self.cache / "held.npy", np.arange(10) < 2)
        report = self.trial("sgd")
        self.assertEqual(report["updates_per_head"], 1)
        self.assertEqual(report["statistics_count"], 10)
        self.assertEqual(len(report["held_scores"]["raw"]), 10)
        self.assertEqual(choose("nyuv2", {1: .7, .1: .8}), 1)
        self.assertEqual(choose("ssv2", {1: .7, .1: .8}), .1)
        self.assertEqual(choose("ade20k", {1: .7, .1: .7}), .1)

    def test_dense_heads_and_directions(self):
        x = np.tile(self.x[:, None, None], (1, 2, 2, 1))
        y = np.tile(self.y[:, None, None], (1, 8, 8))
        self.save(x, y)
        report = self.trial("adamw", "ade20k")
        self.assertTrue({"rotate", "householder", "dense30", "center", "scale",
                         "standardize", "rms", "dense3"}.issubset(report["scores"]))

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "requires depth dependencies")
    def test_depth_interventions(self):
        x = np.tile(self.x[:, None, None], (1, 2, 2, 1))
        y = np.tile(self.y[:, None, None], (1, 8, 8))
        self.save(x, (y[:, None] + 1).astype("float32"))
        depth = self.trial("adam", "nyuv2")
        self.assertGreater(depth["scores"]["axis10"], 0)
        self.assertEqual(depth["metric"], "rmse_m")

    def test_protocol_and_transforms(self):
        from downstream.intervention_cli import sizes, transforms
        from downstream.standardized_readout import fit_channels
        self.assertEqual(sizes("ssv2"), (33784, 24777, 1698))
        self.assertEqual(sizes("ade20k"), (20210, 2000, 101))
        self.assertEqual(sizes("nyuv2"), (795, 654, 80))
        with self.assertRaises(ValueError):
            self.trial("adam", smoke=False)
        x = torch.from_numpy(self.x)
        fn = transforms(fit_channels([x]), "adamw", "cpu")
        torch.testing.assert_close(fn["rotate"](x).norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(fn["householder"](x).mean(0)[1:], torch.zeros(3))
        self.assertEqual(int(((fn["axis10"](x) - x) != 0).any(0).sum()), 1)

    def test_seed_zero_against_direct_training(self):
        for optimizer, rates in (("adam", {"raw": .001}),
                                 ("adamw", {"raw": .001, "lr1e-4": .0001, "lr1e-2": .01})):
            report = self.trial(optimizer)
            weights = torch.load(self.cache / ("ssv2" + optimizer) / "heads.pt", weights_only=True)
            for condition, rate in rates.items():
                self.assertEqual(report["selected_rates"][condition], rate)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0)
                    model = torch.nn.Linear(4, 174)
                    torch.nn.init.normal_(model.weight, std=.01)
                    torch.nn.init.zeros_(model.bias)
                    cls = torch.optim.Adam if optimizer == "adam" else torch.optim.AdamW
                    opt = cls(model.parameters(), lr=rate)
                    order = torch.randperm(10, generator=torch.Generator().manual_seed(0))
                    for indices in order.split(8):
                        opt.zero_grad()
                        logits = model(torch.from_numpy(self.x)[indices])
                        torch.nn.functional.cross_entropy(logits, torch.from_numpy(self.y)[indices]).backward()
                        opt.step()
                    for key, tensor in model.state_dict().items():
                        self.assertTrue(torch.equal(weights[condition][key], tensor))

    def test_export_matches_intervention_table_recipes(self):
        from downstream.intervention_tables import DEFAULT, OPT
        adamw = self.trial("adamw")["recipes"]
        self.assertEqual(set(adamw), {"S_truth" if k == "raw" else "S_truth_" + k for k in DEFAULT})
        np.save(self.cache / "held.npy", np.arange(10) < 2)
        grid = {**self.trial("sgd")["recipes"], **self.trial("adam")["recipes"]}
        self.assertEqual(set(grid), {"S_truth_" + k for k in OPT})
