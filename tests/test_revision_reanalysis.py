"""Regression checks against the paper and independent evaluations."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

from downstream.arxiv54 import DATA


class Results(unittest.TestCase):
    def test_h15(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.finetune_trials"))
        from downstream.finetune_trials import report
        r = report()
        self.assertEqual(r["unique"], 92)
        self.assertEqual(r["lr"], {"base": 73.675, "half": 50.655, "quarter": 29.095})
        self.assertEqual(r["paired"]["MAE"]["resid4"], [1.78, 1.79, 1.54])
        self.assertAlmostEqual(r["table50"]["DINO"]["orig"], 88.19)
        self.assertAlmostEqual(r["table50"]["SwAV"]["resid4"], 85.475)
        self.assertAlmostEqual(r["sign_flip"]["resid4"], 2/1024)
        self.assertEqual(r["byol_minus_moco"], [-2.88, -2.76])
        self.assertEqual(r["fifteen"], [84.255, 85.245])
        self.assertAlmostEqual(r["lrwrites4"], 75.13)
        self.assertAlmostEqual(r["resid4eps"], 75.37, places=2)

    def test_bad_trials(self):
        from downstream.finetune_trials import report
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "finetune_trials.csv"
            source = (DATA / p.name).read_text()
            for altered in (source.replace("controls,MAE,resid4,2,", "controls,MAE,resid4,3,"),
                            source.replace("0.000025", "0.00005", 1),
                            source.replace("2858", "10001"), source.replace("2858", "2858.5"),
                            source.replace("7348", "7347", 1), source.replace("canon", "other", 1)):
                self.assertNotEqual(source, altered)
                p.write_text(altered)
                with self.assertRaises(ValueError):
                    report(Path(d))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy needed")
    def test_deletion(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.readout_sensitivity"))
        from downstream.readout_sensitivity import report
        r = report()
        for task, selected, best, better in [
                ("ade20k", .962233, .952928, 0), ("nyuv2", .986316, .987411, 1),
                ("ssv2", .917351, .894362, 0), ("ssv2_subset", .899836, .889436, 0)]:
            self.assertEqual(r[task]["other_subsets"], 35959)
            self.assertAlmostEqual(r[task]["without_four"], selected, places=5)
            self.assertAlmostEqual(r[task]["best_other"], best, places=5)
            self.assertEqual(r[task]["matching_or_better"], better)
        with tempfile.TemporaryDirectory() as d:
            for name in ("raw", "controlled", "readout_ranks"):
                shutil.copy(DATA / (name + ".csv"), d)
            p = Path(d)/"readout_ranks.csv"
            p.write_text(p.read_text().replace(",32,6,", ",31,6,", 1))
            with self.assertRaises(ValueError):
                report(Path(d))

    def test_appendix_figures(self):
        from xml.etree import ElementTree as ET
        self.assertIsNotNone(importlib.util.find_spec("downstream.appendix_plots"))
        from downstream.appendix_plots import render
        bars = ET.fromstring(render(14)).findall(".//{*}rect[@data-model]")
        self.assertEqual(len(bars), 560)
        self.assertEqual([r.get("data-model") for r in bars[::112]],
                         ["DINOv3-7B", "Cosmos 3 Super", "RAEv2", "π³", "V-JEPA 2.1"])
        self.assertEqual(bars[336].get("data-score"), "0.396")
        self.assertNotEqual(bars[0].get("fill"), bars[112].get("fill"))
        pairs = ET.fromstring(render(15))
        points = pairs.findall(".//{*}circle[@data-model]")
        self.assertEqual(len(points), 1110)
        self.assertNotIn("AlayaWorld v1.1", {p.get("data-model") for p in points})
        self.assertEqual([t.text for t in pairs.findall(".//{*}text") if t.text.startswith("r =")],
                         ["r = " + v for v in "0.57 0.71 0.69 -0.48 -0.49 -0.54 0.34 0.45 0.43 -0.10".split()])
        curves = ET.fromstring(render(16)).findall(".//{*}polyline")
        self.assertEqual(len(curves), 160)
        for task in ("imagenet", "nyuv2"):
            line, = [c for c in curves if c.get("data-task") == task and
                     c.get("data-model") == "Instance Discrimination"]
            y = [float(v.split(",")[1]) for v in line.get("points").split()]
            self.assertEqual(len(y), 3)
            self.assertGreater(y[0], y[1])
            self.assertGreater(y[1], y[2])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "controlled.csv"
            p.write_text((DATA/p.name).read_text().replace("200,VAE,", "100,VAE,"))
            with self.assertRaises(ValueError):
                render(16, Path(d))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy needed")
    def test_scale_controls(self):
        import numpy as np
        self.assertIsNotNone(importlib.util.find_spec("downstream.scale_controls"))
        from downstream.scale_controls import report
        rng = np.random.default_rng(75)
        b = rng.normal(size=(72, 121))
        f = rng.normal(size=(72, 120))
        groups = b[:, 1:].reshape(72, 12, 10)
        groups[2::3, :, :4] = groups[::3, :, :4]
        gains = groups[2::3, :, :4:2].mean((1, 2))
        f.reshape(72, 12, 10)[2::3, :, [2, 4, 6, 8]] = -gains[:, None, None]
        data = dict(balance=b, function=f, scores=rng.normal(size=(24, 4)))
        result = report(data)
        self.assertAlmostEqual(result["gain_rank"], -1)
        self.assertEqual(result["gain_matches"], 24)
        self.assertEqual(len(result["subsets"]), 200)
        self.assertTrue(all(0 <= n <= 72 for n in result["subsets"]))
        self.assertEqual(set(result["fold"]), {"balance", "function"})
        # Independently rank the upper triangle and project out the function ranks.
        def distance_ranks(x):
            z = x / x.std(0)
            dist = [np.linalg.norm(a-b) for i, a in enumerate(z) for b in z[i+1:]]
            return np.argsort(np.argsort(dist)).astype(float)

        def residual(x):
            control = distance_ranks(f[2::3])
            control -= control.mean()
            y = distance_ranks(x)
            return y - y.mean() - control * (control @ y) / (control @ control)

        qk = b[2::3][:, [j for j in range(1, 121) if j % 10 in (7, 8)]]
        self.assertAlmostEqual(result["partial"]["query_key"],
                               np.corrcoef(residual(qk), residual(data["scores"]))[0, 1])
        import inspect
        self.assertIn("draws", inspect.signature(report).parameters)
        rng = np.random.default_rng(1)
        def rho(x):
            return np.corrcoef(residual(x), residual(data["scores"]))[0, 1]
        count = sum(rho(qk[rng.permutation(24)]) >= rho(qk) for _ in range(29))
        simulated = report(data, draws=29)["permutations"]
        self.assertEqual(set(simulated), {"balance", "function", "query_key"})
        self.assertEqual(simulated["query_key"], dict(draws=29, exceedances=count, p=(count+1)/30))
        import downstream.scale_controls as scale
        self.assertTrue(hasattr(scale, "study_report"))
        ids = np.arange(24)[::-1]
        from unittest.mock import patch
        with patch.object(scale, "report", return_value={}) as mocked:
            scale.study_report(data, ids)
            ordered = mocked.call_args.args[0]
            np.testing.assert_array_equal(ordered["scores"], data["scores"][::-1])
            for k in ("balance", "function"):
                np.testing.assert_array_equal(ordered[k], data[k].reshape(24,3,-1)[::-1].reshape(data[k].shape))
            self.assertEqual(mocked.call_args.kwargs["draws"],10000)
        for invalid in (ids[:-1], ids*0, ids+0.5):
            with self.assertRaises(ValueError):
                scale.study_report(data, invalid)
        for v in result["partial"].values():
            self.assertLessEqual(abs(v), 1)
        with self.assertRaises(ValueError):
            report(dict(data, scores=data["scores"][:-1]))
