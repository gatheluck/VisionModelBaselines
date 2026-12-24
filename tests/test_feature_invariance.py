"""Compare Appendix H.14 against independent rank fits and feature examples."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
class Invariance(unittest.TestCase):
    def test_plane(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.feature_invariance"))
        from downstream.feature_invariance import report
        result = report()
        for key, rho in zip(("center", "standard", "whiten"), (.991217, .985673, .955647)):
            self.assertAlmostEqual(result["rho"][key], rho, places=5)
        for key, delta in zip(("global_x", "global_xy", "local_x", "local_xy"),
                              (.067686, .059134, .097135, .050348)):
            self.assertAlmostEqual(result["max_change"][key], delta, places=5)
        self.assertAlmostEqual(result["scores"]["whiten"]["coco"]["local_xy"], .5990463843)
        self.assertEqual(result["scores"]["whiten"]["coco"]["distinct_local_xy"], 77)
        self.assertIn("float_local_xy", result["scores"]["whiten"]["coco"])
        for rows in result["scores"].values():
            self.assertEqual(rows["coco"]["n"], 103)
            self.assertEqual(sorted(rows, key=lambda t: rows[t]["angle"]),
                             ["imagenet", "ssv2", "coco", "ade20k", "nyuv2"])
        scores = result["scores"]["whiten"]
        self.assertAlmostEqual(scores["ade20k"]["global_x"], .21, places=2)
        self.assertAlmostEqual(scores["nyuv2"]["global_x"], -.06, places=2)

    def test_qr_sensitivity(self):
        import numpy as np
        from downstream import feature_invariance as fi
        self.assertTrue(hasattr(fi, "qr_diagnostic"))
        x, y = np.random.default_rng(4).normal(size=(2, 42))
        f = np.repeat(np.arange(6), 7)
        from unittest.mock import patch
        from downstream.agreement_plane import _predict
        # Near ties can change ranks. Compare predictions before ranking them.
        for target in (x, x - 2*y):
            expected = np.empty_like(target)
            for group in np.unique(f):
                held = f == group
                expected[held] = _predict([x, y], target, ~held, held)
            with patch.object(fi, "_correlation", side_effect=lambda a,b: (a,b)):
                prediction, actual = fi.qr_diagnostic([x, y], target, f)
            np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual, target)
        self.assertIn("qr_local_xy", fi.report()["scores"]["whiten"]["coco"])

    def test_corrupt(self):
        from downstream.feature_invariance import DATA, report
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in DATA.glob("plane*.csv"):
                shutil.copy(path, root)
            path = root / "plane_invariant.csv"
            lines = path.read_text().splitlines()
            for position, value in [(0, "other"), (1, "-0.1"), (2, "nan"), (3, "1.1")]:
                row = lines[1].split(",")
                row[position] = value
                path.write_text("\n".join([lines[0], ",".join(row), *lines[2:]]))
                with self.assertRaises(ValueError):
                    report(root)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_transforms(self):
        import torch
        from downstream.feature_invariance import transform
        unit = torch.nn.functional.normalize
        x = torch.tensor([[1., 4., 1e-9], [3., 4., 0.], [2., 4., 0.]])
        torch.testing.assert_close(transform(x, "raw"), unit(x))
        torch.testing.assert_close(transform(x, "center"), unit(x-x.mean(0)))
        torch.testing.assert_close(transform(x, "standard"), torch.tensor([[-1.], [1.], [0.]]))
        # Diagonal covariance. The second component is below the whitening floor.
        a = torch.tensor([[1., .01], [-1., .01], [1., -.01], [-1., -.01]])
        torch.testing.assert_close(transform(a, "standard"), unit(a / a.std(0)))
        w = transform(a, "whiten")
        expected = unit(a / torch.tensor([1., (.01*1.0001/2)**.5]))
        torch.testing.assert_close(w @ w.T, expected @ expected.T)
        for bad in (a[0], a[:1], a * float("inf"), torch.ones_like(a)):
            with self.assertRaises(ValueError):
                transform(bad, "standard")
        with self.assertRaises(ValueError):
            transform(a, "invalid")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_neighbors(self):
        import torch
        from downstream.feature_invariance import measure
        x = torch.randn(41, 5, generator=torch.Generator().manual_seed(7))
        y = torch.randn(41, 8, generator=torch.Generator().manual_seed(8))
        labels = torch.arange(41) % 2
        def indices(a):
            n = torch.nn.functional.normalize(a)
            return (n @ n.T).fill_diagonal_(-1e5).argsort(descending=True)[:, :20]
        i, j = indices(x), indices(y)
        hits = sum(len(set(u[:10]) & set(v[:10])) for u, v in zip(i.tolist(), j.tolist()))
        n = torch.nn.functional.normalize(x)
        votes = (labels[i]*2-1) * (1 + .001*(n @ n.T).gather(1, i).clamp_min(0))
        acc = ((votes.sum(1)>0) == labels).float().mean()
        self.assertEqual(measure(x, y, labels, "raw"), measure(x, y, labels, "raw", chunk_size=41))
        for chunk in (1, 41):
            result = measure(x, y, labels, "raw", chunk_size=chunk)
            self.assertAlmostEqual(result["agreement"], hits/410)
            self.assertAlmostEqual(result["accuracy"], float(acc))
        # Each class-one query has a 10 to 10 vote with stronger same-class neighbors.
        classes = torch.tensor([1]*11 + [0]*10)
        features = torch.eye(2)[classes]
        tie = measure(features, features, classes, "raw")
        self.assertAlmostEqual(tie["accuracy"], 11/21)
        for invalid in (labels[:-1], labels.float(), labels-1, labels+999):
            with self.assertRaises(ValueError):
                measure(x, y, invalid, "center")
        with self.assertRaises(ValueError):
            measure(x[:20], y[:20], labels[:20], "center")
