"""Check Appendix H with explicit pairs and analytically tractable spectra."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
class CheckpointControls(unittest.TestCase):
    def test_compression(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "compression"))
        vectors = np.random.default_rng(753).normal(size=(4, 3, 10))
        alt = np.random.default_rng(45).normal(size=(4, 3, 10))
        def distances(x):
            a = x / np.linalg.norm(x, axis=-1, keepdims=True)
            return 1 - (a[:, 0]*a[:, 2]).sum(1)
        before, after = distances(vectors), distances(alt)
        stats = c.compression(vectors, alt)
        self.assertAlmostEqual(stats["inverse_median_change"], 1 / np.median(after / before))
        equal = vectors.copy()
        equal[:, 2] = equal[:, 0]
        self.assertIsNone(c.compression(equal, alt)["inverse_median_change"])
        self.assertAlmostEqual(stats["ratio_of_medians"], np.median(before) / np.median(after))
        self.assertAlmostEqual(stats["median_of_ratios"], np.median(before / after))
        self.assertAlmostEqual(stats["lower_middle_ratio"], sorted(before)[1] / sorted(after)[1])
        self.assertAlmostEqual(stats["upper_middle_ratio"], sorted(before)[2] / sorted(after)[2])
        with self.assertRaises(ValueError):
            c.compression(vectors, alt[:-1])
        alt[0, 2] = alt[0, 0]
        with self.assertRaises(ValueError):
            c.compression(vectors, alt)

    def test_geometry(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "geometry"), "missing within-run diagnostics")
        x = np.random.default_rng(101).normal(size=(4, 3, 9))
        x[:, :, :4] += 8 * np.eye(4)[:, None]
        result = c.geometry(x)
        self.assertEqual(result["own_run"], 12)
        self.assertEqual(result["same_epoch"], 0)
        self.assertAlmostEqual(result["own_run_lift"], 5.5)
        within, across, ratio, ends = [], [], [], []
        for i, a in enumerate(x.reshape(12, -1)):
            own, other = [], []
            for j, b in enumerate(x.reshape(12, -1)):
                if i == j:
                    continue
                gap = .5 * np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b))**2
                (own if i//3 == j//3 else other).append(gap)
                if i % 3 == 0 and i + 2 == j:
                    ends.append(gap)
            within.extend(own)
            across.extend(other)
            ratio.append(min(other) / min(own))
        self.assertAlmostEqual(result["endpoint_median"], np.median(ends))
        self.assertAlmostEqual(result["spread"], np.median(within)/np.median(across))
        self.assertAlmostEqual(result["nearest_other_over_same"], np.median(ratio))
        for bad in (x[:, :2], x * 0, x * np.nan, np.ones_like(x)):
            with self.assertRaises(ValueError):
                c.geometry(bad)

    def test_spectra(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "statistics"), "missing energy statistics")
        energies = np.arange(1, 50, dtype=float)
        a = np.ones((2, 3, 49, 8))
        a[..., 0] = np.sqrt(energies/2)
        a[..., 1] = .5
        a[..., 5] = np.exp(energies/50)
        res = c.statistics(a)
        np.testing.assert_allclose(res["energy"], 1225.)
        np.testing.assert_allclose(res["rank"], .50)
        np.testing.assert_allclose(res["blocks"][0, 2], np.arange(14, 191, 16))
        self.assertEqual(res["shape"].shape, (2, 3, 294))
        for col in (0, 1, 5):
            b = a.copy()
            b[0, 0, 0, col] = 0
            with self.assertRaises(ValueError):
                c.statistics(b)

    def test_pair_scaling(self):
        import numpy as np
        from downstream.weight_features import compare
        import inspect
        self.assertIn("scaling", inspect.signature(compare).parameters)
        rng = np.random.default_rng(12)
        x = rng.normal(size=(8, 4)) * [1, 10, 100, 1000]
        y = rng.normal(size=(8, 4))
        dist = np.linalg.norm(x[:, None] - x, axis=-1)
        for mode in ("raw", "fold"):
            votes = []
            for i, j in zip(*np.triu_indices(8, 1)):
                a = np.delete(x, [i, j], 0)
                b = np.delete(y, [i, j], 0)
                scale = a.std(0) if mode == "fold" else 1.
                train = (a - a.mean(0)) / scale
                penalty = (train**2).sum()/6
                weights = np.linalg.solve(train.T@train + penalty*np.eye(4), train.T@(b-b.mean(0)))
                votes.append(((x[i]-x[j])/scale @ weights) * (y[i]-y[j]) > 0)
            r = compare(x, y, distances=dist, scaling=mode, draws=1)
            np.testing.assert_allclose(r["concordance"], np.mean(votes, axis=0))
        with self.assertRaises(ValueError):
            compare(x, y, distances=dist, scaling="test", draws=1)

    def test_residuals(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "partial"), "rank controls missing")
        v = np.arange(10, dtype=float)
        a = v[[3, 6, 5, 0, 1, 7, 8, 2, 4, 9]]
        b = v[[9, 0, 3, 7, 2, 8, 1, 4, 5, 6]]
        # A binary nuisance variable has tied ranks, so remove each group mean.
        z = v < 4
        def residual(x):
            return x - np.where(z, x[z].mean(), x[~z].mean())
        expected = np.corrcoef(residual(a), residual(b))[0, 1]
        self.assertAlmostEqual(c.partial(a**2, b**3, z.astype(float)), expected)
        with self.assertRaises(ValueError):
            c.partial(a, b, a)

    def test_retrieval(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "retrieval"))
        x = np.eye(6).reshape(2, 3, 6)
        y = x.copy()
        y[0, 1] = x[1, 0]
        y[1, 1] = x[1, 2]
        r = c.retrieval(x, y)
        self.assertEqual(r["source"], 4)
        self.assertEqual(r["own_run"], 5)
        self.assertEqual(r["relative_distance"], 0)
        self.assertEqual(c.retrieval(x, x[:, 2:], final=True)["source"], 2)
        with self.assertRaises(ValueError):
            c.retrieval(x, x[:, :2])

    @unittest.skipUnless(importlib.util.find_spec("timm"), "timm required")
    def test_copies(self):
        import torch
        from timm.models.vision_transformer import VisionTransformer
        from downstream import checkpoint_copies as c
        self.assertTrue(hasattr(c, "permute") and hasattr(c, "spectral"))
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.random.default_generator.manual_seed(42)
        net = VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=2,
                                num_heads=4, num_classes=0).double().eval()
        with torch.no_grad():
            for k, v in net.named_parameters():
                if k.endswith("bias"):
                    v.uniform_(.03, .1)
        raw = {k: v.clone() for k, v in net.state_dict().items()}
        x = torch.randn(2, 3, 16, 16, dtype=torch.double)
        y = net(x)
        shuffled = c.permute(net, raw, 2)
        for name, t in raw.items():
            if "qkv" in name or "fc1" in name:
                self.assertFalse((t == shuffled[name]).any())
            torch.testing.assert_close(net.state_dict()[name], t)
        net.load_state_dict(shuffled)
        torch.testing.assert_close(net(x), y, atol=1e-10, rtol=0)
        self.assertTrue(torch.equal(shuffled["blocks.0.attn.proj.weight"],
                                    c.permute(net, raw, 2)["blocks.0.attn.proj.weight"]))
        copy = c.spectral(raw, 1)
        net.load_state_dict(copy)
        self.assertFalse(torch.allclose(net(x), y))
        for k, w in raw.items():
            if w.ndim > 1 and k.endswith("weight"):
                self.assertFalse(torch.equal(copy[k], w))
                sv = lambda v: torch.linalg.svdvals(v.flatten(1))
                torch.testing.assert_close(sv(w), sv(copy[k]))
            else:
                self.assertTrue(torch.equal(w, copy[k]))

    def test_report(self):
        import numpy as np
        from downstream.checkpoint_controls import report
        rng = np.random.default_rng(3)
        array = rng.uniform(.2, 1, (24, 3, 49, 8))
        array[..., 0] *= [10] + [1]*48
        array[:, 1, :, 0] *= .2
        array[:, 2, :, 0] *= .03
        data = dict(matrix_spectra=array, families=np.repeat(["a","b","c"], 8),
                    scores=rng.random((24, 4)))
        vectors = rng.normal(size=(24, 3, 128))
        for size in ("200M", "1B", "3B"):
            data["published_"+size] = vectors
            data["equalized_"+size] = vectors[:, ::-1]
            data["spectral_"+size] = vectors[:, 2]
            data["permutation_"+size] = vectors[:, ::-1]
        result = report(data)
        self.assertEqual(result["decreasing"], 24)
        self.assertAlmostEqual(result["200M_compression"], 1.)
        self.assertEqual(result["spectral_3B"]["source"], 24)
        self.assertEqual(result["permutation_1B"]["source"], 24)
        v = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
        d = 1 - (v[:, 0]*v[:, 2]).sum(-1)
        expected = np.median(np.r_[d, d, d*0])/np.median(d)
        self.assertAlmostEqual(result["permutation_1B"]["relative_distance"], expected)
        data["families"] = ["a"]*24
        with self.assertRaises(ValueError):
            report(data)

    def test_random(self):
        import numpy as np
        from downstream import checkpoint_controls as c
        self.assertTrue(hasattr(c, "random_targets"))
        e = np.arange(1, 73).reshape(24, 3)
        targets = c.random_targets(e)
        self.assertEqual(len(targets), 9)
        self.assertAlmostEqual(targets["median_e100"], 35.5)
        self.assertAlmostEqual(targets["q90"], 64.9)
        self.assertAlmostEqual(targets["median_e300"], 37.5)
        x = np.eye(72)
        report = c.random_probe(x.reshape(24, 3, 72), x[[0, 2]])
        self.assertEqual(report["nearest"], [0, 2])
        np.testing.assert_allclose(report["cosine"], [1, 1])
        np.testing.assert_allclose(report["epoch"], 200+np.array([-100, 100])*72/143)
        with self.assertRaises(ValueError):
            c.random_probe(x.reshape(24, 3, 72), x[:1]*0)

    def test_one_duplicate(self):
        import numpy as np
        from downstream.checkpoint_controls import geometry
        x = np.eye(6).reshape(2, 3, -1)
        x[0, 0] = x[0, 1]
        with self.assertRaises(ValueError):
            geometry(x)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_single_spectrum(self):
        import torch
        import numpy as np
        from downstream import checkpoint_copies as c
        self.assertTrue(hasattr(c, "spectrum"))
        w = torch.diag(torch.tensor([4., 3., 2., 1.], dtype=torch.double))
        p = np.array([16, 9, 4, 1])/30
        values = c.spectrum(w.view(4, 1, 2, 2))
        np.testing.assert_allclose(values, [4, 16/30, 1, 1, 30/16, np.exp(-p@np.log(p)), 0, 0])
        self.assertAlmostEqual(c.spectrum(torch.diag(1/torch.arange(1., 9., dtype=torch.double)))[6], -1)
        with self.assertRaises(ValueError):
            c.spectrum(torch.zeros(2, 2))
