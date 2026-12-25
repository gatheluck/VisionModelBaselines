"""Independent checks of the two different Appendix H.13 measurements."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class Composition(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_ratios(self):
        import numpy as np
        import torch
        from tests.test_weight_features import fixture
        from downstream import weight_features as wf
        self.assertTrue(hasattr(wf, "composition"))
        state = fixture(8, 12)
        result = wf.composition(state, heads=2)
        self.assertEqual(result.shape, (59,))
        self.assertEqual(result.dtype, torch.float64)

        def matrix(i, name):
            return state[f"blocks.{i}.{name}.weight"].numpy()

        def ratio(a, b):
            return np.linalg.norm(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

        reference = []
        for i in range(12):
            q, k, v = np.split(matrix(i, "attn.qkv") * matrix(i, "norm1"), 3)
            o = matrix(i, "attn.proj")
            first = matrix(i, "mlp.fc1") * matrix(i, "norm2")
            last = matrix(i, "mlp.fc2")
            reference.extend([np.mean([ratio(a,b) for a,b in zip(np.hsplit(o,2),np.split(v,2))]),
                              np.mean([ratio(a.T,b) for a,b in zip(np.split(q,2),np.split(k,2))]),
                              ratio(last, first), ratio(first, o)])
            if i < 11:
                reference.append(ratio(matrix(i+1, "attn.qkv") * matrix(i+1, "norm1"), last))
        np.testing.assert_allclose(result.numpy(), reference, rtol=1e-12, atol=0)
        with self.assertRaises(ValueError):
            wf.composition(state, heads=3)
        state["blocks.0.mlp.fc2.weight"].zero_()
        with self.assertRaises(ValueError):
            wf.composition(state, heads=2)

    def test_panel(self):
        import numpy as np
        self.assertIsNotNone(importlib.util.find_spec("downstream.composition_report"))
        from downstream.composition_report import report
        rng = np.random.default_rng(10)
        data = dict(scores=rng.normal(size=(24, 4)), families=np.arange(24)%5,
                    matrix_spectra=rng.uniform(.1, .9, (24, 3, 49, 8)),
                    composition=rng.uniform(.1, .8, (72, 59)),
                    alignment=rng.uniform(.2, .9, (72, 45)))
        data["copies"] = data["alignment"][2::3] / 2
        data["copies"][0, :] = data["alignment"][2, :] * 1.01
        from unittest.mock import patch
        from downstream import composition_report
        self.assertTrue(hasattr(composition_report, "study_report"))
        with patch.object(composition_report, "permutation", return_value={}) as permute:
            composition_report.study_report(data)
            self.assertEqual([call.kwargs["draws"] for call in permute.call_args_list], [10000,2000])
        out = report(data)
        self.assertEqual(out["wins"], [23]*4)
        self.assertAlmostEqual(out["median_gain"], np.log(2))
        self.assertAlmostEqual(out["normalized_median"],
                               np.median((1 - np.log(data["alignment"][2::3]) /
                                          np.log(data["copies"])).mean(1)))
        self.assertEqual(out["inside_range"], int(np.logical_and(
            np.log(data["copies"]).mean(1) >= np.log(data["alignment"][2::3]).mean(1).min(),
            np.log(data["copies"]).mean(1) <= np.log(data["alignment"][2::3]).mean(1).max()).sum()))
        for key in ("composition", "alignment"):
            log = np.log(data[key])
            z = ((log-log.mean(0))/log.std(0))[2::3]
            y = data["scores"]
            target = (y-y.mean(0))/y.std(0)

            def rank(x):
                return np.argsort(np.argsort([np.linalg.norm(a-b)
                                   for i,a in enumerate(x) for b in x[:i]]))

            unit = z/np.linalg.norm(z, axis=1)[:, None]
            for mode, a in (("euclidean", z), ("cosine", unit)):
                self.assertAlmostEqual(out[key][mode], np.corrcoef(rank(a),rank(target))[0,1])
        # Regress out the cubic on final methods, then adjust pair ranks separately.
        rank = np.log(data["matrix_spectra"][:, -1, :, 5]).mean(1)
        summary = np.log(data["composition"][2::3]).mean(1)
        residual = summary - np.polyval(np.polyfit(rank, summary, 3), rank)
        spec = data["matrix_spectra"][:, -1]
        energy = np.log((spec[:, :, 0]**2 / spec[:, :, 1]).sum(1))
        i, j = np.tril_indices(24, -1)
        def order(x):
            return np.argsort(np.argsort(abs(x[i] - x[j])))
        family = data["families"]
        z = np.column_stack((np.ones(len(i)), order(rank), order(energy), family[i] != family[j]))
        for field, values in (("cubic", residual), ("adjusted", summary)):
            pairs = np.column_stack((order(values), np.argsort(np.argsort(
                np.linalg.norm(target[i]-target[j], axis=1)))))
            errors = pairs - z @ np.linalg.pinv(z) @ pairs
            self.assertAlmostEqual(out[field], np.corrcoef(errors.T)[0,1])
        for key in ("composition", "alignment", "copies", "scores", "families", "matrix_spectra"):
            with self.assertRaises(ValueError):
                report(dict(data, **{key:data[key][:-1]}))
        data["composition"][0, 0] = 0
        with np.errstate(divide="raise"), self.assertRaisesRegex(ValueError, "Invalid ratios"):
            report(data)

    def test_permutation(self):
        import numpy as np
        from downstream import composition_report as module
        from downstream.checkpoint_controls import partial
        self.assertTrue(hasattr(module, "permutation"))
        x = np.array([0., 1., 2., 4., 7., 11.])
        y = np.array([2., 3., 9., 1., 5., 8.])
        pairs = np.triu_indices(len(x), 1)
        control = (pairs[0] < 2).astype(float)
        def distance(z):
            return np.abs(z[:, None] - z)[pairs]
        def statistic(z):
            return partial(distance(z), distance(y), control)
        rng = np.random.default_rng(20261219)
        hits = sum(statistic(rng.permutation(x)) >= statistic(x) for _ in range(99))
        result = module.permutation(distance(x), distance(y), control, draws=99)
        self.assertEqual(result, dict(exceedances=hits, draws=99, p=(1+hits)/100))
        with self.assertRaises(ValueError):
            module.permutation(distance(x), distance(y), draws=-1)
