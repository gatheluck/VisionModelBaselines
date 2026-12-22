"""Paired comparison across methods, with each method omitted in turn."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class Uncertainty(unittest.TestCase):
    def test_paired_errors(self):
        from downstream.weight_uncertainty import paired_summary
        x = np.array([[.5, .4], [.4, .1], [.3, .3], [.6, .2]])
        y = x + [.125, -.2]
        y[:, 1] += [.1, 0, 0, -.1]
        report = paired_summary([.45, .2], x, [.575, .0], y)
        np.testing.assert_allclose(report["difference"]["estimate"], [-.125, .2])
        np.testing.assert_allclose(report["difference"]["se"], [0., np.sqrt(.015)], atol=1e-12)
        np.testing.assert_allclose(report["first"]["se"], np.sqrt([.0375, .0375]))
        with self.assertRaises(ValueError):
            paired_summary([.45, .2], x, [.575, .0], y[:3])

    def test_leave_one_method_out(self):
        from downstream.weight_uncertainty import compare_embeddings
        from downstream.weight_features import compare
        rng = np.random.default_rng(34)
        x, y, scores = [rng.normal(size=(7, d)) for d in (5, 5, 4)]
        report = compare_embeddings(x, y, scores)
        rows = []
        for i in range(len(scores)):
            keep = np.delete(np.arange(len(scores)), i)
            a = x[keep]
            norm = np.linalg.norm(a, axis=1)
            result = compare(a, scores[keep], distances=1 - (a @ a.T) / np.outer(norm, norm),
                             draws=1)
            rows.append([result['mean'], result['rho']])
        np.testing.assert_allclose(report['first']['se'], np.std(rows, axis=0) * np.sqrt(6))
        np.testing.assert_allclose(compare_embeddings(x, x, scores)['difference']['se'], 0.)
        with self.assertRaises(ValueError):
            compare_embeddings(x[:-1], y, scores)
        with self.assertRaises(ValueError):
            compare_embeddings(x, y * 0., scores)

    def test_size_means_omit_the_same_method(self):
        from downstream.weight_uncertainty import compare_embeddings
        rng = np.random.default_rng(128)
        x, y, scores = rng.normal(size=(3, 6, 4))
        report = compare_embeddings([x, y], [y, x], scores)
        np.testing.assert_allclose(report["difference"]["se"], 0.)
        np.testing.assert_allclose(report["difference"]["estimate"], 0.)
        with self.assertRaises(ValueError):
            compare_embeddings([x, y], x, scores)
