"""Public model retrieval and reverse energy controls."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
class Copies(unittest.TestCase):
    def test_public(self):
        import numpy as np
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "public"))
        x = np.array([[1., .1], [1., .2], [.1, 1.], [.2, 1.]])
        y = x[[0, 2, 1, 3]]
        z = 4 * x[[0, 3]]
        r = c.public(x, y, x*2, ["a", "a", "b", "b"], [1, 2], [0, 3], z)
        self.assertEqual(r["original"], 1.)
        self.assertEqual(r["permuted"], 0.)
        self.assertEqual(r["chance"], 1/3)
        self.assertEqual(r["permutation_source"], 0)
        self.assertEqual(r["spectral_source"], 4)
        self.assertEqual(r["scaled_source"], 2)
        self.assertEqual(r["farther"], 0)
        for bad in ([0, 0], [-1, 0]):
            with self.assertRaises(ValueError):
                c.public(x, x, x, list("aabb"), bad, [0, 3], z)
        for bad in ([0, 0], [1, 4], [-1, 0]):
            with self.assertRaises(ValueError):
                c.public(x, y, x, list("aabb"), bad, [0, 3], z)
        with self.assertRaises(ValueError):
            c.public(x, y, x, list("aabb"), [1], [0, 3], z)

    def test_reverse(self):
        from downstream import copy_comparisons as c
        self.assertTrue(hasattr(c, "reverse"))
        r = c.reverse([.3, .5, .6], [.9, .5, .8], [.3, .4, 2], [True, True, False], .975)
        self.assertEqual(r["random"], 2)
        self.assertEqual(r["shrunk_random"], 1)
        self.assertEqual(r["passed_random"], 1)
        self.assertEqual(c.reverse([.2, .7], [.8, .4], [.2, .7],
                                   [True, True], .93)["passed_random"], 1)
        self.assertAlmostEqual(r["relative_distance"], 8.)
        for bad in ([.3], [.3, 0, 1.01], [.3, float("nan"), .2]):
            with self.assertRaises(ValueError):
                c.reverse(bad, [.9, .5, .8], [.3, .4, 2], [True, True, False], .975)
