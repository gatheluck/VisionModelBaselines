"""Check canonical ViT weights against a tiny pre-norm transformer."""
import math
import unittest

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None


def fixture(n=4, depth=2):
    gen = torch.Generator().manual_seed(314)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    state = {"pos_embed": draw(1, 5, n), "cls_token": draw(1, 1, n)}
    layers = {"patch_embed.proj": (n, n), "norm": (n,)}
    for i in range(depth):
        for name, shape in zip(("attn.qkv", "attn.proj", "norm1", "norm2", "mlp.fc1", "mlp.fc2"),
                               ((3*n, n), (n, n), (n,), (n,), (4*n, n), (n, 4*n))):
            layers[f"blocks.{i}.{name}"] = shape
    for key, shape in layers.items():
        state[key + ".weight"] = draw(*shape)
        state[key + ".bias"] = draw(shape[0])
    return state


def predict(state, eps):
    def apply(x, stem):
        weight, bias = state[stem + ".weight"], state[stem + ".bias"]
        if weight.ndim == 1:
            return F.layer_norm(x, (4,), weight, bias, eps)
        return F.linear(x, weight, bias)

    x = apply(torch.eye(4, dtype=torch.float64)[None], "patch_embed.proj")
    x = torch.cat((state["cls_token"], x), 1) + state["pos_embed"]
    for i in range(2):
        block = f"blocks.{i}."
        qkv = apply(apply(x, block + "norm1"), block + "attn.qkv")
        q, k, v = qkv.reshape(5, 3, 2, 2).transpose(0, 2).unbind(1)
        attn = (q @ k.transpose(1, 2) / math.sqrt(2)).softmax(-1) @ v
        x = x + apply(attn.transpose(0, 1).reshape(1, 5, 4), block + "attn.proj")
        y = apply(apply(x, block + "norm2"), block + "mlp.fc1")
        x = x + apply(F.gelu(y), block + "mlp.fc2")
    return apply(x, "norm")


@unittest.skipIf(torch is None, "requires torch")
class Features(unittest.TestCase):
    def setUp(self):
        from downstream import weight_features
        self.w = weight_features
        self.state = fixture()

    def test_function_and_eps(self):
        original = predict(self.state, 1e-5)
        state, factor = self.w.canonical(self.state)
        self.assertAlmostEqual(float(state['patch_embed.proj.weight'].norm()), 26.66)
        torch.testing.assert_close(predict(self.state, 1e-5), original)
        torch.testing.assert_close(predict(state, 1e-5), predict(self.state, 1e-5/factor**2),
                                   rtol=1e-11, atol=1e-11)
        for k, v in self.w.canonical(state)[0].items():
            torch.testing.assert_close(v, state[k])

    def test_split(self):
        g, f = self.w.descriptors(self.state, heads=2)
        self.assertEqual((len(g), len(f)), (21, 20))
        fc1 = self.state["blocks.0.mlp.fc1.weight"] * self.state["blocks.0.norm2.weight"]
        self.assertAlmostEqual(float(f[5]), math.log(float(fc1.norm())))
        self.assertAlmostEqual(float(g[0]), self.state['patch_embed.proj.weight'].norm().log().item())
        self.assertAlmostEqual(float(g[2]), self.state['blocks.0.norm1.weight'].abs().log().std().item())
        state, _ = self.w.canonical(self.state)
        cg, cf = self.w.descriptors(state, heads=2)
        torch.testing.assert_close(f, cf)
        # Unit patch scale is used for the VO balance in Table 48.
        self.assertAlmostEqual(float(cg[9]), math.log(26.66))
        self.assertAlmostEqual(float(cg[7]), 0.)
        self.assertTrue(all(v <= 0 for v in f.reshape(-1, 10)[:, [2, 4, 6, 8]].flatten()))

    def test_alignment(self):
        score = self.w.alignment(self.state)
        self.assertEqual(len(score), 5)
        p = torch.eye(4, dtype=torch.float64) - 0.25
        b = {k[9:]: v for k, v in self.state.items() if k.startswith("blocks.0.")}
        v = b["attn.qkv.weight"][-4:] * b["norm1.weight"]
        o = p @ b["attn.proj.weight"] @ v @ p
        r = b["mlp.fc1.weight"] @ torch.diag(b["norm2.weight"]) @ p
        ceiling = torch.linalg.svdvals(r) * torch.linalg.svdvals(o)
        self.assertAlmostEqual(float(score[0]), float((r @ o).norm() / ceiling.norm()))
        self.assertTrue(all(0 < x <= 1 for x in score))
        torch.testing.assert_close(score, self.w.alignment(self.w.canonical(self.state)[0]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.w.descriptors(self.state, heads=3)
        self.state["blocks.1.attn.qkv.weight"][0].zero_()
        self.state["blocks.1.attn.qkv.bias"][0].zero_()
        with self.assertRaises(ValueError):
            self.w.canonical(self.state)


class Profiles(unittest.TestCase):
    def test_held_pairs_and_profile(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        from downstream.weight_features import compare

        x, y = np.split(np.random.default_rng(32).normal(size=(9, 10)), [6], axis=1)
        z = (x - x.mean(0)) / x.std(0)
        result = compare(x, y, distances=1 - ((z / np.linalg.norm(z, axis=1)[:, None])
                                             @ (z / np.linalg.norm(z, axis=1)[:, None]).T),
                         draws=31)
        np.testing.assert_allclose(result["concordance"], np.array([16, 23, 21, 20]) / 36)
        self.assertEqual(result["correct_pairs"], [16, 23, 21, 20])
        self.assertEqual(result["comparable_pairs"], [36]*4)
        self.assertEqual(result["tied_predictions"], [0]*4)
        tied = y.copy()
        tied[1] = tied[0]
        equal = compare(np.ones_like(x), tied, distances=1-np.eye(9)+np.diag(np.ones(8), 1)+np.diag(np.ones(8), -1), draws=3, scaling="raw")
        self.assertEqual(equal["comparable_pairs"], [35]*4)
        self.assertEqual(equal["correct_pairs"], [0]*4)
        self.assertEqual(equal["tied_predictions"], [35]*4)
        self.assertEqual(equal["mean"], .5)
        self.assertAlmostEqual(result["rho"], 0.1281853281853282)
        self.assertEqual(result["p"], 7/32)
        with self.assertRaises(ValueError):
            compare(x, y, distances=np.ones((9, 9)))
        with self.assertRaises(ValueError):
            compare(x, y[:-1], distances=np.eye(9))
