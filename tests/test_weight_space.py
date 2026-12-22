"""Behavior checks for the CTRL weight-space analyses."""

import importlib.util
import unittest


class WeightSpaceTests(unittest.TestCase):
    def test_matched_finetuning(self):
        from downstream.weight_space import paired_accuracy
        records = [
            dict(method="DINO", seed=i, arm=arm, final_top1=value,
                 history=[dict(epoch=5, val_top1=value)])
            for i in (0, 1)
            for arm in ("orig", "resid0.25", "resid4", "resid16", "lngain")
            for value in [88.15 + i * .08]
        ]
        self.assertAlmostEqual(paired_accuracy(records)["DINO"]["orig"], 88.19)
        for bad in (records[:-1], records + records[:1],
                    [dict(records[0], final_top1=42)] + records[1:]):
            with self.assertRaises(ValueError):
                paired_accuracy(bad)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy required")
    def test_probe_holds_out_whole_runs(self):
        from downstream.weight_space import epoch_summary
        panel = [[[1, 0], [0, 1], [-1, 0]]] * 2
        result = epoch_summary(panel)
        self.assertEqual(result["same_epoch"], 1)
        self.assertEqual(result["own_run"], 0)
        self.assertEqual(result["accuracy"], 1)
        self.assertAlmostEqual(result["mean_epochs"][0], 200 - 200/(2+8/9))
        self.assertAlmostEqual(result["mean_epochs"][2], 200 + 200/(2+8/9))
        with self.assertRaises(ValueError):
            epoch_summary(panel[:1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
    def test_eps_identity_and_equalization(self):
        import torch
        from torch.nn import functional as F
        from downstream.weight_space import rescale, matrix_energy, equalize

        rng = torch.Generator().manual_seed(78)
        def rnd(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.double)
        state = {"cls_token": rnd(1, 1, 4), "pos_embed": rnd(1, 2, 4)}
        for name in ("norm", "blocks.0.norm1", "blocks.0.norm2"):
            for suffix in ("weight", "bias"):
                state[name + "." + suffix] = rnd(4)
        for name, n, d in (("patch_embed.proj", 4, 3), ("blocks.0.attn.qkv", 12, 4),
                           ("blocks.0.attn.proj", 4, 4), ("blocks.0.mlp.fc1", 6, 4),
                           ("blocks.0.mlp.fc2", 4, 6)):
            state[name + ".weight"] = rnd(n, d)
            state[name + ".bias"] = rnd(n)
        pixels = rnd(1, 1, 3)
        def forward(weights, eps):
            def args(key):
                return weights[key+".weight"], weights[key+".bias"]
            def norm(x, key):
                return F.layer_norm(x, (4,), *args(key), eps)
            patch = F.linear(pixels, *args("patch_embed.proj"))
            x = torch.cat((weights["cls_token"], patch), 1) + weights["pos_embed"]
            q, k, v = F.linear(norm(x, "blocks.0.norm1"), *args("blocks.0.attn.qkv")).chunk(3, -1)
            x = x + F.linear((q @ k.mT / 2).softmax(-1) @ v, *args("blocks.0.attn.proj"))
            hidden = F.gelu(F.linear(norm(x, "blocks.0.norm2"), *args("blocks.0.mlp.fc1")))
            return norm(x + F.linear(hidden, *args("blocks.0.mlp.fc2")), "norm")
        original = {k: v.clone() for k, v in state.items()}
        energy = sum(v.square().sum().item() for v in state.values() if v.ndim == 2)
        self.assertAlmostEqual(matrix_energy(state), energy)
        for arm, c in (("full", .646), ("residual", .25), ("lngain", 1.)):
            changed = rescale(state, c, arm=arm)
            torch.testing.assert_close(forward(changed, 1e-6), forward(original, 1e-6/c**2),
                                       rtol=0, atol=1e-11)
            if arm == "full":
                self.assertAlmostEqual(matrix_energy(changed)/energy, c*c)
            if arm == "lngain":
                self.assertFalse(torch.equal(changed["blocks.0.norm1.weight"],
                                             original["blocks.0.norm1.weight"]))
        self.assertAlmostEqual(matrix_energy(equalize(state, energy*4)), energy*4)
        for k in original:
            self.assertTrue(torch.equal(state[k], original[k]))
        for c in (0, -1, float("inf")):
            with self.assertRaises(ValueError):
                rescale(state, c)
        with self.assertRaises(ValueError):
            rescale(dict(state, extra=rnd(1)), 2)


if __name__ == "__main__":
    unittest.main()
