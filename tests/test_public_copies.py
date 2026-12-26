"""Test checkpoint transformations with functional examples."""

import importlib.util
import unittest

from tests.test_directed import merge, split
from tests.test_weight_features import fixture, predict, torch


@unittest.skipIf(torch is None, "requires torch")
class Copies(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.public_copies"))
        from downstream import public_copies

        self.c = public_copies

    def test_inventory(self):
        panel = self.c.inventory()
        self.assertEqual(len(panel), 36)
        self.assertEqual(sum(r["copies"] == "yes" for r in panel), 30)
        self.assertEqual(len({r["name"] for r in panel}), 36)
        self.assertEqual(sum(r["family"] in ("vit", "deit") for r in panel), 13)
        import hashlib
        import json

        s = {"a": torch.ones(2), "b": torch.zeros(3), "k": torch.arange(9)}
        order = ["b", "k", "a"]
        sha = hashlib.sha256(
            json.dumps(order, separators=(",", ":")).encode()
        ).hexdigest()
        row = {"parameters": 5, "order_sha256": sha}
        self.assertEqual(list(self.c.ordered(s, order, row)), order)
        for names, r in [
            (list(s), row),
            (order, dict(row, parameters=6)),
            (order[:-1], row),
        ]:
            with self.assertRaises(ValueError):
                self.c.ordered(s, names, r)

    def test_attention(self):
        s = split(fixture())
        cfg = {"num_attention_heads": 2, "num_hidden_layers": 2}
        for level in (10, 50, 100):
            changed = self.c.permute(s, cfg, 7, level)
            self.assertEqual(list(s), list(changed))
            torch.testing.assert_close(
                predict(merge(changed), 1e-5), predict(fixture(), 1e-5)
            )
            k = "vit.encoder.layer.0.intermediate.dense.weight"
            self.assertEqual(
                int((changed[k] != s[k]).any(1).sum()), max(2, round(16 * level / 100))
            )
        torch.testing.assert_close(s, split(fixture()))
        with self.assertRaises(ValueError):
            self.c.permute(s, dict(cfg, num_hidden_layers=3), 7, 100)
        with self.assertRaises(ValueError):
            self.c.permute(s, cfg, 7, 20)
        s["vit.encoder.relative_position_bias_table"] = torch.tensor([[1, 2]])
        changed = self.c.permute(s, cfg, 7, 100)
        self.assertEqual(
            changed["vit.encoder.relative_position_bias_table"].tolist(), [[2, 1]]
        )

    def test_grouped_conv(self):
        import torch.nn.functional as f

        p = "encoder.stages.0.layers.0.layer."
        g = torch.Generator().manual_seed(50)

        def rand(*dims):
            return torch.randn(*dims, generator=g)

        s = {
            p + "0.convolution.weight": rand(8, 3, 1, 1),
            p + "1.convolution.weight": rand(4, 4, 1, 1),
        }
        for k in ("weight", "bias", "running_mean", "running_var"):
            s[p + "0.normalization." + k] = rand(8).abs()
        x = rand(2, 3, 4, 4)

        def forward(d):
            z = f.conv2d(x, d[p + "0.convolution.weight"])
            z = f.batch_norm(
                z,
                *(
                    d[p + "0.normalization." + k]
                    for k in ("running_mean", "running_var", "weight", "bias")
                ),
            )
            return f.conv2d(z.relu(), d[p + "1.convolution.weight"], groups=2)

        changed = self.c.permute(s, {"depths": [1]}, 0, 100)
        self.assertFalse(
            torch.equal(
                changed[p + "0.convolution.weight"], s[p + "0.convolution.weight"]
            )
        )
        torch.testing.assert_close(forward(s), forward(changed))

    def test_spectral(self):
        s = {
            "a.weight": torch.arange(24.0).reshape(3, 2, 2, 2),
            "b.weight": torch.ones(1, 2),
            "c.weight": torch.ones(3, 2, dtype=torch.long),
            "d.bias": torch.eye(2),
        }
        out = self.c.spectral(s, 2)
        for k in list(s)[1:]:
            torch.testing.assert_close(s[k], out[k])
        v = out["a.weight"]
        self.assertFalse(torch.equal(v, s["a.weight"]))
        self.assertFalse(torch.equal(v, self.c.spectral(s, 3)["a.weight"]))
        torch.testing.assert_close(
            torch.linalg.svdvals(v.flatten(1)),
            torch.linalg.svdvals(s["a.weight"].flatten(1)),
        )
        with self.assertRaises(ValueError):
            self.c.spectral({"x": torch.ones(2)}, 0)

    def test_load(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.bin"
            cfg = Path(d) / "config.json"
            cfg.write_text('{"model_type":"vit"}')
            s = split(fixture())
            torch.save(dict(reversed(list(s.items()))), path)
            row = {
                "family": "vit",
                "parameters": sum(v.numel() for v in s.values()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
                "order_sha256": hashlib.sha256(
                    json.dumps(list(s), separators=(",", ":")).encode()
                ).hexdigest(),
            }
            self.assertTrue(hasattr(self.c, "load"))
            state = self.c.load(path, cfg, list(s), row)
            self.assertEqual(list(state), list(s))
            torch.testing.assert_close(s, state)
            for k in ("family", "sha256", "config_sha256"):
                with self.assertRaises(ValueError):
                    self.c.load(path, cfg, list(s), dict(row, **{k: "wrong"}))

    def test_other_layouts(self):
        s = split(fixture(depth=1))
        ref = self.c.permute(s, {"num_hidden_layers": 1, "num_attention_heads": 2}, 2)
        for prefix in (
            "vision_model.encoder.layers.0.",
            "swin.encoder.layers.0.blocks.0.",
        ):

            def rename(k, prefix=prefix):
                k = k.replace("vit.encoder.layer.0.", prefix)
                if prefix.startswith("swin"):
                    return k.replace("attention.attention.", "attention.self.")
                for old, new in (
                    ("intermediate.dense", "mlp.fc1"),
                    ("output.dense", "mlp.fc2"),
                    ("attention.output.dense", "self_attn.out_proj"),
                ):
                    if k.startswith(prefix + old):
                        return k.replace(old, new)
                for part in ("query", "key", "value"):
                    k = k.replace(
                        "attention.attention." + part, "self_attn." + part[0] + "_proj"
                    )
                return k

            cfg = (
                {"depths": [1], "num_heads": [2]}
                if prefix.startswith("swin")
                else {
                    "vision_config": {"num_hidden_layers": 1, "num_attention_heads": 2}
                }
            )
            x = {rename(k): v for k, v in s.items()}
            x[prefix + "relative_position_bias_table"] = torch.tensor([[1, 3]])
            actual = self.c.permute(x, cfg, 2)
            self.assertEqual(
                actual.pop(prefix + "relative_position_bias_table").tolist(), [[3, 1]]
            )
            torch.testing.assert_close(actual, {rename(k): v for k, v in ref.items()})

    def test_channels(self):
        b = "encoder.stages.0.layers.0."
        for left, right in (("pwconv1", "pwconv2"), ("conv1", "conv2")):
            x = {
                b + left + ".weight": torch.arange(8.0).reshape(4, 2),
                b + right + ".weight": torch.arange(8.0).reshape(2, 4),
                b + "norm2.weight": torch.arange(4.0),
            }
            y = self.c.permute(x, {"depths": [1], "num_groups": 2}, 1)

            def product(s, left=left, right=right):
                return s[b + right + ".weight"] @ s[b + left + ".weight"]

            torch.testing.assert_close(product(x), product(y))
            self.assertFalse(
                torch.equal(x[b + left + ".weight"], y[b + left + ".weight"])
            )
            if left == "conv1":
                self.assertEqual(y[b + "norm2.weight"].tolist(), [1, 0, 3, 2])

    def test_scale(self):
        self.assertTrue(hasattr(self.c, "rescale"))
        for c in (0.5, 2, 4):
            scaled, eps = self.c.rescale(split(fixture()), c, 0.01)
            self.assertEqual(eps, 0.01 / c**2)
            torch.testing.assert_close(
                predict(merge(scaled), 0.01), predict(fixture(), eps)
            )
        with self.assertRaises(ValueError):
            self.c.rescale(split(fixture()), 0, 0.01)

    def test_reference_schedule(self):
        s = split(fixture())
        p = self.c.permute(s, {"num_hidden_layers": 2, "num_attention_heads": 2}, 7, 50)
        self.assertEqual(
            p["vit.encoder.layer.0.intermediate.dense.weight"][:, 0].argsort().tolist(),
            [12, 9, 8, 13, 2, 11, 0, 4, 5, 3, 1, 14, 6, 15, 7, 10],
        )
        # Check the seed stream without depending on QR's column sign convention.
        w = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.double))
        g = torch.Generator().manual_seed(20261226 * 10000 + 1)
        a = torch.randn(2, 2, generator=g, dtype=torch.double)
        out = self.c.spectral({"skip": torch.zeros(1), "w.weight": w}, 7)["w.weight"]
        torch.testing.assert_close((out.T @ a[:, 0]).norm(), 2 * a[:, 0].norm())
