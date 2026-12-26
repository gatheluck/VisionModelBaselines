"""Exercise the offline checkpoint path with a tiny legacy ViT."""

import unittest

from tests.test_directed import split
from tests.test_weight_features import fixture, torch

try:
    from transformers import ViTConfig
except ImportError:
    ViTConfig = None


@unittest.skipIf(torch is None or ViTConfig is None, "requires torch and transformers")
class Inference(unittest.TestCase):
    def setUp(self):
        from downstream import public_copies as c

        self.c = c
        self.cfg = ViTConfig(
            image_size=4,
            patch_size=2,
            hidden_size=4,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=2,
            layer_norm_eps=0.01,
        ).to_dict()
        self.state = {k: v.float() for k, v in split(fixture()).items()}
        key = "vit.embeddings.patch_embeddings.projection.weight"
        self.state[key] = self.state[key].reshape(4, 1, 2, 2).repeat(1, 3, 1, 1)
        self.assertTrue(hasattr(c, "verify_hidden"))

    def test_forward(self):
        c = self.c
        moved = c.permute(self.state, self.cfg, 7, 100)
        self.assertLess(c.verify_hidden(self.state, moved, self.cfg), 1e-8)
        broken = moved.copy()
        broken["vit.encoder.layer.0.output.dense.bias"] = torch.arange(4).float()
        with self.assertRaisesRegex(ValueError, "Hidden output error"):
            c.verify_hidden(self.state, broken, self.cfg)
        scaled, eps = c.rescale(self.state, 2, 0.01)
        self.assertLess(
            c.verify_hidden(self.state, scaled, self.cfg, reference_eps=eps), 1e-8
        )
        with self.assertRaises(ValueError):
            c.verify_hidden(self.state, scaled, self.cfg)
        with self.assertRaises(ValueError):
            c.verify_hidden(self.state, dict(moved, unexpected=torch.ones(2)), self.cfg)

    def test_failed_conversion(self):
        c = self.c
        with self.assertRaises(ValueError):
            c.verify_hidden(self.state, self.state.copy(), self.cfg)
        changed = c.permute(self.state, self.cfg, 1)
        changed.pop("vit.encoder.layer.0.intermediate.dense.bias")
        with self.assertRaises(ValueError):
            c.verify_hidden(self.state, changed, self.cfg)

    def test_conversion_evidence(self):
        self.assertTrue(hasattr(self.c, "check_loaded"))
        w = torch.tensor([1.0, 2.0])
        changed = {"block1": w, "block2": w}
        loaded = {"encoder.w": w, "classifier.w": w}
        with self.assertRaises(ValueError):
            self.c.check_loaded(loaded, changed)
        loaded["layers.1.w"] = w.flip(0)
        with self.assertRaises(ValueError):
            self.c.check_loaded(loaded, changed)
        loaded["layers.1.w"] = torch.tensor([1.0, 3.0])
        with self.assertRaises(ValueError):
            self.c.check_loaded(loaded, changed)
        loaded["layers.1.w"] = w.clone()
        self.c.check_loaded(loaded, changed)
