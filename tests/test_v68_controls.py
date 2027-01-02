"""v68 experimental controls: independent summaries and positional gradients."""
import importlib.util
import unittest

from downstream import arxiv68


class Controls(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_replay(self):
        self.assertTrue((arxiv68.DATA / "readouts.csv").exists(), "missing individual readout scores")
        from downstream.v68_controls import read, replay
        rows = read()
        self.assertEqual(replay(rows), 624)
        for bad in [{"score": "nan"}, {"eps": "wrong"}, {"score": "0.0"}]:
            with self.assertRaises(ValueError):
                replay([{**rows[0], **bad}, *rows[1:]])
        with self.assertRaises(ValueError):
            replay([r for r in rows if not (r["eps"] == "1e-6" and r["condition"] == "raw")])
        with self.assertRaises(ValueError):
            replay(rows[:-1])
        with self.assertRaises(ValueError):
            replay(rows + rows[:1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_rectangular_class_position_and_backward(self):
        import torch

        from downstream.v68_controls import add_positions
        pos = torch.arange(5.).reshape(1, 5, 1).requires_grad_()
        cls = torch.ones(1, 1, 1)
        patches = torch.zeros(2, 6, 1)
        with torch.no_grad():
            pos[0, 0] = 10.
        out = add_positions(patches, (2, 3), cls, pos)
        self.assertEqual(tuple(out.shape), (2, 7, 1))
        self.assertEqual(out[:, 0].tolist(), [[11.], [11.]])
        torch.testing.assert_close(out[0, 1:, 0], torch.tensor(
            [0.9131944, 1.5, 2.0868056, 2.9131944, 3.5, 4.0868056]))
        out[:, 0].sum().backward()
        self.assertEqual(pos.grad.flatten().tolist(), [2., 0., 0., 0., 0.])
        self.assertTrue(torch.equal(add_positions(patches, (2, 3), None, pos[:, 1:]), out[:, 1:]))
        self.assertTrue(torch.equal(add_positions(patches, (2, 3), cls, None)[:, 1:], patches))
        with self.assertRaises(ValueError):
            add_positions(patches, (2, 3), cls, pos[:, :-1])
        with self.assertRaises(ValueError):
            add_positions(patches, (3, 3), cls, pos)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("timm"), "needs timm")
    def test_detector_grid(self):
        import torch
        from torch import nn

        from downstream import frozen_vit
        enc = nn.Module()
        enc.patch_embed = nn.Module()
        enc.patch_embed.proj = nn.Conv2d(3, 1, 16, 16, bias=False)
        enc.cls_token = nn.Parameter(torch.zeros(1, 1, 1))
        enc.pos_embed = nn.Parameter(torch.arange(197.).view(1, 197, 1))
        enc.pos_drop = enc.norm = nn.Identity()

        class Broadcast(nn.Module):
            def forward(self, tokens):
                return tokens + tokens[:, :1]

        enc.blocks = nn.ModuleList([Broadcast()])
        with torch.no_grad():
            enc.pos_embed[0, 0] = 7
        image = torch.zeros(1, 3, 32, 48)
        reference = torch.nn.functional.interpolate(
            torch.arange(1., 197.).reshape(1, 1, 14, 14), (2, 3),
            mode="bicubic", align_corners=False) + 7
        model = frozen_vit.V68ControlledViT(enc)
        torch.testing.assert_close(model.forward_detection_features(image), reference)
        torch.testing.assert_close(model.forward_features(image), frozen_vit.FrozenViT(enc)(image))
