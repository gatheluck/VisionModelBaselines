"""Frozen generator routes and atomic loading of separately supplied probe parameters."""

import importlib.util
import unittest

@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "torchvision")),
                     "PyTorch and torchvision required")
class Probes(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.raev2_probes"),
                             "generator task heads must be available")
        import torch

        class Fixture(torch.nn.Module):
            hidden_size = 16

            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(1))

            def patch_grid(self, x):
                return x.new_ones(len(x), 16, 16, 16)

            def global_feat(self, x):
                return x.new_ones(len(x), 16)

            def video_frame_tokens(self, x):
                return x.new_ones(len(x), 16, 16)

            def video_global(self, x):
                return x.new_full((len(x), 16), 2.)

        self.model = Fixture()

    def test_linear(self):
        import torch
        from downstream.raev2_probes import build_probe, load_head
        for task, n, value in [("imagenet1k", 1000, 16.), ("ssv2", 174, 32.)]:
            model = build_probe(self.model, task, "LP")
            self.assertFalse(self.model.scale.requires_grad)
            weights = {"head.fc.weight": torch.ones(n, 16), "head.fc.bias": torch.zeros(n)}
            load_head(model, weights)
            x = torch.zeros((1, 16, 3, 8, 8) if task == "ssv2" else (1, 3, 8, 8))
            torch.testing.assert_close(model(x), torch.full((1, n), value))
            for bad in [{"head.fc.bias": torch.ones(n+1)}, {"head.fc.bias": torch.ones(n).double()},
                        {"head.fc.bias": torch.full((n,), float("nan"))}, {"other": torch.ones(1)},
                        {"classifier.bias": torch.ones(n)}]:
                wrong = dict(weights, **bad)
                wrong["head.fc.weight"] = torch.zeros(n, 16)
                with self.assertRaises(ValueError):
                    load_head(model, wrong)
                self.assertEqual(float(model(x)[0, 0].detach()), value)
        with self.assertRaises(ValueError):
            build_probe(self.model, "ssv2", "LoRA")

    def test_attention(self):
        import torch
        from downstream.raev2_probes import build_probe, load_head
        model = build_probe(self.model, "imagenet1k", "AP")
        state = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
        state["reader.queries"] = torch.ones(1, 32, 512)
        key = "reader.block.attention.out_proj.weight"
        state["reader.block.attn.out_proj.weight"] = state.pop(key)
        load_head(model, state)
        self.assertEqual(model(torch.zeros(1, 3, 8, 8)).shape, (1, 1000))
        self.assertEqual(model.reader.queries.detach().sum().item(), 32 * 512)
        state["reader.queries"] = torch.ones(2, 32, 512)
        with self.assertRaises(ValueError):
            load_head(model, state)

    def test_segmentation(self):
        import torch
        from downstream.raev2_probes import build_probe, load_head
        model = build_probe(self.model, "ade20k", "LP")
        load_head(model, {"head.conv.weight": torch.ones(150, 16, 1, 1),
                          "head.conv.bias": torch.zeros(150)})
        self.assertEqual(model(torch.ones(1, 3, 32, 32)).shape, (1, 150, 32, 32))

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "depth dependency required")
    def test_depth_preserves_conv_name(self):
        import torch
        from downstream.raev2_probes import build_probe, load_head
        model = build_probe(self.model, "nyuv2", "LP")
        values = {"head.conv." + name: torch.zeros_like(param)
                  for name, param in model.head.conv.named_parameters()}
        load_head(model, values)
        self.assertEqual(model.head.conv.weight.detach().count_nonzero().item(), 0)
