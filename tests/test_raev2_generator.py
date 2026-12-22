"""Exercise the generator call graph with lightweight, deterministic doubles."""

import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
class GeneratorTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn
        from downstream.raev2_generator import RAEv2Generator

        self.torch = torch
        self.calls = []

        class Encoder(nn.Module):
            resolution, noise_tau, do_normalization, eps = 256, 0., True, 1e-5
            encoder = SimpleNamespace(layer_indices=range(11, 24, 2),
                                      model=SimpleNamespace(norm=nn.LayerNorm(2, elementwise_affine=False)))
            latent_mean = latent_var = torch.empty(1024, 16, 16)

            def encode(stage, pixels):
                self.pixels = pixels
                return pixels[:, :1, :1, :1].expand(-1, 1024, 16, 16)

        class Block(nn.Module):
            def __init__(block, index):
                super().__init__()
                block.index = index

            def forward(block, x, a, b):
                self.calls.append(block.index)
                if block.index < 28:
                    self.assertEqual((a, b), ("enc", "mask"))
                    return x + .5
                self.assertEqual(b, "dec")
                return x + a

        class RMSNorm(nn.Module):
            def __init__(self, width, eps):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(width))
                self.eps = eps

            def forward(self, x):
                return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight

        class DiT(nn.Module):
            num_enc_blocks, num_dec_blocks = 28, 2
            s_embedder = SimpleNamespace(num_patches=256)
            enc_rope, dec_rope = "enc", "dec"

            def __init__(dit):
                super().__init__()
                dit.blocks = nn.ModuleList(Block(i) for i in range(30))
                dit.final_layer = nn.Module()
                dit.final_layer.norm = RMSNorm(2048, eps=1e-6)
                dit.final_layer.norm.weight.data[0] = 7
                dit.s_projector = nn.Identity()

            def _build_sequence(dit, x, t, cond):
                self.noised = x
                self.assertTrue((t == .1).all())
                self.assertTrue((cond["context"] == 1000).all())

                return x.new_zeros(x.size(0), 268, 1), t[:, None, None]

            def _build_attn_mask(dit, x, cond):
                return "mask"

            def x_embedder(dit, x):
                return x.flatten(2).transpose(1, 2).repeat(1, 1, 2)

        self.stage, self.dit = Encoder(), DiT()
        self.model = RAEv2Generator(self.stage, self.dit)

    def test_forward(self):
        torch = self.torch
        x = torch.zeros(1, 3, 2, 2, requires_grad=True)
        rng = torch.get_rng_state()
        self.model.train()
        out = self.model.patch_tokens(x)
        self.assertFalse(self.dit.training or self.stage.training or out.requires_grad)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(self.calls, list(range(30)))
        torch.testing.assert_close(self.pixels[0, :, 0, 0], torch.tensor([.485, .456, .406]))
        noise = torch.randn(1, 1024, 16, 16, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(self.noised, .9 * .485 + .1 * noise)
        projected = torch.nn.functional.silu(torch.tensor(14.1))
        hidden = self.dit.x_embedder(self.noised) + 2 * projected
        torch.testing.assert_close(out, self.dit.final_layer.norm(hidden))
        self.assertEqual(list(out.shape), [1, 256, 2048])
        torch.testing.assert_close(self.model.patch_grid(x).flatten(2), out.transpose(1, 2))
        torch.testing.assert_close(self.model.global_feat(x), torch.nn.functional.normalize(out.mean(1)))

    def test_temporal_pool_before_normalization(self):
        t = self.torch
        clip = t.zeros(1, 16, 3, 2, 2)
        features = t.zeros(16, 2, 2)
        features[0, :, 0] = 15
        features[1:, :, 1] = 1
        self.model.patch_tokens = lambda x: features[:x.shape[0]]
        t.testing.assert_close(self.model.video_frame_tokens(clip), features.mean(1)[None])
        t.testing.assert_close(self.model.video_global(clip), t.full((1, 2), 2**-.5))

    def test_incompatible_generator(self):
        self.dit.num_dec_blocks = 1
        with self.assertRaises(ValueError):
            type(self.model)(self.stage, self.dit)
