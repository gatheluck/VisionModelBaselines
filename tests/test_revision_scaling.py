"""Frozen local DINOv3 scale variants for the Table 30 probe path."""
import tempfile
import unittest
from unittest.mock import patch

from tests.test_method_hf_basic5 import HAVE


@unittest.skipUnless(HAVE, "Requires the downstream Transformers environment")
class Scaling(unittest.TestCase):
    kind = "dinov3_scale"

    def test_admission(self):
        from downstream import spatial_backbones as sb
        self.assertIn(self.kind, sb.KINDS)
        self.assertTrue(sb.requires_component_profile(self.kind))
        self.assertTrue(sb.supports_image_classification(self.kind))
        self.assertTrue(sb.supports_capture_pyramid(self.kind))
        self.assertTrue(sb.supports_native_detection(self.kind))
        self.assertTrue(sb.dense_execution_policy(self.kind)["clip_frozen_detection"])
        self.assertEqual(sb.imagenet_probe_interpolation(self.kind), "bilinear")
        self.assertTrue(sb.supports_adaptation(self.kind, "frozen"))
        for other in ("attentive", "finetune", "lora"):
            self.assertFalse(sb.supports_adaptation(self.kind, other))

    def test_local_readout(self):
        import torch
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        from downstream import spatial_backbones as sb
        self.assertIn(self.kind, sb.KINDS)
        small = DINOv3ViTConfig(image_size=32, patch_size=16, hidden_size=32, intermediate_size=64,
                               num_attention_heads=4, num_hidden_layers=2, num_register_tokens=4,
                               pos_embed_rescale=None)
        model = DINOv3ViTModel(small).eval()
        with tempfile.TemporaryDirectory() as d:
            spec = dict(kind=self.kind, encoder=d, arch="released", img_size=224, patch_size=16)
            for width, depth, heads in ((768, 12, 12), (1024, 24, 16), (1280, 32, 20)):
                cfg = DINOv3ViTConfig(image_size=224, patch_size=16, hidden_size=width,
                                      num_hidden_layers=depth, num_attention_heads=heads,
                                      num_register_tokens=4, use_gated_mlp=width == 1280)
                cfg.save_pretrained(d)
                with patch.object(DINOv3ViTModel, "from_pretrained", return_value=(model, {})) as load:
                    backbone = sb.build_frozen_backbone(spec, "cpu")
                    self.assertTrue(load.call_args.kwargs["local_files_only"])
                    self.assertFalse(load.call_args.kwargs["trust_remote_code"])
                    self.assertFalse(any(p.requires_grad for p in backbone.parameters()))
                    for field, wrong in [("num_hidden_layers", depth+1), ("num_attention_heads", 8),
                                         ("num_register_tokens", 3), ("use_gated_mlp", width != 1280)]:
                        with self.subTest(width=width, field=field):
                            cfg.update({field: wrong})
                            cfg.save_pretrained(d)
                            with self.assertRaises(ValueError):
                                sb.build_frozen_backbone(spec, "cpu")
                            cfg.update({field: getattr(load.call_args.kwargs["config"], field)})
                    self.assertEqual(load.call_count, 1)
                cfg.save_pretrained(d)
            for bad in (dict(arch="fixture"), dict(embed_dim=768), dict(depth=24), dict(num_heads=16)):
                with self.assertRaises(ValueError):
                    sb.build_frozen_backbone(spec | bad, "cpu")
            x = torch.randn(2, 3, 32, 32)
            out = model(x)
            cls = torch.nn.functional.normalize(out.pooler_output)
            torch.testing.assert_close(backbone.classification_features(x, adaptation="frozen"), cls)
            torch.testing.assert_close(backbone.classification_features(x[None], adaptation="frozen", video=True),
                                       cls.mean(0, keepdim=True))
            grid = out.last_hidden_state[:, 5:].transpose(1, 2).reshape(2, 32, 2, 2)
            torch.testing.assert_close(backbone.forward_features(x), grid)
