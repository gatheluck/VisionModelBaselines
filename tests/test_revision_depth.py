"""Revision 54 NYUv2 comparisons against independently summed pixels."""
import math
import unittest

from tests.test_downstream_nyuv2 import needs_deps


@needs_deps
class Depth(unittest.TestCase):
    def test_pooled(self):
        import torch
        from downstream import nyuv2
        t = torch.ones(3, 1, 1, 2)
        p = torch.tensor([[1., 1.], [4., float("nan")], [2., 2.]]).reshape_as(t)
        valid = torch.tensor([[1, 1], [1, 0], [0, 0]]).reshape_as(t)
        for n in (1, 2, 3):
            loader = zip(p.split(n), t.split(n), valid.split(n))
            result = nyuv2.evaluate(torch.nn.Identity(), loader, "cpu", profile=nyuv2.CAPTURE_PROFILE, revision=True)
            self.assertIn("revision_depth", result)
            self.assertEqual(result["revision_depth"], dict(images=3, valid_images=2, valid_pixels=3,
                             squared_error=9., per_image=1.5, pooled=math.sqrt(3.)))
            self.assertAlmostEqual(result["rmse"], 1.5 if n == 1 else math.sqrt(3.), places=5)

    def test_precision(self):
        import torch
        from downstream import nyuv2
        p = torch.tensor([[[[9., 3.]]]])
        t = torch.tensor([[[[.1000001, 11.]]]])
        result = nyuv2.evaluate(torch.nn.Identity(), [(p, t, torch.ones_like(t))],
                                "cpu", profile=nyuv2.CAPTURE_PROFILE, revision=True)
        self.assertIn("revision_depth", result)
        self.assertEqual(result["revision_depth"]["pooled"], 9.-t[0, 0, 0, 0].item())
        self.assertEqual(result["revision_depth"]["valid_pixels"], 1)
        self.assertNotIn("revision_depth", nyuv2.evaluate(
            torch.nn.Identity(), [(p, t, torch.ones_like(t))], "cpu"))
