"""Check detector coordinates in the padded batch frame."""

import importlib.util
import unittest

@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "torchvision")),
                     "detection dependencies required")
class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("downstream.raev2_detection"),
                             "missing generator detector")

    def test_coordinates_follow_batch(self):
        import torch
        from torchvision.ops import roi_align
        from torchvision.models.detection.image_list import ImageList
        from downstream.raev2_detection import build_detector

        class Body(torch.nn.Module):
            hidden_size = 1
            def patch_grid(self, x):
                self.first = float(x[0, 0, 0, 0])
                return x.new_ones(len(x), 1, 16, 16)

        body = Body()
        net = build_detector(body).eval()
        self.assertEqual(net.roi_heads.box_predictor.cls_score.out_features, 91)
        self.assertEqual(net.transform.image_mean, [0., 0., 0.])
        pool = net.roi_heads.box_roi_pool
        box = torch.tensor([[1., 2., 13., 15.]])
        for h, w in ((96, 160), (128, 128)):
            batch = torch.zeros(1, 3, h, w)
            maps = net.backbone(batch)
            self.assertAlmostEqual(body.first, -.485 / .229, places=5)
            self.assertEqual([f.shape[-1] for f in maps.values()], [64, 32, 16, 8])
            anchors, = net.rpn.anchor_generator(ImageList(batch, [(h, w)]), list(maps.values()))
            self.assertEqual(float(anchors[3, 0] - anchors[0, 0]), w / 64)
            self.assertEqual(float(anchors[192, 1] - anchors[0, 1]), h / 64)
            maps = {k: torch.arange(x.shape[-1]**2).float().reshape(1, 1, *x.shape[-2:])
                    for k, x in maps.items()}
            expected = roi_align(maps["0"], [box * torch.tensor([64/w, 64/h]*2)], 7,
                                 sampling_ratio=2)
            torch.testing.assert_close(pool(maps, [box], [(h,w)]), expected, rtol=0, atol=0)
            self.assertEqual(len(pool(maps, [box[:0]], [(h,w)])), 0)
