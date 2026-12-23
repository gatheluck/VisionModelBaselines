"""RAEv2 Unified detection on a fixed square grid in a rectangular padded batch."""

import torch
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, roi_align
from torchvision.ops.poolers import _setup_scales

from downstream.captured_readers import SingleBlockSpatialAdapter
from downstream.coco import SimpleFeaturePyramid


class _Frame:
    size = None

    def stride(self, feature):
        if self.size is None:
            raise ValueError("Run the detector backbone before projecting boxes")
        h, w = feature.shape[-2:]
        if h != w or h not in (8, 16, 32, 64):
            raise ValueError("Unexpected RAEv2 pyramid level")
        return self.size[0] / h, self.size[1] / w


class _Pyramid(nn.Module):
    def __init__(self, body, frame, attentive):
        super().__init__()
        self.frame = frame
        self.body = body.requires_grad_(False)
        self.adapter = SingleBlockSpatialAdapter(body.hidden_size) if attentive else None
        self.fpn = SimpleFeaturePyramid(body.hidden_size)
        self.out_channels = self.fpn.out_channels

    def forward(self, images):
        mean = images.new_tensor([.485, .456, .406])[:, None, None]
        std = images.new_tensor([.229, .224, .225])[:, None, None]
        with torch.no_grad():
            grid = self.body.patch_grid((images - mean) / std)
        if grid.shape[-2:] != (16, 16):
            raise ValueError("Expected a 16 by 16 generator grid")
        self.frame.size = images.shape[-2:]
        return self.fpn(self.adapter(grid) if self.adapter is not None else grid)


class _Anchors(AnchorGenerator):
    def __init__(self, frame):
        super().__init__(((32,), (64,), (128,), (256,)), ((.5, 1., 2.),) * 4)
        self.frame = frame

    def forward(self, image_list, feature_maps):
        device = feature_maps[0].device
        self.set_cell_anchors(feature_maps[0].dtype, device)
        strides = []
        for feature in feature_maps:
            pair = self.frame.stride(feature)
            dtype = torch.int64 if all(v.is_integer() for v in pair) else torch.float32
            strides.append(list(torch.tensor(pair, device=device, dtype=dtype).unbind()))
        grids = [f.shape[-2:] for f in feature_maps]
        levels = self.grid_anchors(grids, strides)
        return [torch.cat(levels) for _ in image_list.image_sizes]


class _Pool(MultiScaleRoIAlign):
    def __init__(self, frame):
        super().__init__(["0", "1", "2", "3"], 7, 2)
        self.frame = frame

    def forward(self, x, boxes, image_shapes):
        features = [x[name] for name in self.featmap_names]
        if self.map_levels is None:
            self.scales, self.map_levels = _setup_scales(
                features, image_shapes, self.canonical_scale, self.canonical_level)
        # Keep torchvision's level assignments, but recompute both sampling axes.
        levels = self.map_levels(boxes)
        result = features[0].new_zeros((len(levels), features[0].size(1), *self.output_size))
        for i, feature in enumerate(features):
            dy, dx = self.frame.stride(feature)
            selected = (levels == i).split([len(b) for b in boxes])
            mapped = [b[mask] * b.new_tensor([1 / dx, 1 / dy] * 2)
                      for b, mask in zip(boxes, selected)]
            values = roi_align(feature, mapped, self.output_size, sampling_ratio=self.sampling_ratio)
            result[levels == i] = values.to(result.dtype)
        return result


def build_detector(backbone, *, attentive=False):
    """Build the trainable detector around a frozen RAEv2Generator."""
    frame = _Frame()
    return FasterRCNN(_Pyramid(backbone, frame, attentive), num_classes=91,
                      rpn_anchor_generator=_Anchors(frame), box_roi_pool=_Pool(frame),
                      image_mean=[0., 0., 0.], image_std=[1., 1., 1.],
                      min_size=800, max_size=1333)
