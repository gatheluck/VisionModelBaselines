"""Connect frozen RAEv2 generator features to the five revised LP and AP readers."""

import torch
from torch import nn

from downstream.captured_readers import SINGLE_BLOCK


class _Features(nn.Module):
    def __init__(self, generator, profile):
        super().__init__()
        self.generator = generator.requires_grad_(False)
        self.reader_profile = profile
        self.out_channels = generator.hidden_size

    def forward_features(self, images):
        return self.generator.patch_grid(images)

    def video_tokens(self, clips):
        return self.generator.video_frame_tokens(clips)

    def classification_features(self, inputs, adaptation, video=False):
        if video:
            return self.generator.video_global(inputs)
        return self.generator.global_feat(inputs)


def build_probe(generator, task, method):
    """Take ownership of the generator and construct a single task model."""
    if method not in ("LP", "AP"):
        raise ValueError("Generator heads support LP and AP only")
    if task == "coco":
        from downstream.raev2_detection import build_detector
        return build_detector(generator, attentive=method == "AP")
    if task == "imagenet1k":
        from downstream.imagenet import ImageClassifier as Head
    elif task == "ssv2":
        from downstream.ssv2 import FrozenFrameAverageClassifier as Head
    elif task == "ade20k":
        from downstream.ade20k import FrozenSegModel as Head
    elif task == "nyuv2":
        from downstream.nyuv2 import CAPTURE_PROFILE, FrozenDepthModel as Head
    else:
        raise ValueError("Unknown generator task")
    profile = SINGLE_BLOCK if method == "AP" else None
    options = {"profile": CAPTURE_PROFILE} if task == "nyuv2" else {}
    return Head(_Features(generator, profile), reader_profile=profile,
                adaptation="attentive" if profile else "frozen", **options)


def _parameter_name(name):
    for old, new in (("head.fc.", "classifier."), ("head.conv.", "head."),
                     ("backbone.body_fn.adapter.", "backbone.adapter.")):
        if name.startswith(old):
            name = new + name[len(old):]
            break
    if not name.startswith(("adapter.", "reader.", "backbone.adapter.")):
        return name
    aliases = {"norm1": "query_norm", "norm2": "mlp_norm", "norm_q": "query_norm",
               "norm_kv": "context_norm", "norm_mlp": "mlp_norm", "attn": "attention",
               "in_proj": "input_projection", "out_proj": "output_projection"}
    parts = name.split(".")
    return ".".join(part if i and parts[i-1] in ("attention", "attn") else aliases.get(part, part)
                    for i, part in enumerate(parts))


@torch.no_grad()
def load_head(model, tensors):
    """Validate every trainable tensor before copying any of them. No backbone state."""
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    ready = {}
    for name, tensor in tensors.items():
        key = name if name in params else _parameter_name(name)
        if key in ready or key not in params or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Unexpected or duplicate head parameter: {name}")
        if key == "reader.queries" and tensor.shape == (1, 32, 512):
            tensor = tensor.squeeze(0)
        if (tensor.shape != params[key].shape or tensor.dtype != params[key].dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Incompatible head parameter: {name}")
        ready[key] = tensor
    if not params or ready.keys() != params.keys():
        raise ValueError("Incomplete task head")
    for key, value in ready.items():
        params[key].copy_(value)
