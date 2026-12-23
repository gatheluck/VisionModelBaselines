"""Frozen LP components for the three smaller Table 30 DINOv3 releases."""
from downstream.hf_vision import build_vision

KIND = "dinov3_scale"
SUPPORTED_ADAPTATIONS = ("frozen",)
IMAGE_CLASSIFICATION = True
COMPONENT_ONLY = True
CAPTURE_PYRAMID = True
NATIVE_DETECTION = True
IMAGENET_PROBE_INTERPOLATION = "bilinear"
IMAGENET_EXECUTION = dict(tail_policy="discard", rank_seed_stride=17, distributed=True)
DENSE_EXECUTION = dict(tail_policy="discard", clip_frozen_detection=True)
VIDEO_RECIPE = dict(interpolation="bilinear", temporal_rng="torch", augmentation="plain", batch_mixing="torch")

# Width identifies the release. Validate the rest independently before loading weights.
SIZES = {768: (12, 12), 1024: (24, 16), 1280: (32, 20)}


def build(spec):
    if spec.get("arch") != "released" or spec.get("img_size") != 224:
        raise ValueError("Scaling requires a released 224-pixel DINOv3 profile")

    def expected(config):
        width = config.hidden_size
        if width not in SIZES:
            raise ValueError("Expected DINOv3-B, L or H+")
        depth, heads = SIZES[width]
        for key, value in (("embed_dim", width), ("depth", depth), ("num_heads", heads)):
            if spec.get(key, value) != value:
                raise ValueError(f"Backbone {key} disagrees with local DINOv3 configuration")
        return dict(hidden_size=width, num_hidden_layers=depth, num_attention_heads=heads,
                    patch_size=16, num_register_tokens=4, use_gated_mlp=width == 1280)

    return build_vision(spec, family="register_cls", expected=expected)
