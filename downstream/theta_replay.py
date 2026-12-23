"""Theta extraction and held-run queries for Table 2 and Appendix H.4."""

from downstream.weight_space import epoch_predictions


def encode(pipe, model, *, layout=(164, 85798656, 335151, 128)):
    """Return the FP32 mean over non-padding tokens of a headless CTRL ViT."""
    import torch

    with torch.inference_mode():
        result = pipe.encode(model, batch_size=1, lape=None)
        windows = pipe.prepare_state(result.state_dict, lape=None)
        count, parameters, tokens, width = layout
        if len(windows) != count or len(result.latents) != count or count == 0:
            raise ValueError("Unexpected Theta window count")
        selected = []
        elements = 0
        for window, values in zip(windows, result.latents):
            mask = window.mask
            if mask.ndim != 2 or values.shape != (len(mask), width) or values.dtype != torch.float32:
                raise ValueError("Expected one FP32 posterior mean per token")
            elements += int(mask.sum())
            selected.append(values[mask.any(-1).to(values.device)].cpu())
        matrix = torch.cat(selected)
        if elements != parameters or len(matrix) != tokens or not torch.isfinite(matrix).all():
            raise ValueError("Invalid parameter coverage or latent values")
        mean = matrix.mean(0)
        if not torch.isfinite(mean).all():
            raise ValueError("Invalid Theta average")
        return mean.numpy()


def distances(original, full, control):
    """Appendix H.4: median distance ratios for the epoch-100 copies."""
    import numpy as np

    x, y, z = (np.asarray(v, dtype=np.float64) for v in (original, full, control))
    start, end, moved, baseline = x[:, 0], x[:, 2], y[:, 0], z[:, 0]

    def norm(v):
        return np.linalg.norm(v, axis=1)

    def cosine(a, b):
        # Squared chord length is twice the cosine distance.
        return norm(a / norm(a)[:, None] - b / norm(b)[:, None]) ** 2

    gap = cosine(start, end)
    if not np.all(gap > 0):
        raise ValueError("Undefined relative cosine distance")
    return dict(to_target_cosine=float(np.median(cosine(moved, end) / gap)),
                to_target_euclidean=float(np.median(norm(moved - end) / norm(start - end))),
                to_control_cosine=float(np.median(cosine(moved, baseline) / gap)))


def displacement(original, copy):
    """Query the fixed original pool with copies, grouped by source epoch."""
    import numpy as np

    x, y = (np.asarray(v, dtype=np.float64) for v in (original, copy))
    if (x.ndim != 3 or x.shape[1] != 3 or len(x) < 2 or y.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected two aligned finite panels, runs by three epochs by features")
    pair = np.stack((x, y))
    length = np.linalg.norm(pair, axis=-1, keepdims=True)
    direction = x[:, 2] - x[:, 0]
    squared = np.sum(direction**2, axis=-1)
    if (length == 0).any() or (squared == 0).any():
        raise ValueError("Zero embedding or coincident training endpoints")
    unit = pair / length
    base, query = unit.reshape(2, -1, x.shape[-1])
    matches = (query @ base.T).argmax(axis=1).reshape(-1, 3)
    target = np.arange(len(x)*3).reshape(-1, 3)[:, ::-1]
    projection = ((y - x) * direction[:, None]).sum(-1) / squared[:, None]

    def readings(data):
        ref, moved = epoch_predictions(data[0], data)
        delta = moved - ref
        gap = ref[:, 2] - ref[:, 0]
        fraction = [float(np.median(d[gap != 0] / gap[gap != 0])) if gap.any() else None
                    for d in delta.T]
        return ref, moved, delta, fraction

    reference, prediction, shift, fraction = readings(pair)
    other = matches // 3 != np.arange(len(x))[:, None]
    counts = [np.bincount(row[mask] % 3, minlength=3).tolist()
              for row, mask in zip(matches.T, other.T)]
    return dict(nearest_other_epoch=counts, probe=prediction.mean(0).tolist(), original=reference.mean(0).tolist(),
                projection=np.median(projection, axis=0).tolist(),
                positive=(shift > 0).sum(0).tolist(), shift=shift.mean(0).tolist(),
                nearest_own_target=(matches == target).sum(0).tolist(),
                fraction=fraction, unit_fraction=readings(unit)[3])


FACTORS = {"shrink": .646, "full": .646, "full_inv": 1 / .646,
           "full_half": .5, "full_2x": 2., "control": .646}


def transform(state, arm):
    from downstream.weight_space import rescale
    if arm == "original":
        return state
    if arm not in FACTORS:
        raise ValueError("Unknown weight transformation")
    factor = FACTORS[arm]
    if arm == "control":
        return {k: t.detach().double() * factor for k, t in state.items()}
    return rescale(state, factor, arm="residual" if arm == "shrink" else "full")


def extract(weights, source, output, arm):
    import numpy as np
    import timm
    import torch
    from theta import WeightSpacePipeline

    if output.exists():
        raise FileExistsError(output)
    if not weights.is_dir():
        raise FileNotFoundError(weights)
    pipe = WeightSpacePipeline.from_pretrained(
        str(weights.resolve()), torch_dtype=torch.float32, local_files_only=True,
        use_amp=False).to("cuda")
    pipe.model.eval().requires_grad_(False)
    net = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0).eval()
    state = torch.load(source, map_location="cpu", weights_only=True)
    net.load_state_dict(transform(state, arm), strict=True)
    vector = encode(pipe, net)
    with output.open("xb") as stream:
        np.save(stream, vector, allow_pickle=False)


def main():
    import argparse
    import json
    from pathlib import Path

    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    stats = modes.add_parser("report")
    stats.add_argument("panel", type=Path)
    inference = modes.add_parser("extract")
    inference.add_argument("weights", type=Path)
    inference.add_argument("source", type=Path)
    inference.add_argument("output", type=Path)
    inference.add_argument("--arm", choices=["original", *FACTORS], default="original")
    args = parser.parse_args()
    if args.mode == "report":
        with np.load(args.panel, allow_pickle=False) as data:
            x = data["original"]
            if x.shape != (24, 3, 128):
                raise ValueError("Expected 24 runs at three epochs with 128 features")
            summary = {name: displacement(x, data[name]) for name in FACTORS}
            summary["full"]["distances"] = distances(x, data["full"], data["control"])
        print(json.dumps(summary, allow_nan=False, indent=2))
    else:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(20261211)
        torch.set_num_threads(8)
        extract(args.weights, args.source, args.output, args.arm)


if __name__ == "__main__":
    main()
