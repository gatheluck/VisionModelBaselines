"""Recompute v68 Tables 24 and 38 and train SSv2 heads from cached features."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "arxiv68"
HEADS = ("l2", "bn", "l2bn", "raw")
MODELS = ("DINOv3-7B", "SigLIP 2-G", "V-JEPA 2.1-g", "VGGT-Ω")
_STANDARD = (1e-4, 1e-3, 0.01, 0.1, 1)
_ADAM = (1e-6, 1e-5, 1e-4, 1e-3, 0.01)
_AIM = (1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 1)
_SPECIAL = {
    "DINOv2": _ADAM,
    "Franca": _ADAM,
    "LeJEPA": _ADAM[1:] + (0.1,),
    "VAE": _STANDARD + (10, 100),
    "Jigsaw Puzzles": _STANDARD + (10,),
    "SimSiam": _STANDARD + (30,),
    "MSN": _STANDARD + (6.4,),
    "iBOT": (1e-4, 2e-4, 1e-3, 0.01, 0.1, 1),
    "DINO": (1e-4, 1e-3, 0.004, 0.01, 0.1, 1),
    "AIM": _AIM,
    "V-JEPA": _AIM + (3, 10, 30),
    "DINOv3": (1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.05, 0.1, 0.5, 1, 5),
}
_METHODS = set(_SPECIAL) | {
    "Barlow Twins",
    "BYOL",
    "CMC",
    "Colorization",
    "Context Encoder",
    "Context Prediction",
    "I-JEPA",
    "Instance Discrimination",
    "Jigsaw Puzzles++",
    "MAE",
    "MoCo v1",
    "MoCo v2",
    "MoCo v3",
    "PIRL",
    "Rotation",
    "SeLa",
    "SimCLR v1",
    "SimCLR v2",
    "SplitBrain",
    "SwAV",
}


def select(model, trials):
    """Map effective rates to validation histories. Reject unidentified ties."""
    if model not in _METHODS or sorted(trials) != list(_SPECIAL.get(model, _STANDARD)):
        raise ValueError(f"Unexpected trial grid for {model}")
    scores = {}
    for lr, values in trials.items():
        if not values or not all(0 <= x <= 100 for x in values):
            raise ValueError("Expected a sequence of Top-1 percentages")
        scores[lr] = values[-1] if model == "Rotation" else max(values)
    winner = max(scores, key=scores.get)
    if (
        winner in (min(scores), max(scores))
        or list(scores.values()).count(scores[winner]) != 1
    ):
        raise ValueError("Expected a unique interior optimum")
    return winner, scores[winner]


def _rows(root, name):
    with (Path(root) / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def verify(root=DATA):
    """Check effective rate, printed best accuracy and final three-seed means."""
    trials = defaultdict(dict)
    references = {}
    for r in _rows(root, "grid.csv"):
        key = r["model"], int(r["epochs"])
        lr = float(r["rate"])
        ref = float(r["selected"]), r["grid"], r["ctrl"]
        if lr in trials[key] or references.setdefault(key, ref) != ref:
            raise ValueError("Duplicate trial or conflicting reference")
        score = float(r["score"])
        if not math.isfinite(score) or abs(score * 500 - round(score * 500)) > 1e-6:
            raise ValueError("Invalid correct count for 50,000 images")
        trials[key][lr] = [score]
    if set(trials) != {(m, e) for m in _METHODS for e in (100, 200, 300)}:
        raise ValueError("Missing or unknown CTRL condition")
    ctrl = {
        (r["method"], int(r["epochs"])): r["imagenet"]
        for r in _rows(root, "controlled.csv")
    }
    for key, grid in trials.items():
        lr, score = select(key[0], grid)
        expected, shown, baseline = references[key]
        if (
            baseline != ctrl.get(key)
            or lr != expected
            or f"{score:.2f}" != shown
            or not 0 <= float(baseline) <= float(shown)
        ):
            raise ValueError(f"Selection mismatch: {key}")

    unified = {
        (r["model"], r["method"]): r["mean"]
        for r in _rows(root, "unified.csv")
        if r["task"] == "SSv2"
    }
    seeds = defaultdict(dict)
    means = {}
    for r in _rows(root, "heads.csv"):
        key = r["model"], r["head"]
        for method in ("LP", "AP"):
            if unified.get((key[0], method)) != r[method]:
                raise ValueError("Unexpected Table 38 reference")
        seed = int(r["seed"])
        score = float(r["score"])
        if seed in seeds[key] or means.setdefault(key, r["mean"]) != r["mean"]:
            raise ValueError("Repeated seed or conflicting mean")
        hits = score * 24777 / 100
        if not 0 <= score <= 100 or abs(hits - round(hits)) > 0.002:
            raise ValueError("Invalid rounded accuracy for 24,777 clips")
        seeds[key][seed] = score
    if set(seeds) != {(m, h) for m in MODELS for h in HEADS}:
        raise ValueError("Missing or unknown SSv2 condition")
    for key, runs in seeds.items():
        if set(runs) != {0, 1, 2} or f"{sum(runs.values()) / 3:.2f}" != means[key]:
            raise ValueError(f"SSv2 trial mismatch: {key}")
    return {
        "grid_trials": sum(map(len, trials.values())),
        "grid_selections": len(trials),
        "video_trials": sum(map(len, seeds.values())),
        "video_means": len(seeds),
    }


def rate(step, steps):
    """Table 38 step size, including five warm-up epochs."""
    if step < 5 * steps:
        return 1e-6 + (0.1 - 1e-6) * step / (5 * steps)
    return 0.05 * (1 + math.cos(math.pi * (step - 5 * steps) / (45 * steps)))


def _classifier(width):
    import torch
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleDict({h: nn.Linear(width, 174) for h in HEADS})
            self.norms = nn.ModuleDict(
                {
                    h: nn.BatchNorm1d(width, affine=False, eps=1e-6)
                    for h in ("bn", "l2bn")
                }
            )
            for parameter in self.parameters():
                nn.init.zeros_(parameter)

        def forward(self, x):
            unit = nn.functional.normalize(x)
            inputs = {
                "l2": unit,
                "raw": x,
                "bn": self.norms["bn"](x),
                "l2bn": self.norms["l2bn"](unit),
            }
            # Match separate rounding of the matrix product and bias addition.
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                return {
                    h: (inputs[h] @ layer.weight.T + layer.bias.bfloat16()).float()
                    for h, layer in self.layers.items()
                }

    return Classifier()


def train(views, labels, val, targets, *, seed, device="cpu", epochs=50):
    """Train one seed. A shorter run stops early without changing the schedule."""
    import torch

    if (
        views.ndim != 3
        or views.shape[0] != 8
        or views.shape[1] < 256
        or views.shape[2] == 0
    ):
        raise ValueError("Expected eight views and at least one batch of 256 clips")
    _, count, width = views.shape
    if val.ndim != 2 or not len(val) or val.shape[1] != width:
        raise ValueError("Validation features must have the training width")
    if seed not in (0, 1, 2) or not 1 <= epochs <= 50:
        raise ValueError("Unexpected seed or training length")
    for y, n in ((labels, count), (targets, len(val))):
        if y.shape != (n,) or y.dtype != torch.long or y.min() < 0 or y.max() >= 174:
            raise ValueError("Expected one class ID per clip")
    views, labels = views.detach().cpu(), labels.cpu()
    model = _classifier(width).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4
    )
    steps = count // 256
    initial = torch.randint(
        8,
        (count,),
        generator=torch.Generator(device="cpu").manual_seed(777 + seed),
        device="cpu",
    )
    for epoch in range(epochs):
        order = torch.randperm(
            count,
            generator=torch.Generator(device="cpu").manual_seed(seed + epoch),
            device="cpu",
        )
        for step, i in enumerate(order[: steps * 256].split(256)):
            x = views[(initial[i] + epoch) % 8, i].to(device, dtype=torch.float32)
            y = labels[i].to(device)
            optimizer.param_groups[0]["lr"] = rate(epoch * steps + step, steps)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(
                torch.nn.functional.cross_entropy(z, y) for z in model(x).values()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite classification loss")
            loss.backward()
            optimizer.step()
    model.eval()
    hits = dict.fromkeys(HEADS, 0)
    with torch.no_grad():
        for x, y in zip(val.split(1024), targets.split(1024)):
            for h, z in model(x.to(device, dtype=torch.float32)).items():
                if not torch.isfinite(z).all():
                    raise ValueError("Nonfinite validation logits")
                hits[h] += int((z.topk(5).indices[:, 0] == y.to(device)).sum())
    return model, {h: 100 * n / len(val) for h, n in hits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.features is None:
        print(json.dumps(verify()))
    else:
        import torch

        cache = torch.load(args.features, map_location="cpu", weights_only=True)
        for seed in range(3):
            _, top1 = train(
                cache["views"],
                cache["labels"],
                cache["val"],
                cache["targets"],
                seed=seed,
                device=args.device,
            )
            print(json.dumps({"seed": seed, "top1": top1}), flush=True)
