"""Train fixed-feature interventions for one controlled model and optimizer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from downstream.readout_cli import PLANS, _batches, _metric, _paired_head, _read, _score
from downstream.readout_diagnostics import GradientRatio, shift_vector
from downstream.standardized_readout import fit_channels


def sizes(task):
    train, val = PLANS[task][:2]
    return (33784 if task == "ssv2" else train, val,
            {"ade20k": 101, "ssv2": 1698, "nyuv2": 80}[task])


def transforms(stats, optimizer, device):
    """Fit all geometry on the original training bank, before the SGD split."""
    def shifted(mode, k):
        offset = shift_vector(stats, mode, k).to(device)
        return lambda x: x + offset

    names = ["raw"]
    if optimizer != "adam":
        names.append("standardize")
    if optimizer == "adamw":
        names.extend(["center", "scale", "rms"])
    views = {key: lambda x, k=key: stats.apply(x, k) for key in names}
    views.update(dense10=shifted("dense", 10), axis10=shifted("axis", 10))
    mean = stats.mean.cpu().numpy()
    if optimizer != "adam":
        if not np.linalg.norm(mean):
            raise ValueError("Undefined mean direction")
        delta = mean.copy()
        delta[0] -= np.linalg.norm(mean)
        if delta.any():
            delta /= np.linalg.norm(delta)
        reflection = torch.as_tensor(np.eye(len(mean)) - 2 * np.outer(delta, delta),
                                     dtype=torch.float32, device=device)
        views["householder"] = lambda x: x @ reflection
    if optimizer == "adamw":
        q, r = np.linalg.qr(np.random.default_rng(20261216).normal(size=(len(mean), len(mean))))
        rotation = torch.as_tensor(q * np.sign(r.diagonal()), dtype=torch.float32, device=device)
        views.update(dense3=shifted("dense", 3), dense30=shifted("dense", 30),
                     rotate=lambda x: x @ rotation)
    if optimizer == "adamw":
        for name in ("lr1e-4", "lr1e-2"):
            views[name] = views["raw"]
    return views


class _Selection:
    """Keep the training order without copying a dense feature bank."""
    def __init__(self, source, index):
        self.source = source
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, rows):
        return self.source[self.index[rows]]


def choose(task, scores):
    if not scores or not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("Invalid held scores")
    sign = 1 if task == "nyuv2" else -1
    return min(scores, key=lambda rate: (sign * scores[rate], rate))


@torch.no_grad()
def _evaluate(task, model, view, batches):
    model.eval()
    total = count = 0
    for x, y in batches:
        value, n = _score(task, model(view(x)), y)
        total = total + value
        count += n
    score = _metric(task, total, count)
    if not math.isfinite(score):
        raise ValueError("Invalid evaluation")
    return score


def run(task, optimizer, cache, out, smoke, device):
    if out.exists():
        raise FileExistsError(out)
    train, val = (_read(cache, split, task, True) for split in ("train", "val"))
    n, v, h = sizes(task)
    if not smoke and ((len(train[0]), len(val[0])) != (n, v) or
                      (task != "ssv2" and (train[0].shape[1:3] != (14, 14)
                                           or train[1].shape[-2:] != (224, 224)))):
        raise ValueError("Wrong intervention split or resolution")
    if any(a.shape[1:] != b.shape[1:] for a, b in zip(train, val)):
        raise ValueError("Incompatible validation data")
    width, resolution = train[0].shape[-1], train[1].shape[-2:]
    batch, epochs, metric = PLANS[task][2:]
    if smoke:
        epochs = 1

    def stream(data, epoch=None):
        return _batches(data, batch, task, device, epoch)

    stats = fit_channels(x for x, _ in stream(train))
    if optimizer == "sgd":
        mask = np.load(cache / "held.npy", allow_pickle=False)
        if (mask.dtype != np.bool_ or mask.shape != (len(train[0]),) or
                not 0 < mask.sum() < len(mask) or (not smoke and mask.sum() != h)):
            raise ValueError("Invalid held mask")
        held = tuple(_Selection(a, np.flatnonzero(mask)) for a in train)
        train = tuple(_Selection(a, np.flatnonzero(~mask)) for a in train)
    rates = [10.**i for i in range(-5, 5)] if optimizer == "sgd" else [.001]
    report = dict(task=task, metric=metric, optimizer=optimizer, smoke=smoke,
                  epochs=epochs, batch=batch, seed=0, statistics_count=stats.count,
                  updates_per_head=epochs * math.ceil(len(train[0]) / batch),
                  scores={}, ratios={}, held_scores={}, selected_rates={})
    weights = {}
    for name, view in transforms(stats, optimizer, device).items():
        if optimizer == "adam":
            meter = GradientRatio(fit_channels(view(x) for x, _ in stream(train)).mean)
        trial_scores = {}
        for lr in ([float(name[2:])] if name.startswith("lr") else rates):
            torch.manual_seed(0)
            model, criterion = _paired_head(task, width, resolution)
            model.to(device)
            if optimizer == "sgd":
                opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            elif optimizer == "adam":
                opt = torch.optim.Adam(model.parameters(), lr=lr)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
            for epoch in range(epochs):
                for x, y in stream(train, epoch):
                    opt.zero_grad(set_to_none=True)
                    loss = criterion(model(view(x)), y)
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss for {name} at {lr}")
                    loss.backward()
                    if optimizer == "adam":
                        meter.update(model.project[0] if task == "nyuv2" else model)
                    opt.step()
                if optimizer == "sgd":
                    scheduler.step()
            if optimizer == "sgd":
                trial_scores[lr] = _evaluate(task, model, view, stream(held))
                if choose(task, trial_scores) != lr:
                    continue
            weights[name] = model.cpu().state_dict()
            report["selected_rates"][name] = lr
        if optimizer == "sgd":
            report["held_scores"][name] = trial_scores
        if optimizer == "adam":
            report["ratios"][name] = meter.report()
        model.load_state_dict(weights[name])
        report["scores"][name] = _evaluate(task, model.to(device), view, stream(val))
    prefix = {"ssv2": "S_truth", "ade20k": "A_truth", "nyuv2": "N_truth"}[task]
    aliases = {"standardize": "std", "rotate": "rot", "rms": "gscale", "axis10": "shiftaxis10",
               "dense3": "shift3", "dense10": "shift10", "dense30": "shift30", "householder": "align"}
    report["recipes"] = {}
    for name, value in report["scores"].items():
        label = aliases.get(name, name)
        if optimizer != "adamw":
            label = optimizer + "_" + label
        report["recipes"][prefix if label == "raw" else prefix + "_" + label] = value
    out.mkdir(parents=True, exist_ok=False)
    torch.save(weights, out / "heads.pt")
    torch.save(dict(mean=stats.mean.cpu(), variance=stats.variance.cpu()), out / "statistics.pt")
    (out / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ade20k", "nyuv2", "ssv2"))
    parser.add_argument("optimizer", choices=("adamw", "adam", "sgd"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    with torch.random.fork_rng(devices=[] if not torch.cuda.is_available() else None):
        run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
