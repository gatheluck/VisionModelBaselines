"""Training-only feature statistics and the three ImageNet probes (Table 35)."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F


def _check(x):
    if x.ndim < 2 or not x.numel() or not x.is_floating_point() or x.requires_grad:
        raise ValueError("expected nonempty frozen features with channels last")
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite features")


@dataclass(frozen=True)
class ChannelStats:
    """Population statistics of training rows, prior to variance regularization."""

    count: int
    mean: torch.Tensor
    variance: torch.Tensor

    def low_variance(self):
        return {cut: int((self.variance <= cut).sum()) for cut in (1e-8, 1e-6, 1e-4)}

    def apply(self, x, mode="standardize"):
        _check(x)
        if x.size(-1) != self.mean.numel():
            raise ValueError("different channel counts")
        x = x.float()
        mu = self.mean.to(device=x.device, dtype=x.dtype)
        scale = (self.variance + 1e-6).sqrt().to(mu)
        if mode == "raw":
            return x
        if mode == "standardize":
            return (x - mu) / scale
        if mode == "center":
            return x - mu
        if mode == "scale":
            return x / scale
        if mode == "rms":
            rms = (self.variance + self.mean.square()).mean().sqrt().to(mu)
            if not rms:
                raise ValueError("zero global RMS")
            return x / rms
        if mode == "householder":
            # Map the training mean onto the first coordinate without forming H.
            delta = self.mean.clone()
            delta[0] -= self.mean.norm()
            if not delta.norm():
                return x
            v = (delta / delta.norm()).to(mu)
            return x - 2 * (x @ v).unsqueeze(-1) * v
        raise ValueError(f"unknown intervention: {mode}")


def fit_channels(training_batches):
    """Stream channel-last batches, counting every training token exactly once."""
    n = 0
    for batch in training_batches:
        _check(batch)
        rows = batch.reshape(-1, batch.size(-1))
        if not n:
            total = torch.zeros(rows.size(1), device=rows.device, dtype=torch.float64)
            squares = torch.zeros_like(total)
        if rows.size(1) != total.numel() or rows.device != total.device:
            raise ValueError("inconsistent training batches")
        for chunk in rows.split(4096):
            values = chunk.double()
            total += values.sum(0)
            squares += values.square().sum(0)
            n += len(chunk)
    if not n:
        raise ValueError("empty training stream")
    mean = total / n
    variance = (squares / n - mean.square()).clamp_min(0)
    if not torch.isfinite(variance).all():
        raise ValueError("nonfinite training variance")
    return ChannelStats(n, mean, variance)


class ImageNetReadouts(nn.Module):
    """Compare independent classifiers on the same pre-L2 features."""

    def __init__(self, initial: nn.Linear):
        super().__init__()
        if initial.bias is None:
            raise ValueError("the ImageNet probe requires a bias")
        self.heads = nn.ModuleDict({k: deepcopy(initial) for k in ("l2", "bn", "l2bn")})
        self.norms = nn.ModuleDict({
            k: nn.BatchNorm1d(initial.in_features, eps=1e-6, affine=False)
            for k in ("bn", "l2bn")
        })
        self.to(device=initial.weight.device, dtype=torch.float32)
        self._checked = False

    def forward(self, features):
        _check(features)
        if features.ndim != 2 or features.dtype != torch.float32:
            raise ValueError("expected a frozen float32 matrix")
        local = features
        if self.training and dist.is_initialized() and dist.get_world_size() > 1:
            # Equal-size rank batches, as in the drop-last training loader.
            blocks = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(blocks, local.contiguous())
            features = torch.cat(blocks)
            start = dist.get_rank() * len(local)
        else:
            start = 0
        if self.training and not self._checked:
            lengths = features.norm(dim=1)
            if (len(features) < 2 or (lengths == 0).any()
                    or (lengths - 1).abs().max() <= 1e-4
                    or features.var(0).sum() <= 0):
                raise ValueError("need nonconstant features before L2 normalization")
            self._checked = True
        unit = F.normalize(features, dim=1)
        views = {"l2": unit, "bn": self.norms["bn"](features),
                 "l2bn": self.norms["l2bn"](unit)}
        return {key: head(views[key][start:start + len(local)])
                for key, head in self.heads.items()}

    def loss(self, outputs, target):
        losses = [F.cross_entropy(outputs[k].float(), target) for k in self.heads]
        total = torch.stack(losses).sum()
        if not torch.isfinite(total):
            raise ValueError("nonfinite probe loss")
        return total

    def optimization(self, steps_per_epoch):
        if type(steps_per_epoch) is not int or steps_per_epoch < 1:
            raise ValueError("positive integer steps_per_epoch required")
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1, momentum=0.9)
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100 * steps_per_epoch
        )


class ControlledPair:
    """Fit identical raw and standardized heads on the very same batches."""

    def __init__(self, initial, stats):
        self.stats = stats
        self.heads = nn.ModuleDict({
            key: deepcopy(initial) for key in ("raw", "standardize")
        })
        self.optimizer = torch.optim.AdamW(
            self.heads.parameters(), lr=0.001, weight_decay=0.01
        )

    def step(self, features, targets, criterion):
        self.heads.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = {
            key: criterion(head(self.stats.apply(features, key)), targets)
            for key, head in self.heads.items()
        }
        total = torch.stack(list(losses.values())).sum()
        if not torch.isfinite(total):
            raise ValueError("nonfinite controlled loss")
        total.backward()
        self.optimizer.step()
        return {key: loss.detach() for key, loss in losses.items()}


_TASKS = ("imagenet", "ade20k", "nyuv2", "ssv2")
_DROP = {"Barlow Twins", "SwAV", "SimCLR v1", "SimCLR v2"}


def _table(rows):
    import math

    table = {}
    for row in rows:
        epoch, method = int(row["epochs"]), row["method"]
        group = table.setdefault(epoch, {})
        if not method or method in group:
            raise ValueError("missing or duplicate method")
        scores = {task: float(row[task]) for task in _TASKS}
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("nonfinite readout score")
        group[method] = scores
    if set(table) != {100, 200, 300}:
        raise ValueError("expected the three controlled checkpoints")
    return table


def rank_comparison(raw_rows, controlled_rows):
    """Compare published full-split scores by method, with midranks for ties."""
    from downstream.representation_plane import _correlation, percentile_rank

    raw, standard = _table(raw_rows), _table(controlled_rows)
    methods = sorted(raw[100])
    if len(methods) != 32 or not _DROP.issubset(methods):
        raise ValueError("expected 32 controlled methods including the four outliers")
    report = {}
    for epoch in sorted(raw):
        pair = raw[epoch], standard[epoch]
        if any(sorted(group) != methods for group in pair):
            raise ValueError("different method sets")
        report[epoch] = {}
        for task in _TASKS:
            # Rank 1 is best, including for depth error.
            sign = 1 if task == "nyuv2" else -1
            a, b = [[sign * group[m][task] for m in methods] for group in pair]
            kept = [i for i, m in enumerate(methods) if m not in _DROP]
            ranks = [percentile_rank(values) * len(methods) for values in (a, b)]
            report[epoch][task] = {
                "rho": _correlation(a, b),
                "rho_without_four": _correlation([a[i] for i in kept], [b[i] for i in kept]),
                "ranks": dict(zip(methods, zip(*ranks))),
            }
    return report


def shift_summary(task, raw, dense, axis):
    """Table 36 paired differences in the task's original metric units."""
    from math import isfinite
    from statistics import median

    if task not in ("ade20k", "nyuv2", "ssv2"):
        raise ValueError("unsupported shift task")
    if not raw or raw.keys() != dense.keys() or raw.keys() != axis.keys():
        raise ValueError("unpaired shifts")
    if not all(isfinite(v) for arm in (raw, dense, axis) for v in arm.values()):
        raise ValueError("nonfinite shift score")
    diff = [dense[m] - axis[m] for m in raw]
    return {
        "median": median(diff),
        "dense_worse": sum(d > 0 if task == "nyuv2" else d < 0 for d in diff),
        "largest": max(map(abs, diff)),
        "dense_change": median(dense[m] - raw[m] for m in raw),
        "axis_change": median(axis[m] - raw[m] for m in raw),
    }


def intervention_report(rows, task):
    """Recompute the AdamW shift and reference correlations from diagnostic rows."""
    from downstream.representation_plane import _correlation

    code, prefix = {"ade20k": ("ade", "A"), "nyuv2": ("nyu", "N"),
                    "ssv2": ("ssv2", "S")}[task]
    arms = {
        (group, prefix + "_truth" + suffix): {}
        for group, suffix in (("v3", ""), ("v3", "_std"), ("geom", "_shift10"),
                              ("geom", "_shiftaxis10"))
    }
    for row in rows:
        if (row["epoch"], row["seed"], row["task"]) != ("300", "0", code):
            continue
        arm = arms.get((row["set"], row["recipe"]))
        if arm is None:
            continue
        method = row["method"]
        if not method or method in arm:
            raise ValueError("missing or duplicate method in diagnostic arm")
        arm[method] = float(row["value"])
    raw, standard, dense, axis = arms.values()
    if len(raw) != 32 or raw.keys() != standard.keys():
        raise ValueError("expected paired diagnostics for 32 methods")
    keys = sorted(raw)
    return {
        "rho": _correlation([raw[k] for k in keys], [standard[k] for k in keys]),
        "shift": shift_summary(task, raw, dense, axis),
    }
