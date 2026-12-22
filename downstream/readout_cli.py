"""Fit paired controlled heads or three ImageNet probes from frozen features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from downstream.standardized_readout import ControlledPair, ImageNetReadouts, fit_channels

# Split lengths, batch, epochs, metric.
PLANS = {
    "ssv2": (168913, 24777, 8, 30, "top1_percent"),
    "ade20k": (20210, 2000, 16, 30, "miou_percent"),
    "nyuv2": (795, 654, 16, 30, "rmse_m"),
    "imagenet": (1281167, 50000, 256, 100, "top1_percent"),
}


def _read(folder, split, task, smoke):
    x, y = [np.load(folder / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("x", "y")]
    if x.dtype != np.float32 or not x.size or not y.size or x.ndim < 2 or len(x) != len(y):
        raise ValueError("expected matching nonempty features and labels")
    if not smoke and len(x) != PLANS[task][int(split == "val")]:
        raise ValueError("unexpected split length")
    if task in ("ssv2", "imagenet"):
        if x.ndim != 2 or y.ndim != 1:
            raise ValueError("classification requires a feature matrix and a label vector")
    else:
        if x.ndim != 4 or y.ndim != (4 if task == "nyuv2" else 3):
            raise ValueError("invalid dense cache")
        if not smoke and (x.shape[1:3] != (14, 14) or y.shape[-2:] != (224, 224)):
            raise ValueError("unexpected dense resolution")
    if task == "nyuv2":
        if y.shape[1] != 1 or y.dtype != np.float32:
            raise ValueError("expected float32 N,1,H,W depths")
    elif not np.issubdtype(y.dtype, np.integer):
        raise ValueError("expected integer labels")
    return x, y


def _batches(data, batch, task, device, epoch=None):
    x, y = data
    order = (torch.arange(len(x)) if epoch is None else
             torch.randperm(len(x), generator=torch.Generator().manual_seed(epoch)))
    for part in order.split(batch):
        if task == "imagenet" and epoch is not None and len(part) < batch:
            break
        a = torch.from_numpy(x[part.numpy()]).to(device)
        b = torch.from_numpy(y[part.numpy()]).to(device)
        if task == "nyuv2":
            if not torch.isfinite(b).all() or (b < 0).any():
                raise ValueError("use zero for invalid depth")
        else:
            b = b.long()
            bad = b >= {"imagenet": 1000, "ssv2": 174, "ade20k": 150}[task]
            if task == "ade20k":
                bad &= b != 255
            if bad.any() or (b < 0).any():
                raise ValueError("label outside task range")
        yield a, b


def _paired_head(task, width, shape):
    if task == "nyuv2":
        from downstream.nyuv2 import DPTDepthHead, masked_l1

        class Depth(DPTDepthHead):
            def forward(self, x):
                return super().forward(x.permute(0, 3, 1, 2).contiguous(), shape)

        return Depth(width), lambda z, y: masked_l1(z, y, y > 0)
    if task == "ade20k":
        class Segment(nn.Conv2d):
            def forward(self, x):
                logits = super().forward(x.permute(0, 3, 1, 2).contiguous())
                return F.interpolate(logits, size=shape, mode="bilinear", align_corners=False)

        head = Segment(width, 150, 1)
        criterion = nn.CrossEntropyLoss(ignore_index=255)
    else:
        head = nn.Linear(width, 174)
        criterion = nn.CrossEntropyLoss()
    nn.init.normal_(head.weight, std=.01)
    nn.init.zeros_(head.bias)
    return head, criterion


def _score(task, prediction, target):
    if not torch.isfinite(prediction).all():
        raise ValueError("nonfinite prediction")
    if task == "ade20k":
        keep = target != 255
        keys = 150 * target[keep] + prediction.argmax(1)[keep]
        return torch.bincount(keys, minlength=150**2).reshape(150, 150), int(keep.sum())
    if task == "nyuv2":
        keep = target > 0
        return (prediction[keep] - target[keep]).square().sum(dtype=torch.float64), int(keep.sum())
    first = prediction.topk(5, dim=1).indices[:, 0]
    return (first == target).sum(), len(target)


def _metric(task, total, count):
    if not count:
        raise ValueError("no valid validation targets")
    if task == "ade20k":
        hit = total.diag()
        union = total.sum(0) + total.sum(1) - hit
        return float(100 * (hit.double() / union)[union > 0].mean())
    value = float(total) / count
    return value**.5 if task == "nyuv2" else 100 * value


@torch.no_grad()
def _evaluate(task, model, stats, batches):
    count, totals = 0, {}
    model.eval()
    for x, y in batches:
        outputs = (model(x) if stats is None else
                   {k: h(stats.apply(x, k)) for k, h in model.items()})
        for k, z in outputs.items():
            contribution, weight = _score(task, z, y)
            totals[k] = totals.get(k, 0) + contribution
        count += weight
    return {k: _metric(task, t, count) for k, t in totals.items()}, count


def run(task, cache, out, smoke, device, seed=0):
    if seed < 0 or seed >= 2**32 or (task == "imagenet" and seed):
        raise ValueError("use a nonnegative 32-bit seed, zero for Table 35")
    if out.exists():
        raise FileExistsError(out)
    train, val = (_read(cache, part, task, smoke) for part in ("train", "val"))
    if train[0].shape[1:] != val[0].shape[1:] or train[1].shape[1:] != val[1].shape[1:]:
        raise ValueError("different train and validation dimensions")
    _, _, batch, epochs, metric = PLANS[task]
    if smoke:
        batch, epochs = min(batch, 8), 1
    width = train[0].shape[-1]
    torch.manual_seed(seed)
    stats = None
    if task == "imagenet":
        head = nn.Linear(width, 1000)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        model = ImageNetReadouts(head).to(device)
        optimizer, schedule = model.optimization(len(train[0]) // batch)
    else:
        stats = fit_channels(x for x, _ in _batches(train, batch, task, "cpu"))
        head, criterion = _paired_head(task, width, train[1].shape[-2:])
        pair = ControlledPair(head.to(device), stats)
        model = pair.heads
    updates = 0
    for epoch in range(epochs):
        model.train()
        for x, y in _batches(train, batch, task, device, seed + epoch):
            if stats is None:
                optimizer.zero_grad(set_to_none=True)
                model.loss(model(x), y).backward()
                optimizer.step()
                schedule.step()
            else:
                pair.step(x, y, criterion)
            updates += 1
    scores, count = _evaluate(task, model, stats, _batches(val, batch, task, device))
    report = dict(task=task, seed=seed, smoke=smoke, input="cached_features", batch=batch, epochs=epochs,
                  updates=updates, metric=metric, validation_count=count, scores=scores,
                  statistics_count=stats.count if stats else None)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(model.cpu().state_dict(), out / "heads.pt")
    if stats is not None:
        torch.save(dict(mean=stats.mean, variance=stats.variance), out / "statistics.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PLANS)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="one epoch on a small fixture")
    with torch.random.fork_rng(devices=[] if not torch.cuda.is_available() else None):
        run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
