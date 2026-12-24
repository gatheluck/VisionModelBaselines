"""Train the Table 35 ImageNet probes from fresh image crops."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from downstream.standardized_readout import ImageNetReadouts


def image_transform(train):
    crop = ([T.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(0.75, 4 / 3)),
             T.RandomHorizontalFlip()] if train else [T.Resize(256), T.CenterCrop(224)])
    return T.Compose([*crop, T.ToTensor(),
                      T.Normalize((.485, .456, .406), (.229, .224, .225))])


def training_loader(data, workers, rank, world, *, smoke=False):
    if workers not in (2, 8):
        raise ValueError("expected 2 or 8 workers")
    sampler = DistributedSampler(data, world, rank, shuffle=True, seed=0)
    return DataLoader(data, sampler=sampler, batch_size=4 if smoke else 32,
                      num_workers=0 if smoke else workers,
                      pin_memory=not smoke, drop_last=True)


def validation_indices(n, rank, world, *, final=False):
    """Preserve positions within batches for encoders with position-dependent noise."""
    if not 0 <= rank < world:
        raise ValueError("invalid evaluation rank")
    if final:
        return range(n)
    return [i for start in range(4 * rank, n, 4 * world)
            for i in range(start, min(start + 4, n))]


def average_gradients(parameters, world):
    if world > 1:
        for p in parameters:
            dist.all_reduce(p.grad)
            p.grad.div_(world)


@torch.no_grad()
def validate(predict, batches, device, n, *, replicas=1):
    state = random.getstate(), np.random.get_state()
    totals = torch.zeros(3, 3, device=device, dtype=torch.long)
    keys = ("l2", "bn", "l2bn")
    try:
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            for images, y in batches:
                outputs = predict(images.to(device))
                y = y.to(device)
                for row, key in zip(totals, keys):
                    logits = outputs[key].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("nonfinite validation logits")
                    hits = logits.topk(5, dim=1).indices.eq(y[:, None])
                    row[0] += hits[:, 0].sum()
                    row[1] += hits.sum()
                    row[2] += len(y)
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
    if dist.is_initialized():
        dist.all_reduce(totals)
    if n <= 0 or not (totals[:, 2] == n * replicas).all():
        raise ValueError("unexpected validation count")
    return {key: dict(n=n, top1=100 * a / count, top5=100 * b / count)
            for key, (a, b, count) in zip(keys, totals.tolist())}


def train_probes(root, encoder, width, workers, *, smoke=False):
    """Return trained ImageNetReadouts and per-epoch validation scores.

    Pass a frozen module or a factory returning one on the current device.
    For a full run initialize the process group and select a CUDA device first.
    """
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    if not smoke and (world != 8 or not torch.cuda.is_available()):
        raise ValueError("full training requires eight CUDA ranks")
    if smoke and world != 1:
        raise ValueError("smoke training requires one CPU process")
    device = torch.device("cpu") if smoke else torch.device("cuda", torch.cuda.current_device())
    seed = 17 * rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = ImageFolder(Path(root) / "train", transform=image_transform(True))
    val = ImageFolder(Path(root) / "val", transform=image_transform(False))
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("training and validation classes differ")
    loader = training_loader(train, workers, rank, world, smoke=smoke)
    if not smoke and (len(train), len(val), len(train.classes), len(loader)) != (
            1281167, 50000, 1000, 5004):
        raise ValueError("expected complete ImageNet-1K splits")
    if not isinstance(encoder, nn.Module):
        encoder = encoder()
    if any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("expected a frozen encoder")
    encoder.eval()
    head = nn.Linear(width, 1000)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    probes = ImageNetReadouts(head).to(device)
    opt, schedule = probes.optimization(len(loader))

    def predict(images):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not smoke):
            with torch.no_grad():
                features = encoder(images)
            return probes(features)

    history = []
    epochs = 1 if smoke else 100
    for epoch in range(epochs):
        probes.train()
        loader.sampler.set_epoch(epoch)
        for images, targets in loader:
            opt.zero_grad(set_to_none=True)
            loss = probes.loss(predict(images.to(device)), targets.to(device))
            loss.backward()
            average_gradients(probes.parameters(), world)
            opt.step()
            schedule.step()
        probes.eval()
        final = epoch == epochs - 1
        ids = validation_indices(len(val), rank, world, final=final)
        batches = DataLoader(Subset(val, ids), batch_size=4, num_workers=loader.num_workers,
                             pin_memory=loader.pin_memory)
        history.append(validate(predict, batches, device, len(val),
                                replicas=world if final else 1))
    return probes, history
