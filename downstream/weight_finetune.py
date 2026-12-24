"""Appendix H.15 CIFAR-100 fine-tuning of paired CTRL checkpoints (Table 50)."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from downstream.weight_space import _layout, rescale


@torch.no_grad()
def check_equivalence(model, original, transformed, factor, size):
    model.double().eval()
    model.load_state_dict(original)
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.eps /= factor ** 2
    images = torch.randn((2, 3, size, size), dtype=torch.float64,
                         generator=torch.Generator().manual_seed(7))
    reference = model(images)
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.eps *= factor ** 2
    model.load_state_dict(transformed)
    error = (model(images) - reference).abs().max().item()
    if not math.isfinite(error) or error > 1e-9 * (1 + reference.abs().max().item()):
        raise ValueError("The transformed backbone failed the adjusted-epsilon comparison")
    return error


def _backbone(classes):
    import timm
    return timm.create_model("vit_base_patch16_224", pretrained=False,
                             num_classes=classes, global_pool="token")


def prepare(state, arm, *, factory=_backbone, size=224):
    factors = {"orig": 1., "resid0.25": .25, "resid4": 4., "resid16": 16., "lngain": 1.}
    factors.update(resid4eps=4., lrwrites4=1., canon=1.)
    if arm not in factors:
        raise ValueError("Unsupported fine-tuning arm")
    scale = factors[arm]
    if arm == "canon":
        from downstream.weight_features import canonical
        changed, scale = canonical(state)
    else:
        changed = rescale(state, scale, arm="lngain" if arm == "lngain" else "residual")
    error = check_equivalence(factory(0), state, changed, scale, size)
    model = factory(100)
    missing, extra = model.load_state_dict(changed, strict=False)
    if set(missing) != {"head.weight", "head.bias"} or extra:
        raise ValueError("Only the classifier may be missing")
    nn.init.zeros_(model.head.weight)
    nn.init.zeros_(model.head.bias)
    if arm == "resid4eps":
        for layer in model.modules():
            if isinstance(layer, nn.LayerNorm):
                layer.eps *= scale ** 2
    model.slow_writes = arm == "lrwrites4"
    return model, error


def optimizer(model, lr, *, slow_writes=False):
    params = model.parameters()
    if slow_writes:
        named = dict(model.named_parameters())
        backbone = {k: v for k, v in named.items() if k not in ("head.weight", "head.bias")}
        _, writes, _ = _layout(backbone)
        if len(writes) != 52:
            raise ValueError("Expected 52 residual-write parameters")
        params = [dict(params=[v for k, v in named.items() if k in writes], lr=lr / 4),
                  dict(params=[v for k, v in named.items() if k not in writes], lr=lr)]
    return torch.optim.AdamW(params, lr=lr, weight_decay=.05)


def fit(model, train, validation, *, device="cuda", epochs=5, lr=.0001):
    if epochs not in (5, 15) or lr not in (.0001, .00005, .000025):
        raise ValueError("Unsupported schedule")
    steps = len(train)
    if not steps or not len(validation):
        raise ValueError("Training and validation must each contain at least one batch")

    def multiplier(step):
        if step < steps:
            return (step + 1) / steps
        return (1 + math.cos(math.pi * (step - steps) / ((epochs - 1) * steps))) / 2

    model.to(device)
    opt = optimizer(model, lr, slow_writes=getattr(model, "slow_writes", False))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = seen = 0
        for images, labels in train:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.item() * len(labels)
            seen += len(labels)
        model.eval()
        correct = count = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            for images, labels in validation:
                predictions = model(images.to(device)).argmax(1)
                correct += (predictions == labels.to(device)).sum().item()
                count += len(labels)
        history.append(dict(epoch=epoch, train_loss=total / seen, val_top1=100. * correct / count))
    return history


def loaders(root, seed):
    from torchvision import transforms as T
    from torchvision.datasets import ImageFolder
    norm = T.Normalize([.485, .456, .406], [.229, .224, .225])
    train = ImageFolder(root / "train", T.Compose([
        T.RandomResizedCrop(224, scale=(.5, 1.)), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
    val = ImageFolder(root / "val", T.Compose([T.Resize(224), T.ToTensor(), norm]))
    if (len(train), len(val), len(train.classes)) != (50000, 10000, 100) or train.classes != val.classes:
        raise ValueError("Expected the complete matching CIFAR-100 splits")
    options = dict(num_workers=8, pin_memory=True)
    return (torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, drop_last=True,
                                        generator=torch.Generator().manual_seed(seed), **options),
            torch.utils.data.DataLoader(val, batch_size=256, **options))


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--epochs", type=int, default=5, choices=(5, 15))
    parser.add_argument("--lr", type=float, default=.0001, choices=(.0001, .00005, .000025))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    state = torch.load(args.state, map_location="cpu", weights_only=True)
    model, error = prepare(state, args.arm)
    history = fit(model, *loaders(args.data, args.seed), epochs=args.epochs, lr=args.lr)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(method=args.method, arm=args.arm, seed=args.seed, history=history,
                       epochs=args.epochs, lr=args.lr, max_abs=error, final_top1=history[-1]["val_top1"]), stream, allow_nan=False)


if __name__ == "__main__":
    main()
