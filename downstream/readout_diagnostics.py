"""Training-token statistics and first-layer measurements for Tables 37 and 38."""

import numpy as np
import torch
from torch import nn

from downstream.standardized_readout import fit_channels


def shift_vector(stats, mode, k=10):
    """Return the FP32 shift to add on the last axis of every feature batch."""
    spread = (stats.variance.double() + 1e-6).sqrt().cpu().numpy()
    if spread.ndim != 1 or not spread.size or not np.isfinite(spread).all():
        raise ValueError("Invalid training spread")
    if mode == "axis" and k == 10:
        unit = np.zeros_like(spread)
        unit[np.argsort(spread, kind="stable")[(spread.size-1)//2]] = 1
    elif mode == "dense" and k in (3, 10, 30):
        unit = np.random.default_rng(20261215).standard_normal(spread.size)
        unit /= np.linalg.norm(unit)
    else:
        raise ValueError("Expected axis at 10 or dense at 3, 10 or 30")
    return torch.as_tensor(k * np.linalg.norm(spread) * unit,
                           dtype=torch.float32, device=stats.mean.device)


@torch.no_grad()
def layer_norm_report(layer, training):
    """Measure the final affine LayerNorm on its channel-last training inputs."""
    if (not isinstance(layer, nn.LayerNorm) or len(layer.normalized_shape) != 1
            or layer.bias is None or layer.weight is None):
        raise ValueError("Expected a single affine channel LayerNorm")
    gamma, beta = layer.weight.double(), layer.bias.double()
    if (gamma == 0).any():
        raise ValueError("Cannot recover a zero-gain channel")
    mean = fit_channels(layer(x) for x in training).mean
    if not mean.norm():
        raise ValueError("Relative residual needs a nonzero output mean")
    residual = mean - beta
    return dict(offset_gain=float(beta.norm() / gamma.norm()),
                residual=float(residual.norm() / mean.norm()),
                energy=float((residual / gamma).square().mean()))


class GradientRatio:
    """Measure the same first projection after each backward, before updates."""

    def __init__(self, mean):
        if mean.ndim != 1 or not mean.numel() or not torch.isfinite(mean).all():
            raise ValueError("Expected one finite training mean per input channel")
        self.mean = mean.detach().double().clone()
        self.layer = None

    @torch.no_grad()
    def update(self, layer):
        projection = isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1) and layer.groups == 1
        if not (projection or isinstance(layer, nn.Linear)) or layer.bias is None:
            raise ValueError("Expected a biased linear or pointwise projection")
        if self.layer is not None and layer is not self.layer:
            raise ValueError("Use one meter per layer")
        if layer.weight.grad is None or layer.bias.grad is None:
            raise ValueError("Measure after backward")
        weight = layer.weight.grad.flatten(1).double()
        if weight.size(1) != self.mean.numel():
            raise ValueError("Wrong feature width")
        centered = weight - torch.outer(layer.bias.grad.double(), self.mean.to(weight))
        if not torch.isfinite(weight).all() or not torch.isfinite(centered).all():
            raise ValueError("Invalid first-layer gradient")
        if self.layer is None:
            self.layer = layer
            self.raw = torch.zeros_like(weight)
            self.centered = torch.zeros_like(weight)
        self.raw.addcmul_(weight, weight)
        self.centered.addcmul_(centered, centered)

    def ratios(self):
        if self.layer is None or not self.raw.any():
            raise ValueError("No nonzero gradient observed")
        result = (self.centered / self.raw.masked_fill(self.raw == 0, torch.nan)).sqrt()
        return result.float()

    def report(self):
        values = self.ratios().cpu().numpy()
        live = ~np.isnan(values)
        columns = live.any(axis=0)
        medians = np.nanmedian(values[:, columns], axis=0)
        return dict(median=float(np.median(values[live].astype(np.float64))),
                    small_fraction=float(np.mean(values[live] < .1)),
                    small_columns=int(np.sum(medians < .1)),
                    zero_coordinates=int((~live).sum()), zero_columns=int((~columns).sum()))


def population(rows):
    """Combine one GradientRatio.report per method for a single task and shift."""
    if len(rows) != 32:
        raise ValueError("Expected 32 methods")
    medians = np.asarray([r["median"] for r in rows.values()])
    shares = np.asarray([r["small_fraction"] for r in rows.values()])
    if (not np.isfinite(medians).all() or (medians < 0).any()
            or not ((shares >= 0) & (shares <= 1)).all()):
        raise ValueError("Invalid method summary")
    return dict(minimum=float(medians.min()), maximum=float(medians.max()),
                median=float(np.median(medians)), small_percent=float(np.median(shares) * 100))
