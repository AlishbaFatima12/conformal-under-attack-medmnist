"""Input tampering: random noise and white-box L-infinity PGD (Madry et al., 2018).

The PGD attacker knows the classifier and pushes each image away from its true label.
It does not see the conformal threshold. Images stay in [0, 1].
"""
from __future__ import annotations

import torch
from torch import nn


def gaussian_noise(x: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    return (x + sigma * torch.randn(x.shape, generator=generator)).clamp(0, 1)


def pgd(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, steps: int = 10,
        generator: torch.Generator | None = None, batch_size: int = 512) -> torch.Tensor:
    if eps == 0:
        return x.clone()
    step = 2.5 * eps / steps
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    out = []
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        start = (torch.rand(xb.shape, generator=generator) * 2 - 1) * eps
        adv = (xb + start).clamp(0, 1)
        for _ in range(steps):
            adv.requires_grad_(True)
            grad, = torch.autograd.grad(loss_fn(model(adv), yb), adv)
            with torch.no_grad():
                adv = adv + step * grad.sign()
                adv = torch.min(torch.max(adv, xb - eps), xb + eps).clamp(0, 1)
        out.append(adv.detach())
    return torch.cat(out)
