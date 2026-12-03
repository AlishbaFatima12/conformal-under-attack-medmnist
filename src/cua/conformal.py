"""Split conformal prediction with two standard scores.

LAC  (least ambiguous set-valued classifier; Sadinle et al., 2019): score = 1 - p_y.
APS  (adaptive prediction sets; Romano et al., 2020): randomised cumulative-mass score.

With a calibration set exchangeable with the test point, both give
P(y in C(x)) >= 1 - alpha. Nothing is promised once test inputs are tampered with;
that is what this repository measures.
"""
from __future__ import annotations

import math

import torch


def conformal_quantile(scores: torch.Tensor, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile (finite-sample valid)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return torch.sort(scores).values[k - 1].item()


# ---------------------------------------------------------------- LAC
def lac_scores(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return 1.0 - probs.gather(1, labels[:, None]).squeeze(1)


def lac_sets(probs: torch.Tensor, qhat: float) -> torch.Tensor:
    return (1.0 - probs) <= qhat


# ---------------------------------------------------------------- APS
def _aps_all(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """APS score of every class for every row (N x K)."""
    sorted_p, order = torch.sort(probs, dim=1, descending=True)
    cum = sorted_p.cumsum(1)
    s_sorted = cum - u[:, None] * sorted_p
    scores = torch.empty_like(probs)
    scores.scatter_(1, order, s_sorted)
    return scores


def aps_scores(probs: torch.Tensor, labels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    u = torch.rand(len(probs), generator=generator)
    return _aps_all(probs, u).gather(1, labels[:, None]).squeeze(1)


def aps_sets(probs: torch.Tensor, qhat: float, generator: torch.Generator) -> torch.Tensor:
    u = torch.rand(len(probs), generator=generator)
    return _aps_all(probs, u) <= qhat


# ---------------------------------------------------------------- metrics
def set_metrics(sets: torch.Tensor, labels: torch.Tensor, probs: torch.Tensor) -> dict[str, float]:
    """Coverage and the quantities a clinician would care about.

    singleton_rate     : share of cases the system would decide alone (exactly one label in the set)
    silent_error_rate  : share of ALL cases decided alone AND wrong (the dangerous outcome)
    referral_rate      : share of cases sent to a person (set size != 1)
    """
    size = sets.sum(1)
    covered = sets.gather(1, labels[:, None]).squeeze(1)
    single = size == 1
    single_wrong = single & ~covered
    return {
        "accuracy": (probs.argmax(1) == labels).float().mean().item(),
        "coverage": covered.float().mean().item(),
        "mean_set_size": size.float().mean().item(),
        "singleton_rate": single.float().mean().item(),
        "silent_error_rate": single_wrong.float().mean().item(),
        "referral_rate": (~single).float().mean().item(),
        "empty_rate": (size == 0).float().mean().item(),
    }
