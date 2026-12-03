import math

import torch

from cua import conformal


def _synthetic(n, k, gen):
    """Calibrated-by-construction probabilities: labels are drawn from the predicted distribution."""
    logits = torch.randn(n, k, generator=gen) * 2
    probs = torch.softmax(logits, 1)
    labels = torch.multinomial(probs, 1, generator=gen).squeeze(1)
    return probs, labels


def test_quantile_is_finite_sample_rank():
    s = torch.arange(1, 11, dtype=torch.float32)  # 1..10
    # n=10, alpha=0.1 -> k = ceil(11 * 0.9) = 10 -> 10th smallest
    assert conformal.conformal_quantile(s, 0.1) == 10.0
    # alpha small enough that k > n -> infinite threshold (every label included)
    assert math.isinf(conformal.conformal_quantile(s, 0.01))


def test_lac_and_aps_reach_nominal_coverage_on_exchangeable_data():
    gen = torch.Generator().manual_seed(0)
    covs = {"LAC": [], "APS": []}
    for _ in range(30):
        p_cal, y_cal = _synthetic(500, 5, gen)
        p_te, y_te = _synthetic(2000, 5, gen)
        q = conformal.conformal_quantile(conformal.lac_scores(p_cal, y_cal), 0.1)
        covs["LAC"].append(conformal.lac_sets(p_te, q).gather(1, y_te[:, None]).float().mean().item())
        q = conformal.conformal_quantile(conformal.aps_scores(p_cal, y_cal, gen), 0.1)
        covs["APS"].append(conformal.aps_sets(p_te, q, gen).gather(1, y_te[:, None]).float().mean().item())
    for name, c in covs.items():
        mean = sum(c) / len(c)
        assert 0.89 <= mean <= 0.93, (name, mean)


def test_lower_alpha_gives_larger_sets():
    gen = torch.Generator().manual_seed(1)
    p, y = _synthetic(1000, 6, gen)
    small = conformal.lac_sets(p, conformal.conformal_quantile(conformal.lac_scores(p, y), 0.2)).sum(1).float().mean()
    large = conformal.lac_sets(p, conformal.conformal_quantile(conformal.lac_scores(p, y), 0.05)).sum(1).float().mean()
    assert large >= small


def test_metrics_count_silent_errors():
    probs = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.5, 0.5]])
    labels = torch.tensor([0, 1, 1])
    sets = torch.tensor([[True, False], [True, False], [True, True]])
    m = conformal.set_metrics(sets, labels, probs)
    assert abs(m["singleton_rate"] - 2 / 3) < 1e-6
    assert abs(m["silent_error_rate"] - 1 / 3) < 1e-6   # row 2: decided alone, wrong
    assert abs(m["coverage"] - 2 / 3) < 1e-6
