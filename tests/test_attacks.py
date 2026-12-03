import torch

from cua import attacks
from cua.model import SmallCNN


def test_pgd_stays_inside_the_eps_ball_and_pixel_range():
    torch.manual_seed(0)
    model = SmallCNN(1, 3).eval()
    x = torch.rand(16, 1, 28, 28)
    y = torch.randint(0, 3, (16,))
    eps = 4 / 255
    adv = attacks.pgd(model, x, y, eps, steps=5, generator=torch.Generator().manual_seed(0))
    assert (adv - x).abs().max().item() <= eps + 1e-6
    assert adv.min().item() >= 0 and adv.max().item() <= 1


def test_pgd_increases_loss():
    torch.manual_seed(0)
    model = SmallCNN(1, 2).eval()
    x = torch.rand(64, 1, 28, 28)
    y = torch.randint(0, 2, (64,))
    loss = torch.nn.CrossEntropyLoss()
    adv = attacks.pgd(model, x, y, 8 / 255, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert loss(model(adv), y) >= loss(model(x), y)


def test_zero_eps_is_identity():
    model = SmallCNN(1, 2).eval()
    x = torch.rand(4, 1, 28, 28)
    assert torch.equal(attacks.pgd(model, x, torch.zeros(4, dtype=torch.long), 0.0), x)
