import torch

from latentzip.layers import BETA_MIN, GDN, IGDN


def set_params(layer, beta, gamma):
    with torch.no_grad():
        layer.beta_raw.copy_((beta - BETA_MIN).sqrt())
        layer.gamma_raw.copy_(gamma.sqrt())


def test_gdn_removes_shared_strength():
    # the worked example: same pattern at 1x and 2x contrast gives (0.74, 0.67, 0.04) both times
    gdn = GDN(3)
    set_params(gdn, torch.full((3,), 0.01), torch.ones(3, 3))
    low = torch.tensor([2.0, 1.8, 0.1]).view(1, 3, 1, 1)
    y_low, y_high = gdn(low), gdn(2 * low)
    expected = torch.tensor([2.0, 1.8, 0.1]) / 7.26**0.5
    assert torch.allclose(y_low.flatten(), expected, atol=1e-5)
    assert torch.allclose(y_low, y_high, atol=2e-3)


def test_igdn_multiplies():
    igdn = IGDN(2)
    set_params(igdn, torch.full((2,), 4.0), torch.zeros(2, 2))
    x = torch.randn(1, 2, 3, 5)
    assert torch.allclose(igdn(x), 2 * x, atol=1e-5)  # sqrt(4 + 0) = 2


def test_params_stay_valid_and_every_gamma_learns():
    gdn = GDN(128)
    assert sum(p.numel() for p in gdn.parameters()) == 16_512  # 128 x 128 gamma + 128 beta
    with torch.no_grad():
        gdn.beta_raw.fill_(-3.0)
        gdn.gamma_raw.fill_(-0.5)
    assert (gdn.beta > 0).all() and (gdn.gamma >= 0).all()  # negative raw values still give valid ones

    fresh = GDN(4)
    fresh(torch.randn(2, 4, 8, 8)).pow(2).sum().backward()
    assert (fresh.gamma_raw.grad != 0).all()  # off-diagonal gammas start near 0 but can still move
