import torch

from latentzip.entropy import FactorizedDensity


def integer_grid(channels, r=300):
    """Every integer from -r to r in every channel, shaped (1, C, 1, 2r+1)."""
    return torch.arange(-r, r + 1.0).expand(1, channels, 1, -1).contiguous()


def test_likelihoods_sum_to_one_over_integers():
    torch.manual_seed(0)
    density = FactorizedDensity(4)
    with torch.no_grad():  # a random, "trained-looking" density, not just the starting one
        for p in density.parameters():
            p.add_(0.5 * torch.randn_like(p))
    total = density.likelihood(integer_grid(4)).sum(dim=-1).flatten()
    assert torch.allclose(total, torch.ones(4), atol=1e-4)


def test_noise_in_training_rounding_in_eval():
    density = FactorizedDensity(2)
    y = 5 * torch.randn(3, 2, 4, 6)
    y_noisy, p = density(y)
    assert (y_noisy - y).abs().max() <= 0.5 and not torch.equal(y_noisy, torch.round(y))
    assert p.shape == y.shape and (p > 0).all() and (p <= 1).all()
    density.eval()
    assert torch.equal(density(y)[0], torch.round(y))


def test_parameter_count_and_rate_gradient():
    density = FactorizedDensity(192)
    assert sum(p.numel() for p in density.parameters()) == 192 * 58  # 33 in H, 13 in b, 12 in a
    y = torch.randn(1, 192, 2, 2, requires_grad=True)
    bits = -torch.log2(density(y)[1]).sum()
    bits.backward()
    assert y.grad.abs().sum() > 0 and all(p.grad is not None for p in density.parameters())


def test_learns_a_gaussian_down_to_its_entropy():
    # integers drawn from a Gaussian with sigma 3 carry about 0.5 * log2(2 pi e 9) = 3.63 bits each
    torch.manual_seed(0)
    density = FactorizedDensity(1)
    opt = torch.optim.Adam(density.parameters(), lr=1e-2)
    for _ in range(500):
        y = 3 * torch.randn(1, 1, 1, 4096)
        bits = -torch.log2(density(y)[1]).mean()
        opt.zero_grad()
        bits.backward()
        opt.step()
    density.eval()
    bits = -torch.log2(density(3 * torch.randn(1, 1, 1, 100_000))[1]).mean().item()
    assert abs(bits - 3.63) < 0.05, bits
