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


def test_gaussian_likelihoods_sum_to_one_and_follow_the_mean():
    from latentzip.entropy import GaussianConditional

    means = torch.tensor([0.0, 0.3, -7.6, 40.2]).view(1, 4, 1, 1)
    scales = torch.tensor([0.01, 0.5, 3.0, 50.0]).view(1, 4, 1, 1)  # 0.01 is below the floor and gets raised
    k = integer_grid(4, r=400)
    total = GaussianConditional.likelihood(k + means, scales, means).sum(dim=-1).flatten()
    assert torch.allclose(total, torch.ones(4), atol=1e-4)
    gc = GaussianConditional().eval()
    y = means + 5 * torch.randn(1, 4, 1, 100)
    y_hat, _ = gc(y, scales.expand_as(y), means.expand_as(y))
    d = y_hat - means
    assert torch.allclose(d, d.round(), atol=1e-5)  # eval: stores the integer y - mean


def test_lower_bound_lets_sigma_climb_off_the_floor():
    from latentzip.entropy import SCALE_MIN, LowerBound

    s = torch.tensor([0.01, 0.01, 1.0], requires_grad=True)
    LowerBound.apply(s, SCALE_MIN).mul(torch.tensor([-1.0, 1.0, 1.0])).sum().backward()
    assert s.grad.tolist() == [-1.0, 0.0, 1.0]  # below the floor: only "go up" gets through


def test_scale_index_rounds_sigma_up_to_a_table_entry():
    from latentzip.entropy import SCALE_TABLE, scale_index

    assert len(SCALE_TABLE) == 64 and abs(SCALE_TABLE[0] - 0.11) < 1e-6 and abs(SCALE_TABLE[-1] - 256) < 1e-3
    s = torch.tensor([0.0, 0.11, 1.0, 300.0])
    i = scale_index(s)
    assert i[0] == 0 and i[1] == 0 and i[3] == 63
    assert SCALE_TABLE[i[2] - 1] < 1.0 <= SCALE_TABLE[i[2]]


def test_gaussian_tables_are_valid_and_cost_close_to_the_gaussian():
    from latentzip.entropy import SCALE_TABLE, gaussian_tables

    cdfs, offsets = gaussian_tables()
    assert len(cdfs) == len(offsets) == 64
    for cdf, off, s in zip(cdfs, offsets, SCALE_TABLE.double()):
        c = torch.tensor(cdf, dtype=torch.float64)
        counts = c[1:] - c[:-1]
        assert cdf[0] == 0 and cdf[-1] == 2**16 and counts.min() >= 1  # every slot codable
        k = torch.arange(off, -off + 1, dtype=torch.float64)
        assert len(counts) == len(k) + 1  # values off .. -off, then escape
        p = torch.special.ndtr((k + 0.5) / s) - torch.special.ndtr((k - 0.5) / s)
        entropy = -(p[p > 0] * torch.log2(p[p > 0])).sum()
        cost = -(p * torch.log2(counts[:-1] / 2**16)).sum()
        assert cost - entropy < 0.035  # bits per value lost to 16-bit counts (worst: sigma = 256, 0.031)
    assert gaussian_tables() == (cdfs, offsets)  # deterministic


def test_factorized_tables_are_valid_and_cost_close_to_the_density():
    from latentzip.entropy import factorized_tables

    torch.manual_seed(0)
    density = FactorizedDensity(8)
    with torch.no_grad():  # trained-looking: every channel a different shape and centre
        for p in density.parameters():
            p.add_(0.5 * torch.randn_like(p))
    cdfs, offsets = factorized_tables(density)
    assert len(cdfs) == len(offsets) == 8
    for c, (cdf, off) in enumerate(zip(cdfs, offsets)):
        counts = torch.tensor(cdf).diff().double()
        assert cdf[0] == 0 and cdf[-1] == 2**16 and counts.min() >= 1
        k = torch.arange(off, off + len(counts) - 1.0).view(1, 1, 1, -1).expand(1, 8, 1, -1).contiguous()
        p = density.likelihood(k)[0, c, 0].double()  # the float likelihood the estimate uses
        assert abs(p.sum() - 1) < 1e-4  # the table covers the channel
        assert (p * torch.log2(p / (counts[:-1] / 2**16))).sum() < 0.01  # bits per value lost to integer counts
    assert factorized_tables(density) == (cdfs, offsets)  # deterministic
