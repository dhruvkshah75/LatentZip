import torch

from latentzip.models import Autoencoder, FactorizedPrior, round_ste


def test_shapes_follow_the_spec_on_odd_sizes():
    model = Autoencoder()
    x = torch.rand(1, 3, 70, 100)  # not a multiple of 16 or 64: forces padding and cropping
    out = model(x)
    assert out["y_hat"].shape == (1, 192, 8, 8)  # padded to 128 x 128, then / 16
    assert out["x_hat"].shape == x.shape


def test_layer_parameter_counts_match_the_roadmap_table():
    model = Autoencoder()
    ga = [sum(p.numel() for p in m.parameters()) for m in model.g_a if isinstance(m, torch.nn.Conv2d)]
    gs = [sum(p.numel() for p in m.parameters()) for m in model.g_s if isinstance(m, torch.nn.ConvTranspose2d)]
    assert ga == [9_728, 409_728, 409_728, 614_592]
    assert gs == [614_528, 409_728, 409_728, 9_603]


def test_round_ste_rounds_forward_and_passes_gradient_back():
    y = torch.tensor([-1.6, -0.4, 0.4, 2.5, 3.51], requires_grad=True)
    y_hat = round_ste(y)
    assert torch.equal(y_hat, torch.round(y.detach()))
    y_hat.sum().backward()
    assert torch.equal(y.grad, torch.ones_like(y))


def test_totals_with_gdn_match_the_roadmap():
    model = Autoencoder()
    assert sum(p.numel() for p in model.g_a.parameters()) == 1_493_312  # roadmap: g_a ~ 1.49M
    assert sum(p.numel() for p in model.g_s.parameters()) == 1_493_123  # roadmap: g_s ~ 1.49M


def test_factorized_prior_shapes_rounding_and_size():
    model = FactorizedPrior()
    assert sum(p.numel() for p in model.parameters()) == 1_493_312 + 1_493_123 + 192 * 58
    x = torch.rand(2, 3, 70, 100)
    out = model(x)
    assert out["x_hat"].shape == x.shape
    assert out["y_hat"].shape == out["likelihoods"].shape == (2, 192, 8, 8)
    assert not torch.equal(out["y_hat"], out["y_hat"].round())  # training: noise, not rounding
    model.eval()
    y_hat = model(x)["y_hat"]
    assert torch.equal(y_hat, y_hat.round())  # eval: the integers a file would store


def test_mean_scale_hyperprior_shapes_and_gradients():
    from latentzip.loss import RateDistortionLoss
    from latentzip.models import MeanScaleHyperprior

    model = MeanScaleHyperprior()
    assert sum(p.numel() for p in model.parameters()) == 7_027_619  # g_a, g_s as before + h_a 1.04M + h_s 2.99M
    x = torch.rand(2, 3, 70, 100)
    out = model(x)
    assert out["x_hat"].shape == x.shape
    assert out["y_hat"].shape == out["likelihoods"]["y"].shape == (2, 192, 8, 8)
    assert out["likelihoods"]["z"].shape == (2, 128, 2, 2)  # z is 4x smaller than y on each side
    RateDistortionLoss()(out, x)["loss"].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
