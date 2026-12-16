import torch

from latentzip.loss import RateDistortionLoss


def test_known_answer():
    x = torch.rand(2, 3, 32, 32)
    out = {"x_hat": x + 0.1, "likelihoods": torch.full((2, 192, 2, 2), 0.5)}
    r = RateDistortionLoss(lmbda=0.013)(out, x)
    assert torch.isclose(r["bpp"], torch.tensor(0.75))  # 1536 values x 1 bit / (2 x 32 x 32) pixels
    assert torch.isclose(r["mse"], torch.tensor(0.01))
    assert torch.isclose(r["loss"], torch.tensor(0.75 + 0.013 * 255**2 * 0.01))


def test_dict_of_likelihoods_counts_every_part():
    x = torch.rand(2, 3, 32, 32)
    out = {"x_hat": x, "likelihoods": {"y": torch.full((2, 192, 2, 2), 0.5), "z": torch.full((2, 128, 1, 1), 0.25)}}
    r = RateDistortionLoss()(out, x)
    assert torch.isclose(r["bpp"], torch.tensor((1536 + 256 * 2) / 2048))  # y: 1 bit each, z: 2 bits each
