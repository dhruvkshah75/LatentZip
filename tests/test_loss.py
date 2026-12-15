import torch

from latentzip.loss import RateDistortionLoss


def test_known_answer():
    x = torch.rand(2, 3, 32, 32)
    out = {"x_hat": x + 0.1, "likelihoods": torch.full((2, 192, 2, 2), 0.5)}
    r = RateDistortionLoss(lmbda=0.013)(out, x)
    assert torch.isclose(r["bpp"], torch.tensor(0.75))  # 1536 values x 1 bit / (2 x 32 x 32) pixels
    assert torch.isclose(r["mse"], torch.tensor(0.01))
    assert torch.isclose(r["loss"], torch.tensor(0.75 + 0.013 * 255**2 * 0.01))
