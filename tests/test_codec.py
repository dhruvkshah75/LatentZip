"""The .lz format, on tiny random-weight models (no checkpoints needed) and, if present, on the real ones."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from latentzip.codec import (HEADER_BYTES, Codec, bit_costs, compress, decode_latents, decompress, encode_latents,
                             load_image, pack, read_header, unpack)
from latentzip.entropy import factorized_tables, scale_index
from latentzip.models import MeanScaleHyperprior
from latentzip.weights import find_weights

KODAK = Path(__file__).resolve().parents[1] / "data" / "kodak" / "kodim01.png"


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = MeanScaleHyperprior(n=8, m=12)
    with torch.no_grad():  # untrained latents are nearly all 0: scale them up so the coder has work to do
        model.g_a[-1].weight.mul_(60)
        model.h_a[-1].weight.mul_(20)
        model.h_s[-1].bias[:12].copy_(torch.linspace(0.5, 12, 12))  # sigmas spread over many tables
    return Codec(model, factorized_tables(model.entropy), quality=2)


@pytest.mark.parametrize("size", [(64, 64), (1, 1), (65, 33), (130, 200)])
def test_decoder_gets_back_the_encoders_latents(tiny, size):
    x = torch.rand(1, 3, *size)
    sent = encode_latents(x, tiny)
    data = pack(sent, tiny)
    got, codec = unpack(data, {2: tiny})
    assert codec is tiny and got.size == size
    assert torch.equal(got.z_hat, sent.z_hat) and torch.equal(got.k, sent.k)
    assert sent.k.abs().max() > 1 and len(scale_index(sent.scales).unique()) > 1  # not a trivial test
    x_hat = decompress(data, {2: tiny})
    assert x_hat.shape == x.shape and x_hat.min() >= 0 and x_hat.max() <= 1
    assert torch.equal(x_hat, decode_latents(sent, tiny))
    assert compress(x, tiny) == data


def test_decoded_image_matches_the_training_forward_pass(tiny):
    x = torch.rand(1, 3, 100, 70)
    with torch.no_grad():
        x_hat = tiny.model(x)["x_hat"].clamp(0, 1)
    assert torch.allclose(decompress(compress(x, tiny), {2: tiny}), x_hat, atol=1e-4)


def test_header_and_size_close_to_the_estimate(tiny):
    x = torch.rand(1, 3, 256, 384)
    latents = encode_latents(x, tiny)
    data = pack(latents, tiny)
    head = read_header(data)
    assert (head["quality"], head["height"], head["width"]) == (2, 256, 384)
    assert len(data) == HEADER_BYTES + head["z_bytes"] + head["y_bytes"]
    z_bits, y_bits = bit_costs(latents, tiny)
    assert z_bits.shape == latents.z_hat.shape and y_bits.shape == latents.k.shape
    assert len(data) == pytest.approx((z_bits.sum() + y_bits.sum()).item() / 8, rel=0.1)  # loose: an untrained model misjudges sigma


def test_damaged_files_are_refused(tiny):
    data = compress(torch.rand(1, 3, 64, 64), tiny)
    for i in range(len(data)):  # any single flipped byte, header included
        bad = bytearray(data)
        bad[i] ^= 0x55
        with pytest.raises(ValueError):
            read_header(bytes(bad))
    for bad, message in ((b"\x89PNG" + data[4:], "LZ01"), (data[:4] + b"\x09" + data[5:], "version 9"),
                         (data[:10], "cut short"), (data[:-1], "damaged"), (data + b"x", "damaged")):
        with pytest.raises(ValueError, match=message):
            decompress(bad, {2: tiny})
    with pytest.raises(ValueError, match="quality 2"):
        decompress(data, {})


def test_load_image_takes_gray_rgba_and_rotated_photos():
    def load(img, **kw):
        buf = io.BytesIO()
        img.save(buf, **kw)
        return load_image(buf)

    assert load(Image.new("L", (5, 3), 128), format="PNG").shape == (1, 3, 3, 5)
    assert load(Image.new("RGBA", (5, 3), (255, 0, 0, 255)), format="PNG")[0, :, 0, 0].tolist() == [1, 0, 0]
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees to show"
    assert load(Image.fromarray(np.zeros((3, 5, 3), np.uint8)), format="JPEG", exif=exif).shape == (1, 3, 5, 3)


@pytest.mark.skipif(not KODAK.exists() or find_weights(3) is None, reason="needs Kodak and the weights")
def test_real_model_size_is_within_2_percent_of_the_estimate():
    codec = Codec.load(3)
    latents = encode_latents(load_image(KODAK), codec)
    data = pack(latents, codec)
    got, _ = unpack(data, {3: codec})
    assert torch.equal(got.k, latents.k) and torch.equal(got.z_hat, latents.z_hat)
    assert len(data) * 8 == pytest.approx(sum(b.sum().item() for b in bit_costs(latents, codec)), rel=0.02)
