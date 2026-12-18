"""The codec: image -> .lz file -> image. Also loads images as tensors and saves them back.

    codec = Codec.load(3)                          # quality 1-4 (latentzip/weights.py finds the weights)
    data = compress(load_image("photo.png"), codec)
    x_hat = decompress(data, {3: codec})

A .lz file is a 26-byte header, then two range-coded streams (all numbers little-endian):

    magic "LZ01" | format version u8 | quality u8 | height u32 | width u32 | z bytes u32 | y bytes u32
    | CRC-32 u32 of everything else in the file | z stream | y stream

Both streams are written in C order (channel, row, column). z comes first because y cannot be read without it:
the hyper-decoder h_s turns z_hat into the mean and the table index of every value of y.

Determinism: encoder and decoder must pick the same table for every value, or everything after the first
difference decodes as garbage. So h_s always runs on the CPU in float64, whatever device the other networks use.
float32 is not enough: a different CPU kernel changes its last bits, which moved up to 47 table indexes in six
Kodak images (docs/week3-log.md). z_hat holds whole numbers, so both ends feed h_s exactly the same input.
"""

import copy
import functools
import platform
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from latentzip._coder import Tables
from latentzip.entropy import GaussianConditional, gaussian_tables, scale_index
from latentzip.models import MeanScaleHyperprior, pad_to

MAGIC, VERSION = b"LZ01", 1
HEADER = struct.Struct("<4sBBIIII")  # followed by the CRC
CRC = struct.Struct("<I")
HEADER_BYTES = HEADER.size + CRC.size


def load_image(path: str | Path) -> torch.Tensor:
    """Read an image file as a float32 tensor of shape (1, 3, H, W) in [0, 1]."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)  # phone photos: .lz keeps no EXIF, so apply the rotation now
        arr = np.array(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Turn a (1, 3, H, W) or (3, H, W) tensor in [0, 1] into an RGB image."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = (
        tensor.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()  # truncating instead of rounding is the classic off-by-one
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(arr)


def device_name(device: str) -> str:
    """"cuda" or "cpu" -> the name of the GPU or CPU, for timings."""
    if device == "cuda":
        return torch.cuda.get_device_name()
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line.split(": ")[1] for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or "CPU"


@functools.cache
def y_tables() -> Tables:
    """The 64 Gaussian tables for y, the same for every model."""
    return Tables(*gaussian_tables())


class Codec:
    """One quality level, ready to use: a trained model plus its coding tables."""

    def __init__(self, model: MeanScaleHyperprior, z_tables: tuple, quality: int, device: str = "cpu"):
        """z_tables is factorized_tables(model.entropy), computed once and shipped with the weights."""
        self.model = model.to(device).eval()
        self.h_s = copy.deepcopy(model.h_s).to("cpu", torch.float64)  # see Determinism above
        self.z_tables, self.y_tables = Tables(*z_tables), y_tables()
        self.quality, self.device = quality, device

    @classmethod
    def load(cls, quality: int, device: str = "cpu") -> "Codec":
        from latentzip.weights import load_weights

        w = load_weights(quality)
        model = MeanScaleHyperprior(**w["config"])
        model.load_state_dict(w["model"])
        return cls(model, w["z_tables"], quality, device)

    def run(self, net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """net(x) on this codec's device, or on the CPU if the GPU is out of memory. Returns a CPU tensor."""
        try:
            return net(x.to(self.device)).cpu()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            out = net.cpu()(x.cpu())
            net.to(self.device)
            return out

    def predict(self, z_hat: torch.Tensor):
        """z_hat -> (means, scales), each shaped like y, float64 on the CPU."""
        scales, means = self.h_s(z_hat.double()).chunk(2, dim=1)
        return means, scales


@dataclass
class Latents:
    """What a .lz file says about one image, as CPU tensors."""

    size: tuple[int, int]  # H, W before padding
    z_hat: torch.Tensor  # (1, 128, H/64, W/64), int32: stored
    k: torch.Tensor  # (1, 192, H/16, W/16), int32: stored, round(y - means)
    means: torch.Tensor  # shaped like k, predicted from z_hat
    scales: torch.Tensor  # shaped like k, predicted from z_hat

    @property
    def y_hat(self) -> torch.Tensor:
        return (self.k + self.means).float()


def _channel_index(z_hat_shape) -> np.ndarray:
    """z's table index is its channel number."""
    _, c, h, w = z_hat_shape
    return np.repeat(np.arange(c, dtype=np.int32), h * w)


def _flat(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.int32).contiguous().view(-1).numpy()


@torch.no_grad()
def encode_latents(x: torch.Tensor, codec: Codec) -> Latents:
    """x (1, 3, H, W) in [0, 1] -> the integers to store. Runs g_a, h_a and h_s."""
    y = codec.run(codec.model.g_a, pad_to(x))
    z_hat = torch.round(codec.run(codec.model.h_a, y)).to(torch.int32)
    means, scales = codec.predict(z_hat)  # from z_hat, never z: the decoder only has z_hat
    return Latents(tuple(x.shape[-2:]), z_hat, torch.round(y - means).to(torch.int32), means, scales)


def pack(latents: Latents, codec: Codec) -> bytes:
    """Latents -> the bytes of a .lz file."""
    z = codec.z_tables.encode(_flat(latents.z_hat), _channel_index(latents.z_hat.shape))
    y = codec.y_tables.encode(_flat(latents.k), _flat(scale_index(latents.scales)))
    header = HEADER.pack(MAGIC, VERSION, codec.quality, *latents.size, len(z), len(y))
    return header + CRC.pack(zlib.crc32(header + z + y)) + z + y


def read_header(data: bytes) -> dict:
    """Check a .lz file and return its header: quality, height, width, z_bytes, y_bytes. Raises ValueError."""
    if data[:4] != MAGIC:
        raise ValueError("not a LatentZip file (it does not start with LZ01)")
    if len(data) < HEADER_BYTES:
        raise ValueError("the .lz file is cut short")
    _, version, quality, h, w, nz, ny = HEADER.unpack_from(data)
    if version != VERSION:
        raise ValueError(f"unknown .lz format version {version} (this program reads version {VERSION})")
    (crc,) = CRC.unpack_from(data, HEADER.size)
    if len(data) != HEADER_BYTES + nz + ny or crc != zlib.crc32(data[HEADER_BYTES:], zlib.crc32(data[: HEADER.size])):
        raise ValueError("the .lz file is damaged (its checksum does not match)")
    if h < 1 or w < 1:
        raise ValueError("the .lz file has no pixels")
    return {"quality": quality, "height": h, "width": w, "z_bytes": nz, "y_bytes": ny}


@torch.no_grad()
def unpack(data: bytes, codecs) -> tuple[Latents, Codec]:
    """The bytes of a .lz file -> its latents, and the codec for its quality. Runs h_s.

    codecs[quality] must give the Codec for that quality.
    """
    head = read_header(data)
    try:
        codec = codecs[head["quality"]]
    except KeyError:
        raise ValueError(f"the file needs quality {head['quality']}, which is not loaded") from None
    h, w = head["height"], head["width"]
    z_stream, y_stream = data[HEADER_BYTES:][: head["z_bytes"]], data[HEADER_BYTES + head["z_bytes"] :]

    shape = (1, codec.h_s[0].in_channels, -(-h // 64), -(-w // 64))
    z_hat = torch.from_numpy(codec.z_tables.decode(z_stream, _channel_index(shape))).view(shape)
    means, scales = codec.predict(z_hat)
    k = torch.from_numpy(codec.y_tables.decode(y_stream, _flat(scale_index(scales)))).view(means.shape)
    return Latents((h, w), z_hat, k, means, scales), codec


@torch.no_grad()
def decode_latents(latents: Latents, codec: Codec) -> torch.Tensor:
    """Latents -> image (1, 3, H, W) in [0, 1]. Runs g_s."""
    h, w = latents.size
    return codec.run(codec.model.g_s, latents.y_hat)[..., :h, :w].clamp(0, 1)


def compress(x: torch.Tensor, codec: Codec) -> bytes:
    """Image (1, 3, H, W) in [0, 1], any size -> the bytes of a .lz file."""
    return pack(encode_latents(x, codec), codec)


def decompress(data: bytes, codecs) -> torch.Tensor:
    """The bytes of a .lz file -> image (1, 3, H, W) in [0, 1]. codecs maps quality -> Codec."""
    return decode_latents(*unpack(data, codecs))


@torch.no_grad()
def bit_costs(latents: Latents, codec: Codec) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimated bits of every value of z and of y, -log2(likelihood): what an ideal coder would spend."""
    z_bits = -torch.log2(codec.model.entropy.likelihood(latents.z_hat.float().to(codec.device))).cpu()
    k, scales = latents.k.float(), latents.scales.float()
    return z_bits, -torch.log2(GaussianConditional.likelihood(k, scales, torch.zeros_like(k)))


def compress_file(src: str | Path, dst: str | Path, quality: int = 3, device: str = "cpu") -> int:
    """Image file -> .lz file. Returns the size in bytes."""
    return Path(dst).write_bytes(compress(load_image(src), Codec.load(quality, device)))


def decompress_file(src: str | Path, dst: str | Path, device: str = "cpu") -> None:
    """.lz file -> image file (PNG keeps the decoded pixels exactly)."""
    data = Path(src).read_bytes()
    quality = read_header(data)["quality"]
    tensor_to_image(decompress(data, {quality: Codec.load(quality, device)})).save(dst)
