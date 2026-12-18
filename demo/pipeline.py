"""Everything the demo page shows about one image, as one dict. Used by the live server and the static gallery.

describe() returns images as bytes; the caller turns them into data URLs (server.py) or files (build_gallery.py).
"""

import base64
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

from latentzip.codec import (HEADER, HEADER_BYTES, Codec, bit_costs, decode_latents, encode_latents, load_image, pack,
                             read_header, tensor_to_image, unpack)
from latentzip.metrics import bpp, ms_ssim, psnr

RIVALS = {"jpeg": ("JPEG", 1, 95), "webp": ("WEBP", 0, 100)}  # Pillow format, lowest and highest quality


def encoded(img: Image.Image, fmt: str, **options) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **options)
    return buf.getvalue()


def match_size(img: Image.Image, rival: str, budget: int) -> tuple[bytes, int]:
    """The best JPEG or WebP that fits in budget bytes, and its quality setting.

    If even the lowest quality is too big, that one is returned: the page then says it is over budget.
    """
    fmt, low, high = RIVALS[rival]
    best, best_quality = encoded(img, fmt, quality=low), low
    low += 1
    while low <= high:
        middle = (low + high) // 2
        data = encoded(img, fmt, quality=middle)
        if len(data) <= budget:
            best, best_quality, low = data, middle, middle + 1
        else:
            high = middle - 1
    return best, best_quality


def quality_stats(x: torch.Tensor, x_hat: torch.Tensor, num_bytes: int) -> dict:
    """Size and closeness to the original. None where a metric has no finite value for this image."""
    h, w = x.shape[-2:]
    db = psnr(x, x_hat)
    return {"bytes": num_bytes, "bpp": bpp(num_bytes, h, w), "psnr": None if math.isinf(db) else db,
            "ms_ssim": ms_ssim(x, x_hat) if min(h, w) > 160 else None}  # MS-SSIM needs more than 160 px a side


def small_map(values: torch.Tensor, size: tuple[int, int], cell: int, symmetric: bool = False) -> dict:
    """A 2-D map as 8-bit numbers plus the range they cover. The page draws and colours it.

    cell is how many pixels one value covers; size is the photo's (H, W), so the page can crop the padding.
    """
    values = values.float()
    low, high = values.min().item(), values.max().item()
    if symmetric:
        high = max(abs(low), abs(high))
        low = -high
    scaled = ((values - low) / max(high - low, 1e-9) * 255).round().to(torch.uint8)
    return {"rows": values.shape[0], "cols": values.shape[1], "min": low, "max": high,
            "across": size[1] / cell, "down": size[0] / cell,  # cells the photo covers, without the padding
            "data": base64.b64encode(scaled.contiguous().numpy().tobytes()).decode()}


def header_fields(data: bytes) -> list[dict]:
    """The 26 header bytes split into named fields, for the "file" step."""
    head = read_header(data)
    fields = [("Signature", 4, "LZ01"), ("Format version", 1, str(data[4])), ("Quality level", 1, str(head["quality"])),
              ("Height", 4, f"{head['height']} px"), ("Width", 4, f"{head['width']} px"),
              ("Length of hint", 4, f"{head['z_bytes']:,} bytes"), ("Length of latent", 4, f"{head['y_bytes']:,} bytes"),
              ("Checksum", 4, "detects damage")]
    out, at = [], 0
    for name, n, meaning in fields:
        out.append({"name": name, "hex": data[at : at + n].hex(" "), "value": meaning})
        at += n
    assert at == HEADER_BYTES == HEADER.size + 4
    return out


def explain(latents, codec: Codec, data: bytes) -> dict:
    """The maps and file layout behind the "Inside the codec" steps."""
    z_bits, y_bits = bit_costs(latents, codec)
    c = int(y_bits.sum(dim=(0, 2, 3)).argmax())  # show the channel the file spends most on: it has the most to see
    cz = int(z_bits.sum(dim=(0, 2, 3)).argmax())
    size, head = latents.size, read_header(data)
    return {
        "channel": c,
        "maps": {"y": small_map(latents.y_hat[0, c], size, 16, symmetric=True),
                 "z": small_map(latents.z_hat[0, cz], size, 64, symmetric=True),
                 "mean": small_map(latents.means[0, c], size, 16, symmetric=True),
                 "scale": small_map(latents.scales[0, c].clamp_min(0), size, 16),
                 "bits": small_map(y_bits[0].sum(dim=0), size, 16)},
        "file": {"bytes": len(data), "header": header_fields(data), "header_bytes": HEADER_BYTES,
                 "z_bytes": head["z_bytes"], "y_bytes": head["y_bytes"]},
    }


def describe(img: Image.Image, codec: Codec, device_name: str, png_bytes: int | None = None) -> dict:
    """Compress img and compare it with JPEG and WebP at the same size. img must be RGB.

    png_bytes is the size of the original PNG. Without it, img is saved as one and added to the images.
    """
    original = None if png_bytes else encoded(img, "PNG")
    x = load_image(io.BytesIO(original or encoded(img, "PNG", compress_level=1)))
    start = time.perf_counter()
    latents = encode_latents(x, codec)
    data = pack(latents, codec)
    middle = time.perf_counter()
    decoded = tensor_to_image(decode_latents(*unpack(data, {codec.quality: codec})))
    end = time.perf_counter()

    def ours():
        png = encoded(decoded, "PNG")
        return png, quality_stats(x, load_image(io.BytesIO(png)), len(data))

    def theirs(rival):
        file, setting = match_size(img.copy(), rival, len(data))  # Pillow's save() writes its options to the image
        return file, quality_stats(x, load_image(io.BytesIO(file)), len(file)) | {"setting": setting}

    with ThreadPoolExecutor() as pool:  # independent, and a second or more each on a large photo
        jobs = {"decoded": pool.submit(ours)} | {rival: pool.submit(theirs, rival) for rival in RIVALS}
        done = {name: job.result() for name, job in jobs.items()}
    images = {name: file for name, (file, _) in done.items()} | ({"original": original} if original else {})
    stats = {"latentzip": done["decoded"][1]} | {rival: done[rival][1] for rival in RIVALS}
    return {"quality": codec.quality, "width": img.width, "height": img.height,
            "png_bytes": png_bytes or len(original), "images": images, "lz": data, "stats": stats,
            "time": {"encode_ms": (middle - start) * 1e3, "decode_ms": (end - middle) * 1e3, "device": device_name},
            **explain(latents, codec, data)}


def describe_lz(data: bytes, codecs, device_name: str) -> dict:
    """Decode a .lz file. There is no original to compare with, so no PSNR and no rivals."""
    start = time.perf_counter()
    latents, codec = unpack(data, codecs)
    decoded = tensor_to_image(decode_latents(latents, codec))
    end = time.perf_counter()
    png = encoded(decoded, "PNG")
    return {"quality": codec.quality, "width": decoded.width, "height": decoded.height, "png_bytes": len(png),
            "images": {"decoded": png}, "lz": data,
            "stats": {"latentzip": {"bytes": len(data), "bpp": bpp(len(data), decoded.height, decoded.width)}},
            "time": {"encode_ms": None, "decode_ms": (end - start) * 1e3, "device": device_name},
            **explain(latents, codec, data)}
