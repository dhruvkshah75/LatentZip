"""The LatentZip web demo: one process, one port.

    pip install -e ".[demo]"
    python demo/server.py            # then open http://localhost:7860

Serves the built page in demo/static/ (source in demo/web/) and these routes. build_gallery.py writes the same
paths as files, so the page works without a server, minus the uploads.

    GET  /info.json                  what this page can do: live or not, the Kodak images, the device
    GET  /rd.json                    the Kodak curves and BD-rates from scripts/evaluate.py
    GET  /kodak/{name}/q{1-4}.json   everything about one Kodak image at one quality (pipeline.describe)
    GET  /kodak/{name}/original.png, thumb.jpg
    POST /api/compress               form: file (image), quality -> the same dict for an uploaded image
    POST /api/decompress             form: file (.lz) -> the decoded image and the maps
"""

import argparse
import base64
import functools
import os
import threading
import warnings
from pathlib import Path

os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")  # no GPU memory warnings: Codec.run falls back to the CPU

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from latentzip.codec import Codec, device_name, read_header
from latentzip.weights import QUALITIES
from pipeline import describe, describe_lz, encoded

HERE = Path(__file__).resolve().parent
KODAK = HERE.parent / "data" / "kodak"
MAX_SIDE = 2048  # larger uploads are scaled down, so a 4 GB GPU or a CPU stays quick
MAX_UPLOAD = 40_000_000  # bytes
MAX_PIXELS = 100_000_000  # an upload may claim more pixels than memory can hold
MAX_LZ_PIXELS = 9_000_000

app = FastAPI(title="LatentZip demo")
lock = threading.Lock()  # one image at a time on the GPU
device = "cuda" if torch.cuda.is_available() else "cpu"


@functools.cache
def codecs() -> dict[int, Codec]:
    return {q: Codec.load(q, device) for q in QUALITIES}


def kodak_names() -> list[str]:
    return sorted(p.stem for p in KODAK.glob("*.png"))


def kodak_path(name: str) -> Path:
    if name not in kodak_names():  # also keeps paths like ../../secret out
        raise HTTPException(404, "There is no Kodak image with that name.")
    return KODAK / f"{name}.png"


def as_json(result: dict) -> dict:
    """Images and the file as data URLs, so one answer holds everything."""
    types = {"decoded": "image/png", "original": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}
    url = lambda data, mime: f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return result | {"images": {k: url(v, types[k]) for k, v in result["images"].items()},
                     "lz": url(result["lz"], "application/octet-stream")}


def read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "This file is over 40 MB. Choose a smaller one.")
    return data


@app.get("/info.json")
def info():
    return {"live": True, "images": kodak_names(), "max_side": MAX_SIDE, "device": device_name(device)}


@app.get("/rd.json")
def rd():
    return FileResponse(HERE / "rd.json")


@app.get("/kodak/{name}/original.png")
def kodak_original(name: str):
    return FileResponse(kodak_path(name))


@functools.lru_cache(maxsize=24)
def make_thumb(path: Path) -> bytes:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((240, 240))
        return encoded(img, "JPEG", quality=85)


@app.get("/kodak/{name}/thumb.jpg")
def kodak_thumb(name: str):
    return Response(make_thumb(kodak_path(name)), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/kodak/{name}/q{quality}.json")
def kodak_result(name: str, quality: int):
    path = kodak_path(name)
    if quality not in QUALITIES:
        raise HTTPException(404, "Quality goes from 1 to 4.")
    with Image.open(path) as img, lock:
        result = describe(img.convert("RGB"), codecs()[quality], device_name(device), path.stat().st_size)
    result = as_json(result)
    result["images"]["original"] = f"kodak/{name}/original.png"
    return result


@app.post("/api/compress")
def compress_upload(file: UploadFile = File(), quality: int = Form()):
    if quality not in QUALITIES:
        raise HTTPException(422, "Quality goes from 1 to 4.")
    data = read_upload(file)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # checked below, with a clearer message
            img = Image.open(file.file)
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "This photo has over 100 megapixels. Choose a smaller one.")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise HTTPException(415, "This file could not be read as an image. Try a PNG, JPEG or WebP.") from None
    full_size = img.size
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # never enlarges
    with lock:
        result = describe(img, codecs()[quality], device_name(device))
    result["scaled_from"] = list(full_size) if img.size != full_size else None
    result["upload_bytes"] = len(data)
    return as_json(result)


@app.post("/api/decompress")
def decompress_upload(file: UploadFile = File()):
    data = read_upload(file)
    try:
        head = read_header(data)
        if head["width"] * head["height"] > MAX_LZ_PIXELS:
            raise HTTPException(413, f"This file holds a {head['width']} × {head['height']} photo. The demo decodes up "
                                     "to 9 megapixels; use the latentzip command for larger ones.")
        with lock:
            return as_json(describe_lz(data, codecs(), device_name(device)))
    except ValueError as e:
        message = str(e)
        raise HTTPException(415, message[0].upper() + message[1:] + ".") from None


app.mount("/", StaticFiles(directory=HERE / "static", html=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if not kodak_names():
        print(f"No Kodak images in {KODAK}: the page will only offer uploads. The README says how to get them.")
    print(f"Loading the four models on {device_name(device)}")
    codecs()
    print(f"Open http://localhost:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
