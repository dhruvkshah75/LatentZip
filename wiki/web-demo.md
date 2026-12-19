# Web demo

The demo compares LatentZip with JPEG and WebP at the same file size, and then walks through the codec step by step for the photo on screen. It is online at **[latentzip.vercel.app](https://latentzip.vercel.app/)**.

![The comparison: one photo, split by a divider, at the same file size](images/demo-compare.png)

**Both sides are the same photo at the same tiny file size, about 9 KB.** This is not how JPEG normally looks: at its usual quality (75) it looks fine, but this photo then takes 42 KB. The image shows what each format can do with only 9 KB. To match the left side, JPEG needs about 28 KB, three times as much.

- **Compare.** Pick one of the 24 Kodak photos from the roll of film, or open your own, choose the quality, and drag the divider. Under the film, every photo is squeezed into one column: drag along it to move through the roll, or click one to open it. Zoom to 2×, 4× or 8× to see single pixels.
- **Look inside.** Seven steps from photo to file and back, with the real numbers of that photo, in 3-D. Each 16 × 16 block of the photo is one tile: the tiles rise and sink with the latent, group into the hint, stand as tall as the bits they cost, line up as the bytes of the file, and come back as the decoded photo. Point at a tile to read its value.
- **Keep the file.** Download the `.lz`, or drop one on the page to decode it.

![The walkthrough at the "Bit cost" step: the parrots' faces cost the most bits, the blurred background almost none](images/demo-inside.png)

## Run it

```bash
pip install -e ".[demo]"
python demo/server.py          # then open http://localhost:7860
```

The comparison photos come from `data/kodak/`. [Reproducing the results](results.md#reproduce-the-numbers) has the command that downloads them. Without them the page still works with your own photos.

Photos larger than 2048 pixels on a side are scaled down first, and the page says so.

## Run it in Docker

```bash
docker build -t latentzip .
docker run --rm -p 7860:7860 latentzip
```

The image holds the weights and the test photos, and runs on the CPU. It listens on port 7860 as user 1000, which is what a Hugging Face Docker Space expects. The front page of the Space's `README.md` needs this header:

```yaml
---
title: LatentZip
sdk: docker
app_port: 7860
---
```

## Without a server

```bash
python demo/build_gallery.py                       # writes demo/gallery/, about 75 MB
python -m http.server -d demo/gallery 8000
```

This computes every photo at every quality once and saves the results as files, so the same page runs on any static host. Opening your own photos needs the server and is hidden there. The [website](https://latentzip.vercel.app/) is this version, on Vercel; [the project guide](development.md#build-this-website) shows how it is published.

## Change the page

The page is TypeScript without a framework, in `demo/web/`, with [three.js](https://threejs.org/) for the 3-D scenes and [anime.js](https://animejs.com/) for the motion. Where WebGL is missing, the walkthrough shows flat pictures instead, and it keeps still for readers who ask their system for less motion. The built files are kept in `demo/static/`, so running the demo needs no Node.js. To change it:

```bash
cd demo/web
npm install
npm run dev                    # live reload; run demo/server.py next to it
npm run build                  # writes demo/static/
```
