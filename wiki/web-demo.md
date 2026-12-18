# Web demo

The demo compares LatentZip with JPEG and WebP at the same file size, and then walks through the codec step by step for the photo on screen.

![The comparison: one photo, split by a divider, at the same file size](images/demo-compare.png)

**Both sides are the same photo at the same tiny file size, about 9 KB.** This is not how JPEG normally looks: at its usual quality (75) it looks fine, but this photo then takes 42 KB. The image shows what each format can do with only 9 KB. To match the left side, JPEG needs about 28 KB, three times as much.

- **Compare.** Pick one of the 24 Kodak photos or open your own, choose the quality, and drag the divider. Zoom to 2×, 4× or 8× to see single pixels.
- **Look inside.** Seven steps from photo to file and back, with the real numbers of that photo: the latent, the hint, the prediction, the cost of every block, the bytes of the file.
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

This computes every photo at every quality once and saves the results as files, so the same page runs on any static host. Opening your own photos needs the server and is hidden there.

## Change the page

The page is TypeScript without a framework, in `demo/web/`. The built files are kept in `demo/static/`, so running the demo needs no Node.js. To change it:

```bash
cd demo/web
npm install
npm run dev                    # live reload; run demo/server.py next to it
npm run build                  # writes demo/static/
```
