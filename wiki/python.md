# Python

## Files

```python
from latentzip.codec import compress_file, decompress_file

compress_file("photo.png", "photo.lz", quality=3)
decompress_file("photo.lz", "decoded.png")
```

Both take `device="cuda"`. Each call loads the model again, so for more than one image use a `Codec`.

## Many images

```python
from pathlib import Path
from latentzip.codec import Codec, compress, decompress, load_image, tensor_to_image

codec = Codec.load(3, device="cuda")                    # quality 3

for path in Path("photos").glob("*.png"):
    data = compress(load_image(path), codec)            # bytes of a .lz file
    path.with_suffix(".lz").write_bytes(data)

codecs = {q: Codec.load(q) for q in (1, 2, 3, 4)}       # reads files of any quality
image = decompress(Path("photo.lz").read_bytes(), codecs)
tensor_to_image(image).save("decoded.png")
```

`load_image` returns a tensor of shape `(1, 3, H, W)` with values from 0 to 1, and `decompress` gives the same back. Any height and width from 1 pixel up works.

## Looking inside

`compress` and `decompress` are each two steps, which you can also call yourself:

| Function | Takes | Returns |
|---|---|---|
| `encode_latents(x, codec)` | an image | `Latents`: `z_hat`, `k`, `means`, `scales`, `size` |
| `pack(latents, codec)` | latents | the bytes of a `.lz` file |
| `unpack(data, codecs)` | bytes | the same `Latents`, and the codec for that quality |
| `decode_latents(latents, codec)` | latents | an image |
| `bit_costs(latents, codec)` | latents | the estimated bits of every value of `z` and of `y` |
| `read_header(data)` | bytes | quality, height, width and stream lengths, after checking the file |

For example, to see where a photo spends its bits:

```python
from latentzip.codec import Codec, bit_costs, encode_latents, load_image

codec = Codec.load(3)
latents = encode_latents(load_image("photo.png"), codec)
z_bits, y_bits = bit_costs(latents, codec)
heatmap = y_bits[0].sum(dim=0)                          # one number per 16 x 16 block
```

A damaged file, a file of another format or an unknown format version raises `ValueError` with a message that says which.

`Codec` objects are not safe to use from several threads at once on a GPU. Use one lock, as `demo/server.py` does.
