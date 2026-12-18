# One photo, step by step

This page follows one photo through the codec with its real numbers: `kodim23`, the two parrots, 768 × 512 pixels, at quality 2. The [demo](https://dhruvkshah75.github.io/LatentZip/demo/) shows the same steps as pictures, for any of the 24 test photos.

![The photo, one latent channel, its predicted spread, and the bits spent on each block (here at quality 3)](images/inside-kodim23.png)

## 1. The photo

768 × 512 pixels with three colours each: 1,179,648 numbers, one byte per number. That is 1,180 KB without compression, or 558 KB as a PNG.

The width is a multiple of 64 and so is the height, so nothing has to be padded.

## 2. The latent

The encoder turns it into 192 channels of 48 × 32 numbers: 294,912 values, four times fewer than it started with. If the codec stopped here and stored every value in one byte, the file would still be 295 KB. The real saving comes from knowing what the values will be.

## 3. The hint

A second network shrinks the latent to 128 channels of 12 × 8 values and rounds them. Of these 12,288 values, only 11% are not 0, and all lie between −15 and 12. Range-coded with one table per channel, they take **622 bytes**.

## 4. The prediction

The third network reads the hint and predicts a mean and a spread for all 294,912 latent values. How sure it is differs enormously:

- For 68% of the values it predicts the smallest possible spread: "I know this one".
- The largest spread in this photo is 20.2: "this could be almost anything".
- 44 of the 64 probability tables are used.

## 5. The differences

The codec stores `k = round(y − mean)`:

| k | Share of the values |
|---|---|
| 0 | 94.9% |
| 1 or −1 | 3.5% |
| anything else | 1.6% |

The largest difference in this photo is 31.

Two values from channel 143, the one that costs most:

| Where | Predicted mean | Spread | Stored `k` | Cost |
|---|---|---|---|---|
| Blurred background, top | −5.8 | 3.5 | −5 | 4.6 bits |
| Near the red parrot's head | −7.2 | 1.1 | 6 | 20.2 bits |

The second value is the most expensive one in the channel. The model was fairly sure, and wrong: 6 is more than five spreads away from its guess. Being confidently wrong is what costs bits, not being unsure.

## 6. The bits

All 294,912 differences together cost 67,163 bits, an average of **0.23 bits per value**. Less than a quarter of a bit for each number is only possible because most are predicted almost perfectly: 82% of the values cost less than a hundredth of a bit each.

The bits are spread very unevenly:

- 78% of them go to the 5% of values that are not 0.
- 10 of the 192 channels use 44% of them. 35 channels are not used at all: each costs less than one bit for the whole photo.
- The most expensive block of 16 × 16 pixels, on a parrot's face, takes 355 bits. The cheapest takes 0.7. As raw pixels, each block is 6,144 bits.
- The busiest tenth of the blocks takes 38% of the bits. The quieter half of the photo takes 13%.

**What the prediction is worth.** Without a hint, the best possible approach with one fixed table per channel, tuned to exactly this photo and given away for free, would need about 12.3 KB. With the hint it is 8.4 KB plus 0.6 KB for the hint itself: 27% less.

## 7. The file

| Part | Bytes | Share |
|---|---|---|
| Header | 26 | 0.3% |
| Hint | 622 | 6.9% |
| Latent | 8,411 | 92.8% |
| **Total** | **9,059** | |

The first 26 bytes, as they are in the file:

```text
4c 5a 30 31   01   02   00 02 00 00   00 03 00 00   6e 02 00 00   db 20 00 00   10 91 c4 22
"LZ01"        v1   q2   512 high      768 wide      622 bytes     8,411 bytes   checksum
```

The numbers look reversed because the smallest byte comes first: `00 02` is 2 × 256 = 512.

## 8. And back

The decoder reads the 622 bytes of the hint, runs the same prediction network and gets the same 294,912 means and spreads. With those it can read the other 8,411 bytes. It adds each mean back and runs the decoder network.

The result is 35.0 dB from the original, in a file 130 times smaller than the raw pixels and 60 times smaller than the PNG.

## Try it yourself

```python
from latentzip.codec import Codec, bit_costs, encode_latents, load_image, pack, read_header

codec = Codec.load(2)
latents = encode_latents(load_image("data/kodak/kodim23.png"), codec)
z_bits, y_bits = bit_costs(latents, codec)

print("share of zeros  ", (latents.k == 0).float().mean().item())
print("bits per value  ", y_bits.mean().item())
print("dearest block   ", y_bits[0].sum(dim=0).max().item())
print(read_header(pack(latents, codec)))
```

A file made on a GPU can differ from this by a few bytes, because the encoder's last digits differ there. Both decode correctly.
