# The networks

Four small convolutional networks, 7,027,619 weights in all. The code is in [`latentzip/models.py`](https://github.com/dhruvkshah75/LatentZip/blob/main/latentzip/models.py).

| Network | Job | Input → output | Weights |
|---|---|---|---|
| `g_a` | encoder | photo → latent `y` | 1,493,312 |
| `g_s` | decoder | latent → photo | 1,493,123 |
| `h_a` | makes the hint | `y` → `z` | 1,040,768 |
| `h_s` | reads the hint | `z` → mean and spread of `y` | 2,992,992 |
| `entropy` | probabilities of `z` | | 7,424 |

## Shapes

For a 768 × 512 photo:

| Stage | Channels × height × width | Numbers |
|---|---|---|
| Photo | 3 × 512 × 768 | 1,179,648 |
| Latent `y` | 192 × 32 × 48 | 294,912 |
| Hint `z` | 128 × 8 × 12 | 12,288 |

Photos are padded to a multiple of 64 on the right and at the bottom by repeating the last pixels, and the padding is cut off after decoding. So any size works.

## Encoder and decoder

The encoder is four 5 × 5 convolutions with stride 2. Each one halves the width and height, so four of them give 1/16. The decoder mirrors it with four transposed convolutions.

```text
g_a:  3 → 128 → GDN → 128 → GDN → 128 → GDN → 192
g_s:  192 → 128 → IGDN → 128 → IGDN → 128 → IGDN → 3
```

![One filter on a 5 × 5 window gives one number; sliding it over the image gives one feature map](images/2-one-filter.svg)

A network like this has no idea how large the photo is. The same filters slide over whatever they are given.

## GDN, an activation made for compression

Most networks use ReLU between layers. LatentZip uses *generalized divisive normalization*, from Ballé et al.:

```text
output_i = x_i / sqrt( beta_i + sum over j of gamma_ij × x_j² )
```

Each channel is divided by how strongly related channels react at the same spot. Natural images need this because contrast is shared: where one edge filter responds strongly, its neighbours do too. Dividing that shared strength away leaves numbers that are closer to independent, and independent numbers are what an entropy model can price well.

`beta` must stay above 0 and `gamma` at or above 0, or the square root breaks. Training changes unconstrained numbers, and the layer squares them. The decoder uses the inverse, IGDN, which multiplies.

## Training through rounding

The file stores whole numbers, and rounding has a gradient of zero almost everywhere, so a network could not learn through it. Two tricks stand in during training:

- for counting **bits**, random noise between −½ and ½ is added instead of rounding. It has the same spread and keeps the cost smooth;
- for the **image**, the decoder gets the truly rounded values, and the gradient passes through as if nothing had been rounded.

The second part matters: the decoder trains on exactly what it will see in a real file.

For a slower walk from a single pixel to the whole network, read [How the network works](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/how-the-network-works.md) in the repository.
