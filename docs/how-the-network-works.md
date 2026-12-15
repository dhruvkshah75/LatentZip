# How the LatentZip network works, from pixels to pixels

This note follows one image through the network from left to right. It explains each term when it first appears. It covers only the encoder `g_a` and the decoder `g_s` in [`latentzip/models.py`](../latentzip/models.py). Training is covered only at the level needed to understand what the weights are.

The running example is one Kodak image: 768 pixels wide and 512 pixels tall.

```
image ──▶ g_a (4 layers) ──▶ latent y ──▶ round ──▶ g_s (4 layers) ──▶ rebuilt image
```

![Full flow of shapes through encoder and decoder](images/4-pipeline.svg)


---

## 1. The image is a grid of numbers

A pixel is one dot of the image. A colour pixel has three numbers: red, green and blue (RGB). Each number is between 0 (none of that colour) and 255 (full colour).

So the 768×512 image is three grids of numbers, each 512 rows by 768 columns:

- one grid holds the red value of every pixel,
- one grid holds the green value of every pixel,
- one grid holds the blue value of every pixel.

**Channel:** one of these full grids is a channel. The image has 3 channels.

![An image as three channel grids](images/1-image-channels.svg)


Here is the top-left 4×4 corner of the red channel, as an example:

```
red channel (top-left corner)
 52  55  61 200
 50  54  60 205
 51  53  62 210
 49  52  59 208
```

The left part is dark red and the right column is bright red. So there is a vertical edge between the third and fourth columns.

`load_image` in `codec.py` divides every number by 255, so all values are between 0 and 1. Neural networks train better with small numbers.

### The tensor shape (B, C, H, W)

**Tensor:** a multi-dimensional array of numbers. PyTorch stores the image as a tensor with 4 dimensions:

| Letter | Name | Value here | Meaning |
|---|---|---|---|
| B | batch | 1 | How many images are processed together |
| C | channels | 3 | How many grids per image |
| H | height | 512 | Rows in each grid |
| W | width | 768 | Columns in each grid |

So the input is a tensor of shape **(1, 3, 512, 768)**. In training, B is larger (for example 16 crops at once), but each image goes through the network in the same way.

---

## 2. A neuron is a weighted sum

A **neuron** is the basic unit of a neural network. It does one calculation:

1. Take some input numbers.
2. Multiply each input by its own **weight**.
3. Add all the products together, then add one extra number, the **bias**.

For inputs $x_1, \dots, x_n$, weights $w_1, \dots, w_n$ and bias $b$:

$$
z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b
$$

Example with 3 inputs:

$$
x = (0.2,\ 0.5,\ 0.9), \quad w = (0.4,\ -0.1,\ 0.3), \quad b = 0.1
$$

$$
z = 0.08 - 0.05 + 0.27 + 0.1 = 0.40
$$

The weights and the bias are the **parameters** of the network. They are the numbers that training changes. Everything else (the layer sizes, the kernel size, the stride) is fixed by you in the code.

A large positive weight means "this input pushes the result up". A negative weight means "this input pushes the result down". So a neuron's weights describe what input pattern makes it give a large output.

---

## 3. Why not connect everything to everything

In a basic ("fully connected") network, each neuron takes **every** input value. Our input has

$$
3 \times 512 \times 768 = 1{,}179{,}648
$$

values. One neuron would need over a million weights, and a layer needs millions of neurons. That is far too many weights to store or train.

It is also wasteful. To decide whether there is an edge at one place, you need only the pixels near that place. A pixel at the far corner of the image does not help.

A convolutional layer fixes both problems with two rules:

- **Local connection:** each neuron looks only at a small window of the input.
- **Weight sharing:** every neuron in the same output grid uses the same weights.

The next sections explain both rules.

---

## 4. Layer 1: one filter looking at one window

The first layer is `conv(3, 128)`, which is `nn.Conv2d(3, 128, 5, stride=2, padding=2)`.

### The window

Each neuron in layer 1 looks at a **5×5 window** of pixels. The window goes through **all 3 channels**. So one neuron gets

$$
5 \times 5 \times 3 = 75
$$

input values: 25 red values, 25 green values and 25 blue values from the same 5×5 spot. It has 75 weights (one per input) and 1 bias. It gives **one output number**.

### Filter (also called kernel)

The set of 75 weights is called a **filter** or **kernel**. It is a small 3×5×5 block of numbers. It describes the pattern that the neuron responds to.

Small example, using a 3×3 filter on one channel so the arithmetic is short. This filter detects a vertical edge from dark (left) to bright (right):

```
filter            window A (edge)      window B (flat)
-1  0  1          0.1 0.1 0.9          0.5 0.5 0.5
-1  0  1          0.1 0.1 0.9          0.5 0.5 0.5
-1  0  1          0.1 0.1 0.9          0.5 0.5 0.5
```

Multiply each window value by the filter value in the same place, then add (bias = 0):

- Window A: each row gives $-0.1 + 0 + 0.9 = 0.8$, so the total is $3 \times 0.8 = 2.4$. Large output: an edge is here.
- Window B: each row gives $-0.5 + 0 + 0.5 = 0$, so the total is $0$. No output: the area is flat.

A real layer-1 filter does the same, but with a 5×5 window over all 3 colour channels. In a trained network, the filters look like edge detectors, colour-change detectors and similar simple patterns. With random weights (Day 4), they detect random patterns.

---

## 5. Sliding the filter: one filter makes one output channel

The same filter is placed at many positions on the image. At each position, it computes one number. This is weight sharing: the same 75 weights are used at every position. An edge detector is useful everywhere, so it is learned once.

### Stride

**Stride** is how far the window moves between positions. With stride 2, the window moves 2 pixels to the right each time, and 2 pixels down at the end of each row. So it lands on every second column and every second row.

```
stride 1: window starts at columns 0, 1, 2, 3, 4, 5, ...   -> as many outputs as columns
stride 2: window starts at columns 0,    2,    4,    ...   -> half as many outputs
```

Stride 2 halves the width and halves the height. That is how each encoder layer makes the grid smaller.

### Padding

A 5×5 window centred on an edge pixel would hang 2 pixels outside the image. **Padding** adds a border of zeros around the grid so the window always has values to read. `padding=2` adds 2 rows or columns of zeros on each side.

(This padding inside each layer is different from `pad_to`. `pad_to` makes the whole image a multiple of 64 before it enters the network.)

### Feature map

After the filter visits every position, the output values form a new grid. This grid is called a **feature map**. It shows **where** the filter's pattern appears in the image: large values where the pattern is, small values where it is not.

For our image, with stride 2, one feature map is 256 rows by 384 columns.

**One feature map is one output channel.**

![One filter on a 5x5x3 window gives one number; sliding it gives one feature map](images/2-one-filter.svg)


---

## 6. 128 filters make 128 output channels

One filter detects one pattern. One pattern is not enough to describe an image. So layer 1 has **128 different filters**, each with its own 75 weights and its own bias.

Each filter slides over the whole image and makes its own feature map. So layer 1 outputs **128 feature maps**, each 256×384.

This is the meaning of the "128". It is the number of filters in the layer, which is the same as the number of output channels.

![128 filters give 128 output channels](images/3-many-filters.svg)


```
input:  3 channels   (R, G, B)                  each 512 × 768
          │
          │  128 filters, each 3 × 5 × 5, stride 2
          ▼
output: 128 channels (one per filter)           each 256 × 384
```

Two equal ways to read the output tensor of shape **(1, 128, 256, 384)**:

- 128 grids, where grid k shows where pattern k appears.
- 256×384 positions, where each position has 128 numbers that describe the 5×5 area around it.

The second reading is the important one for compression. The image is now described position by position, with a list of "how much of each pattern is here".

### How PyTorch stores the filters

All the filters of one layer are stored in one weight tensor:

```python
layer = nn.Conv2d(3, 128, 5, stride=2, padding=2)
layer.weight.shape   # (128, 3, 5, 5)  = (number of filters, depth of each filter, 5, 5)
layer.bias.shape     # (128,)          = one bias per filter
```

So `nn.Conv2d(cin, cout, 5)` means:

- `cin`: how many channels come in, so how deep each filter must be.
- `cout`: how many filters the layer has, so how many channels go out.

Parameter count of layer 1:

$$
128 \times (3 \times 5 \times 5 + 1) = 128 \times 76 = 9{,}728
$$

---

## 6b. What layer 1 trades, and why the weights fit any image size

This section answers three questions that come up once sections 4–6 make sense.

### Which way the connections go

A common mix-up is "75 neurons are connected to one neuron". The direction is the other way:

- One **output** neuron receives **75 pixel values** (a 5×5 square through R, G and B). It has 75 weights.
- At each position there are **128 output neurons**, one for each filter. All 128 read the **same** 75 input values, and each gives its own number.

So at every position, layer 1 turns 75 input numbers into 128 output numbers:

$$
\underbrace{5 \times 5 \times 3}_{75 \text{ inputs}} \;\longrightarrow\; \underbrace{128}_{\text{one number per filter}}
$$

Each of the 128 numbers goes into a different output channel, at the same row and column.

### The trade-off: less "where", more "what"

Each encoder layer changes the tensor in two ways at the same time:

- **The grid gets smaller** (stride 2). Each grid cell now stands for a larger area of the image, so the exact pixel position is described less directly.
- **The channels increase** (3 → 128). Each grid cell now has many numbers that describe what is in its area.

So, yes: the network gives up spatial resolution and gains features. Two details make this trade-off work without losing the image:

1. **Position is not thrown away. It moves into the features.** The coarse position is still the cell's row and column. The fine position inside the cell is carried by the feature values. For example, one filter can respond to "edge in the left part of my 5×5 square" and another to "edge in the right part". The filter positions also overlap (the square is 5 wide, positions are 2 apart), so neighbouring cells share pixels.
2. **The early layers do not shrink the data.** For a Kodak image, the input has $3 \times 512 \times 768 \approx 1.2$ million numbers, but the output of layer 1 has $128 \times 256 \times 384 \approx 12.6$ million (about 10.7× more). After layer 2 it is still about 2.7× more. The total becomes smaller only in layers 3 and 4. So the network first spreads the information out into many features, and then packs it into the latent.

### How the output is stored

For a 256×256 training crop, the output of layer 1 has shape (1, 128, 128, 128). Two of those 128s mean different things:

| Dimension | Value | Meaning |
|---|---|---|
| C | 128 | number of filters = number of channels |
| H | 128 | rows: 256 / 2 |
| W | 128 | columns: 256 / 2 |

The two values are equal here only by chance. For the 768×512 Kodak image, the same layer gives (1, 128, 256, 384): C is still 128, but H and W change.

You can read the tensor as 128 grids of 128×128, or as 128×128 positions with a list of 128 numbers at each position. Both readings describe the same numbers.

### Why W does not depend on the image size

Only four words are used below: **filter**, **pixel values**, **position** and **channel**.

- **75** = the number of pixel values the filter reads at one position: a 5×5 square through 3 colours, $5 \times 5 \times 3 = 75$. Each filter has one weight per pixel value, so 75 weights.
- **Position** = one place where the filter sits on the image. With stride 2, the positions are 2 pixels apart.
- **L** = how many positions there are. Each position gives one output cell, so L is also the number of cells in one output channel.

In a **fully connected** layer, every weight belongs to one fixed pixel. A larger image has more pixels, so it would need more weights. Those weights fit only one image size.

In a **convolution**, the weights belong to the filter, not to a pixel. The weight shape is

$$
(128,\ 3,\ 5,\ 5)
$$

128 filters, each 3 × 5 × 5 = 75 weights. There is no image height or width in this shape. A larger image only has **more positions**.

### The same calculation as one matrix multiplication

Small example: an 8×8 image, stride 2. The filter sits at 4 positions across and 4 down, so

$$
L = 4 \times 4 = 16
$$

1. **The weights $W$:** write the 75 weights of each filter as one row. 128 filters give 128 rows: $W$ is **128 × 75**.
2. **The pixel values:** at each of the 16 positions, write the 75 pixel values under the filter as one column. 16 positions give 16 columns: a table of **75 × 16**.
3. **Multiply:** row $k$ of $W$ times column $j$ (pair by pair, then add, then add the bias of filter $k$) gives one number: the output of filter $k$ at position $j$. This is the same calculation as in section 4.

$$
\underbrace{(128 \times 75)}_{W:\ \text{filters} \times \text{weights}} \cdot \underbrace{(75 \times 16)}_{\text{pixel values} \times \text{positions}} = \underbrace{(128 \times 16)}_{\text{channels} \times \text{positions}}
$$

4. **Back to channels:** each row of the result is one channel with 16 values. Arrange them as 4 × 4. Result: 128 channels, each 4 × 4.

![Convolution as one matrix multiplication](images/6-conv-as-matmul.svg)

For a real image, only L changes. Every column still has 75 pixel values, so $W$ stays the same:

| Image | Positions L | W |
|---|---|---|
| 8 × 8 | 4 × 4 = 16 | 128 × 75 |
| 256 × 256 crop | 128 × 128 = 16,384 | 128 × 75 |
| 768 × 512 Kodak image | 256 × 384 = 98,304 | 128 × 75 |

Later layers work the same way. In layer 2, the filter reads $5 \times 5 \times 128 = 3200$ values at each position (a 5×5 square through all 128 channels of layer 1). So its $W$ is $128 \times 3200$, again for any image size.

You can check this yourself. `F.unfold` builds the table of pixel values (one column per position), and the result matches `nn.Conv2d`:

```python
import torch, torch.nn.functional as F
from torch import nn

conv = nn.Conv2d(3, 128, 5, stride=2, padding=2)
for H, W in [(8, 8), (256, 256), (512, 768)]:
    x = torch.rand(1, 3, H, W)
    ref = conv(x)                                         # (1, 128, H/2, W/2)
    cols = F.unfold(x, 5, padding=2, stride=2)            # (1, 75, L): 75 pixel values per position
    out = conv.weight.view(128, 75) @ cols[0] + conv.bias[:, None]   # (128, L)
    out = out.view(1, 128, *ref.shape[2:])
    print(H, W, "L =", cols.shape[2], torch.allclose(out, ref, atol=1e-4))   # True each time
```

### What this means for LatentZip

- **One trained model works on every image size.** You train on 256×256 crops, and you test on 768×512 Kodak images with the same weights. A network made only of convolutions is called **fully convolutional**.
- **The only size rule** is the one from `pad_to`: height and width must be multiples of 16 (64 once the hyperprior exists), so that every stride-2 step divides evenly.
- **What does grow with the image** is $L$: the memory, the compute time, and the size of the latent. So a larger image gives a larger latent and a larger file, as it should.
- **The limit:** each output value sees only its receptive field (61×61 pixels after layer 4), not the whole image. For compression this is fine, because nearby pixels hold most of the useful information.

---

## 7. The activation: ReLU

After each convolution (except the last one), the code applies `nn.ReLU()`. **ReLU** (rectified linear unit) is a simple rule applied to every number on its own:

$$
\text{ReLU}(z) = \max(0, z)
$$

Positive numbers stay the same. Negative numbers become 0.

Why it is needed: a convolution is only multiplications and additions. If you stack four of them with nothing between, the result can always be rewritten as one single convolution. The extra layers would add nothing. A non-linear step between layers lets the network build complex patterns from simple ones.

An **activation function** is the name for this non-linear step. ReLU is a placeholder in `models.py`. On Day 5 it is replaced by GDN (generalised divisive normalisation), which works better for images.

**Layer:** in this note, one "layer" means one convolution followed by its activation.

---

## 8. Layers 2, 3 and 4: patterns of patterns

Layer 2 is `conv(128, 128)`. Its input is the 128 feature maps from layer 1. It works exactly like layer 1, with one difference: the input now has 128 channels, not 3.

So each layer-2 filter must cover all 128 channels:

$$
5 \times 5 \times 128 = 3{,}200 \text{ weights per filter}
$$

One layer-2 output value looks at a 5×5 window of **all 128 pattern maps** from layer 1. It combines them. For example: "vertical edge here, plus horizontal edge just below, gives a corner". So layer 2 detects patterns made of layer-1 patterns. Layer 3 detects patterns made of layer-2 patterns, and so on.

Each layer also sees a larger part of the original image. This area is called the **receptive field**:

| Output of | Receptive field in pixels |
|---|---|
| layer 1 | 5 × 5 |
| layer 2 | 13 × 13 |
| layer 3 | 29 × 29 |
| layer 4 | 61 × 61 |

So deep layers can describe large structures such as textures, repeated patterns and object parts.

Layer 4 is `conv(128, 192)`. It has 192 filters, so it outputs 192 channels. It has **no ReLU after it**, because the latent must be able to hold negative numbers.

### Shapes through the encoder

| Step | Layer | Output shape | Each output position covers |
|---|---|---|---|
| input | | (1, 3, 512, 768) | 1 pixel |
| 1 | conv(3, 128) + ReLU | (1, 128, 256, 384) | 2 × 2 pixels |
| 2 | conv(128, 128) + ReLU | (1, 128, 128, 192) | 4 × 4 pixels |
| 3 | conv(128, 128) + ReLU | (1, 128, 64, 96) | 8 × 8 pixels |
| 4 | conv(128, 192) | (1, 192, 32, 48) | 16 × 16 pixels |

("Covers" here means the step between neighbouring outputs. The receptive field in the table above is larger, so neighbouring outputs see overlapping areas.)

---

## 9. The latent y

The output of the encoder is called the **latent**, written $y$. Its shape is (1, 192, 32, 48).

Read it like this: the image is cut into a 32×48 grid of 16×16-pixel patches. For each patch, the latent holds **192 numbers**. Each number says how much of one learned pattern that patch contains.

This is the compact description of the image. It is the only thing that goes into the compressed file.

Count of numbers:

$$
\text{image: } 3 \times 512 \times 768 = 1{,}179{,}648
$$

$$
\text{latent: } 192 \times 32 \times 48 = 294{,}912
$$

The latent has 4 times fewer numbers. That alone is a small saving. The large saving comes later: after training, most latent numbers are close to 0. Rounding makes them exactly 0, and the entropy coder (Days 9–12) stores 0s with very few bits.

### Rounding

The file can store only whole numbers. So $y$ is rounded to $\hat{y}$ ("y-hat"): 0.3 becomes 0, −1.7 becomes −2. In the code this is `round_ste`. It rounds the values, but it lets the training signal pass through as if no rounding happened.

---

## 10. The decoder: from 192 numbers per patch back to pixels

The decoder `g_s` mirrors the encoder. It uses **transposed convolutions** (`nn.ConvTranspose2d`, the `deconv` helper).

A normal convolution reads a 5×5 window and writes 1 number. A transposed convolution does the opposite: it reads **1 number** and writes a **5×5 patch**.

Each input value acts like a stamp:

1. The filter is a 5×5 pattern (one per output channel).
2. The input value scales the pattern: a large value stamps it strongly, 0 stamps nothing, a negative value stamps the inverse.
3. With stride 2, neighbouring stamps are placed 2 pixels apart. So the output is twice as wide and twice as tall.
4. The stamps overlap, and where they overlap, their values add up.

One-dimensional example. Input values 2 and 3, a 3-wide filter [1, 2, 1], stride 2:

```
2 × [1 2 1]        ->  2  4  2
3 × [1 2 1]        ->        3  6  3   (shifted by 2)
sum                ->  2  4  5  6  3
```

Two inputs became five outputs. The middle value (5) mixes both stamps.

![Transposed convolution as overlapping stamps](images/5-decoder-stamping.svg)


In the decoder, each layer works on all channels at once, the same way as in the encoder. A filter in `deconv(192, 128)` reads all 192 latent channels at one position and stamps a 5×5 patch into each of the 128 output channels.

### Shapes through the decoder

| Step | Layer | Output shape |
|---|---|---|
| input $\hat{y}$ | | (1, 192, 32, 48) |
| 1 | deconv(192, 128) + ReLU | (1, 128, 64, 96) |
| 2 | deconv(128, 128) + ReLU | (1, 128, 128, 192) |
| 3 | deconv(128, 128) + ReLU | (1, 128, 256, 384) |
| 4 | deconv(128, 3) | (1, 3, 512, 768) |

The last layer has 3 filters, so it gives 3 channels: red, green and blue. That is the rebuilt image $\hat{x}$ ("x-hat").

In a trained decoder, each filter is a building block of real images: a piece of edge, a texture, a smooth colour change. The latent numbers say how strongly to stamp each block in each place. Layer by layer, coarse blocks become fine detail.

---

## 11. Where the knowledge lives: the weights

Everything the network "knows" is stored in its weights and biases. Nothing else changes during training.

| Network | Parameters |
|---|---|
| encoder `g_a` | 1,443,776 |
| decoder `g_s` | 1,443,587 |

- **Encoder weights** are pattern detectors. They decide what the 192 latent numbers of each patch mean.
- **Decoder weights** are building blocks. They decide what picture each latent number paints.

The encoder and decoder must agree on the meaning of each latent channel. They agree because they are trained together, as one system.

### What training does (overview)

On Day 4 the weights are random, so the output is noise. Training changes the weights in small steps:

1. Pass a batch of training crops through encoder and decoder.
2. Measure the **loss**: one number that says how bad the result is. On Day 4 it is the mean squared error between $\hat{x}$ and $x$.
3. **Backpropagation** computes the **gradient** of the loss for every weight: whether that weight should go up or down to reduce the loss, and how strongly.
4. The **optimiser** (usually Adam) moves every weight a small step in that direction.
5. Repeat many thousands of times.

On Day 5 the loss gets a second part, the **rate**: the estimated number of bits needed to store $\hat{y}$. Then training must keep the image accurate and keep the latent cheap at the same time. That pressure is what makes most latent numbers close to 0.

---

## 12. The flow mapped to the code

```python
class Autoencoder(nn.Module):
    def __init__(self, n=128, m=192):
        super().__init__()
        self.g_a = analysis_transform(n, m)   # section 4-8: 4 conv layers, 3 -> 128 -> 128 -> 128 -> 192 channels
        self.g_s = synthesis_transform(n, m)  # section 10: 4 deconv layers, 192 -> 128 -> 128 -> 128 -> 3 channels

    def forward(self, x):                     # x: (B, 3, H, W), values 0..1   (section 1)
        h, w = x.shape[-2:]
        y = self.g_a(pad_to(x))               # latent: (B, 192, H/16, W/16)    (section 9)
        y_hat = round_ste(y)                  # whole numbers                   (section 9)
        x_hat = self.g_s(y_hat)[..., :h, :w]  # rebuilt image, padding removed  (section 10)
        return {"x_hat": x_hat, "y_hat": y_hat}
```

---

## 13. Glossary

| Term | Meaning in this project |
|---|---|
| Pixel | One dot of the image: 3 numbers (R, G, B) |
| Channel | One full grid of numbers. The input has 3; layer outputs have 128 or 192 |
| Tensor | Multi-dimensional array; images use shape (B, C, H, W) |
| Neuron | Computes a weighted sum of its inputs plus a bias |
| Weight, bias | The numbers a neuron multiplies and adds; changed by training |
| Parameter | Any weight or bias |
| Filter / kernel | The weights of one convolution neuron, shape (cin, 5, 5) |
| Convolution | Sliding one filter over the input and computing one number at each position |
| Weight sharing | The same filter is used at every position |
| Window | The 5×5 square of pixel values under the filter at one position (through all input channels) |
| Position | One place where the filter sits on the image; L = number of positions |
| Stride | How far the filter moves between positions; 2 halves the size |
| Padding | Zeros added at the border so the window fits at the edges |
| Feature map | The grid made by one filter; equals one output channel |
| Activation (ReLU, later GDN) | Non-linear step between layers; ReLU sets negatives to 0 |
| Layer | One convolution plus its activation |
| Receptive field | The area of the original image that one output value depends on |
| Encoder `g_a` | Image to latent (analysis transform) |
| Latent $y$ | 192 numbers per 16×16 patch: the compact description |
| $\hat{y}$ | The latent rounded to whole numbers |
| Transposed convolution | Each input value stamps a scaled 5×5 pattern; stride 2 doubles the size |
| Decoder `g_s` | Latent to image (synthesis transform) |
| $\hat{x}$ | The rebuilt image |
| Loss | One number that measures how bad the result is |
| Gradient | For each weight, the direction and size of change that lowers the loss |
| Backpropagation | The method that computes all gradients |
| Optimiser | Applies small weight updates from the gradients (usually Adam) |
