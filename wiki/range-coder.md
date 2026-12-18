# The range coder

The range coder turns integers and their probabilities into bytes. It is about 120 lines of C++ in [`coder/range_coder.cpp`](https://github.com/dhruvkshah75/LatentZip/blob/main/coder/range_coder.cpp), written for this project, with Python bindings made with pybind11.

## The idea

Picture an interval, and cut it into slices as wide as each value is likely. To store a value, keep only its slice. Then cut that slice the same way for the next value.

```text
start        [------------------------------------------)
"0" (90%)    [-------------------------------------)
"0" (90%)    [--------------------------------)
"3" (1%)                                   [)
```

A likely value barely narrows the interval. A rare one narrows it a lot. At the end, any number inside the last interval identifies the whole sequence, and the number of digits it needs is the sum of −log₂ *p* over all the values. That is the theoretical minimum, and the coder gets within 0.02% of it on a million test symbols.

The decoder makes the same cuts. It looks at which slice the number from the file falls into, which gives the value, and continues inside that slice.

## Keeping it in 32 bits

The exact interval would need thousands of digits. So the coder keeps only a 32-bit window: whenever the interval is narrower than 2²⁴, its first byte is settled, is written out, and everything shifts up by 8 bits.

One detail makes this tricky. Adding to the lower end can carry into bytes that looked settled, like 0.1999 becoming 0.2000. The coder holds back the last byte and any run of `FF` bytes after it until no carry can reach them any more.

## A table for every value

Each value comes with the number of the table that predicts it. For the latent that is one of 64 spreads, for the hint it is the channel:

```python
from latentzip._coder import Tables
from latentzip.entropy import gaussian_tables

tables = Tables(*gaussian_tables())
data = tables.encode(values, indexes)        # two int32 arrays of the same length
values = tables.decode(data, indexes)        # needs the same indexes
```

## Values outside the table

A table covers all but one billionth of the probability. If a value still falls outside, the coder writes the escape slot and then the distance from the table in plain bits: first how many bits follow, then the bits. It costs 6 + log₂(*d* + 1) bits for a distance *d*. So every 32-bit integer can be stored, and an unusual photo makes a file slightly larger instead of breaking it.

## Tests

- 1,000 random round trips with random tables, including values far outside them and the smallest and largest 32-bit integers.
- One million values in C++, 4.7% of them escaped.
- File size within 1% of the entropy of the tables.
