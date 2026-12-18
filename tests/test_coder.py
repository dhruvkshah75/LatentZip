import numpy as np
import pytest

from latentzip._coder import Tables
from latentzip.entropy import gaussian_tables

INT32 = np.iinfo(np.int32)


def random_tables(rng, n):
    """n valid tables of 1-200 slots plus escape, with random counts that add up to 2^16."""
    cdfs, offsets = [], []
    for _ in range(n):
        slots = int(rng.integers(1, 201)) + 1
        inner = np.sort(rng.choice(np.arange(1, 2**16), slots - 1, replace=False))
        cdfs.append([0, *inner.tolist(), 2**16])
        offsets.append(int(rng.integers(-300, 300)))
    return cdfs, offsets


def test_1000_random_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        cdfs, offsets = random_tables(rng, int(rng.integers(1, 9)))
        tables = Tables(cdfs, offsets)
        n = int(rng.integers(0, 300))
        indexes = rng.integers(0, len(cdfs), n, dtype=np.int32)
        values = rng.integers(-600, 600, n, dtype=np.int32)  # about half fall outside their table: escape
        extreme = rng.random(n) < 0.05
        values[extreme] = rng.choice([INT32.min, INT32.max, -(10**6), 70_000], extreme.sum())
        assert np.array_equal(tables.decode(tables.encode(values, indexes), indexes), values)


def test_gaussian_tables_round_trip_close_to_their_entropy():
    rng = np.random.default_rng(1)
    cdfs, offsets = gaussian_tables()
    tables = Tables(cdfs, offsets)
    indexes = rng.integers(0, 64, 200_000, dtype=np.int32)
    values, bits = np.empty_like(indexes), 0.0
    for i, (cdf, offset) in enumerate(zip(cdfs, offsets)):  # draw each value from its own table
        where = np.flatnonzero(indexes == i)
        slot = np.searchsorted(cdf, rng.integers(0, 2**16, len(where)), side="right") - 1
        slot = np.minimum(slot, len(cdf) - 3)  # not the escape slot
        values[where] = offset + slot
        bits -= np.log2(np.diff(cdf)[slot] / 2**16).sum()
    data = tables.encode(values, indexes)
    assert np.array_equal(tables.decode(data, indexes), values)
    assert abs(len(data) * 8 / bits - 1) < 0.01


def test_bad_input_raises_instead_of_crashing():
    with pytest.raises(ValueError):
        Tables([[0, 5, 5, 10]], [0])  # an empty slot could never be coded
    with pytest.raises(ValueError):
        Tables([[0, 10]], [0, 1])
    tables = Tables([[0, 9, 10]], [0])
    with pytest.raises(ValueError):
        tables.encode(np.zeros(3, np.int32), np.zeros(2, np.int32))
    with pytest.raises(IndexError):
        tables.encode(np.zeros(1, np.int32), np.array([7], np.int32))
