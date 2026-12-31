"""NumPy paired-PSU Taylor mean on the same ordered four-column CSV."""

import sys
import time

import numpy as np
import pandas as pd

data = pd.read_csv(sys.argv[1], dtype=float)
batch = int(sys.argv[2])
h, u, w, y = [np.ascontiguousarray(data[k]) for k in data]
if not np.isfinite([h, u, w, y]).all() or (w < 0).any():
    raise ValueError("invalid data")
starts = np.r_[0, np.flatnonzero((np.diff(h) != 0) | (np.diff(u) != 0)) + 1]
if not np.all(h[starts[::2]] == h[starts[1::2]]) or not np.all(
    np.diff(h[starts[::2]]) > 0
):
    raise ValueError("expected ordered pairs")
scratch = np.empty_like(w)


def estimate():
    mass = np.add.reduceat(w, starts)
    total = np.add.reduceat(np.multiply(w, y, out=scratch), starts)
    s = mass.sum()
    m = total.sum() / s
    z = (total - m * mass) / s
    diff = z[::2] - z[1::2]
    return float(m), float(diff @ diff)


print(*estimate())
if batch:
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(batch):
            estimate()
        print((time.perf_counter_ns() - start) / batch / 1e6)
