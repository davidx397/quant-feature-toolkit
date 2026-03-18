#!/usr/bin/env python3
"""
PVFIT — Price–Volume Fit (Masters, pp. 192–193)

- Uses log(volume + 1) as X and log(close) as Y over a rolling window.
- Slope = XY / XSS, then compress: 100 * Phi(9.0 * slope) - 50.
- Skips early region where volume == 0 (first nonzero volume), like the book.
"""

from __future__ import annotations
import math
import numpy as np

EPS = 1e-30

def normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard Normal CDF using math.erf; works for scalars or arrays."""
    arr = np.asarray(x, dtype=float)
    # vectorize math.erf for array inputs
    erf_vec = np.vectorize(lambda t: math.erf(t / math.sqrt(2.0)))
    y = 0.5 * (1.0 + (erf_vec(arr) if arr.ndim else math.erf(arr / math.sqrt(2.0))))
    return y

def pvfit(close, volume, lookback: int) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = c.size
    if v.size != n:
        raise ValueError("close and volume must have the same length")
    if lookback < 2:
        raise ValueError("lookback must be >= 2")

    out = np.zeros(n, dtype=float)

    # Skip history before volume existed
    nz = np.nonzero(v > 0)[0]
    if nz.size == 0:
        return out
    first_volume = int(nz[0])

    front_bad = min((lookback - 1) + first_volume, n)

    logc = np.log(np.maximum(c, 1e-300))  # prices must be > 0
    for icase in range(front_bad, n):
        s = icase - lookback + 1
        e = icase + 1
        x = np.log(v[s:e] + 1.0)  # log(volume + 1)
        y = logc[s:e]             # log(close)

        xmean = float(x.mean())
        ymean = float(y.mean())

        xdiff = x - xmean
        ydiff = y - ymean

        xss = float(np.dot(xdiff, xdiff))
        xy  = float(np.dot(xdiff, ydiff))

        slope = xy / (xss + EPS)
        out[icase] = 100.0 * normal_cdf(9.0 * slope) - 50.0

    return out

# -------------------- quick demo --------------------
if __name__ == "__main__":
    close  = np.array([100, 101, 102, 101, 103, 104, 103, 105, 106, 104, 107], float)
    volume = np.array([  0,   0,   0,  15,  18,  20,  12,  30,  28,  25,  35], float)
    lookback = 5

    pv = pvfit(close, volume, lookback)
    print("PVFIT:", [round(float(x), 4) for x in pv])
