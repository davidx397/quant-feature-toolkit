#!/usr/bin/env python3
"""
Volume-Weighted MA Ratio (Masters)
----------------------------------
Formula (per the book/C++):
    raw = 1000 * ln( lookback * sum(volume*close) / ( sum(volume) * sum(close) ) ) / sqrt(lookback)
    VWMA Ratio = 100 * Phi(raw) - 50

Rules
- Window includes the current bar: [t-lookback+1 .. t].
- Skip the market history until the *first non-zero volume*; output zeros there.
- If the window’s total volume is zero (shouldn’t happen after the first non-zero),
  output 0.0 for that bar (neutral).

Returns
- NumPy array aligned to inputs; leading “undefined” region set to 0.0.
"""

from __future__ import annotations
import math
from typing import Sequence
import numpy as np

EPS = 1e-30

def normal_cdf(x):
    """
    Standard normal CDF that works whether x is a float or ndarray,
    without depending on numpy.erf (some builds omit it).
    """
    x = np.asarray(x, dtype=float)
    # vectorized math.erf
    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf_vec(x / math.sqrt(2.0)))

def vwma_ratio(close: Sequence[float], volume: Sequence[float], lookback: int) -> np.ndarray:
    if lookback < 2:
        raise ValueError("lookback must be >= 2")

    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    if c.shape != v.shape:
        raise ValueError("close and volume must have the same length.")

    n = c.size
    out = np.zeros(n, dtype=float)

    # Find first nonzero volume (skip early zero-volume history)
    nz = np.nonzero(v > 0)[0]
    if nz.size == 0:
        return out  # no volume at all → all neutral zeros
    first_volume = int(nz[0])

    front_bad = min((lookback - 1) + first_volume, n)
    # Leading undefined region stays 0.0 by design
    if front_bad >= n:
        return out

    # Prefix sums for O(1) window sums
    def _psum(x: np.ndarray) -> np.ndarray:
        return np.concatenate(([0.0], np.cumsum(x)))

    pv = v * c
    pre_v  = _psum(v)
    pre_c  = _psum(c)
    pre_vc = _psum(pv)

    root_lb = math.sqrt(float(lookback))

    for i in range(front_bad, n):
        s = i - lookback + 1
        e = i + 1  # exclusive for prefix arithmetic

        sum_v  = pre_v[e]  - pre_v[s]
        sum_c  = pre_c[e]  - pre_c[s]
        sum_vc = pre_vc[e] - pre_vc[s]

        if sum_v > 0.0 and sum_c > 0.0 and sum_vc > 0.0:
            ratio = (lookback * sum_vc) / (max(sum_v * sum_c, EPS))
            raw   = 1000.0 * math.log(max(ratio, EPS)) / root_lb
            out[i] = 100.0 * normal_cdf(raw) - 50.0
        else:
            out[i] = 0.0  # neutral safeguard (degenerate window)

    return out


# ------------------- demo -------------------
if __name__ == "__main__":
    close  = np.array([100,101,102,103,104,105,104,106,107,108,107,109], float)
    volume = np.array([  0,  0,  0, 10, 12, 11,  9, 14, 13, 15, 16, 18], float)
    lookback = 5

    vals = vwma_ratio(close, volume, lookback)
    # Pretty print like your other scripts
    print("VWMA Ratio:", [round(float(x), 4) for x in vals])
