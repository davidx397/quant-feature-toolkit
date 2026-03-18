#!/usr/bin/env python3
"""
Normalized OBV & Delta OBV (Masters, pp. 198–199)

- Norm OBV over a lookback L:
    signed_volume = sum_{i=0..L-1} sign(close[t-i] - close[t-i-1]) * volume[t-i]
    total_volume  = sum_{i=0..L-1} volume[t-i]
    value         = (signed_volume / total_volume) * sqrt(L)
    out[t]        = 100 * Phi(0.6 * value) - 50

- Delta OBV adds: out[t] -= out[t - delta_length] (and shifts front_bad).

We also skip any early region with zero volume (first nonzero volume), like the book.
"""

from __future__ import annotations
from math import sqrt, erf, log
from typing import Sequence, Tuple
import numpy as np

EPS = 1e-60  # only used as a guard if you want to clamp totals; logic below follows the book

def _normal_cdf_scalar(x: float) -> float:
    """Standard normal CDF using math.erf (robust across NumPy versions)."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def normalized_obv(
    close: Sequence[float],
    volume: Sequence[float],
    lookback: int,
) -> np.ndarray:
    """
    Normalized OBV (centered to ~[-50, 50]).

    Returns
    -------
    numpy.ndarray, same length as inputs. Leading undefined region is set to 0.0 (neutral).
    """
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = c.size
    if v.size != n:
        raise ValueError("close and volume must have the same length")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    out = np.zeros(n, dtype=float)

    # Find first bar where volume is known (>0); Masters skips earlier history
    nz = np.nonzero(v > 0)[0]
    if nz.size == 0:
        return out  # never any volume recorded → neutral zeros
    first_volume = int(nz[0])

    # front_bad is lookback (for the price compare) + first_volume (to avoid zero-volume era)
    front_bad = min(n, lookback + first_volume)

    # Main loop
    for t in range(front_bad, n):
        signed_vol = 0.0
        total_vol  = 0.0
        # window includes current bar; we look back i = 0..lookback-1
        for i in range(lookback):
            k = t - i
            # compare this close with the previous bar
            if c[k] > c[k - 1]:
                signed_vol += v[k]
            elif c[k] < c[k - 1]:
                signed_vol -= v[k]
            total_vol += v[k]

        if total_vol <= 0.0:
            out[t] = 0.0   # “Should never happen”, but match the C
        else:
            value = (signed_vol / total_vol) * sqrt(float(lookback))
            out[t] = 100.0 * _normal_cdf_scalar(0.6 * value) - 50.0

    # Leading region remains 0.0 (neutral), like the book
    return out


def delta_obv(
    close: Sequence[float],
    volume: Sequence[float],
    lookback: int,
    delta_length: int,
) -> np.ndarray:
    """
    Delta version: compute Norm OBV, then subtract the value from `delta_length` bars earlier.

    Returns
    -------
    numpy.ndarray, same length as inputs. Leading region (lookback + first_volume + delta_length) is 0.0.
    """
    if delta_length < 1:
        delta_length = 1

    base = normalized_obv(close, volume, lookback).copy()
    n = base.size

    # Recompute first_volume to match the same front_bad shift the book applies
    v = np.asarray(volume, dtype=float)
    nz = np.nonzero(v > 0)[0]
    first_volume = int(nz[0]) if nz.size else 0

    front_bad = min(n, lookback + first_volume + delta_length)

    # Work backwards like the C code (not strictly necessary, but identical)
    out = base.copy()
    for t in range(n - 1, front_bad - 1, -1):
        out[t] = out[t] - out[t - delta_length]

    # Zero the leading region per Masters
    out[:front_bad] = 0.0
    return out


# ---------------- Demo ----------------
if __name__ == "__main__":
    # Tiny smoke test (volume starts at index 3)
    close  = [100, 101, 102, 101, 103, 104, 103, 105, 106, 104, 107, 108]
    volume = [  0,   0,   0,  15,  18,  20,  12,  30,  28,  25,  35,  40]

    lookback = 5
    delta_L  = 3

    nobv = normalized_obv(close, volume, lookback)
    dobv = delta_obv(close, volume, lookback, delta_L)

    # Pretty print like your earlier scripts
    print("NormOBV:", [round(float(x), 4) for x in nobv])
    print("DeltaOBV:", [round(float(x), 4) for x in dobv])
