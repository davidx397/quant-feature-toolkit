#!/usr/bin/env python3
"""
Reactivity (Masters, pp. 188–189)
---------------------------------
- Finds the recent high/low range over a (lookback+1)-bar window.
- Exponentially smooths both RANGE and VOLUME with
    alpha = 2 / (lookback * multiplier + 1).
- Forms an aspect ratio: (current window range / smoothed_range) / smoothed_volume.
- Multiplies by price momentum over 'lookback' bars and normalizes by smoothed_range.
- Final compression: 100 * Phi(0.6 * x) - 50.

Notes
-----
• We skip all initial zero-volume bars (common in older histories).
• Undefined early region is set to 0.0 (neutral), matching the book’s style.
• Uses math.erf (not numpy.erf) to keep portability.
"""

from __future__ import annotations
from typing import Sequence, List
import numpy as np
import math

EPS = 1e-12

def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorized standard normal CDF using math.erf under the hood."""
    # np.vectorize keeps it simple and avoids np.erf (not always built)
    vec = np.vectorize(lambda t: 0.5 * (1.0 + math.erf(t / math.sqrt(2.0))))
    return vec(x)

def reactivity(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    volume: Sequence[float],
    lookback: int = 20,
    multiplier: float = 2.0,
) -> np.ndarray:
    """
    Compute the scaled Reactivity series.

    Parameters
    ----------
    high, low, close, volume : same-length sequences
    lookback   : int   (price momentum distance; also used in smoothing alpha)
    multiplier : float (appears in alpha = 2 / (lookback*multiplier + 1))

    Returns
    -------
    np.ndarray of length n, scaled to about [-50, 50].
    """
    h = np.asarray(high,   dtype=float)
    l = np.asarray(low,    dtype=float)
    c = np.asarray(close,  dtype=float)
    v = np.asarray(volume, dtype=float)

    n = c.size
    if not (h.size == l.size == c.size == v.size):
        raise ValueError("high, low, close, volume must be the same length.")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    # Find the first non-zero volume bar
    nz = np.nonzero(v > 0.0)[0]
    first_volume = int(nz[0]) if nz.size else 0

    # Leading undefined bars:
    #   need 'lookback' history PLUS we skip the zero-volume prefix
    front_bad = lookback + first_volume

    out = np.zeros(n, dtype=float)  # initialize to neutral 0.0

    if n <= front_bad:
        return out

    # Smoothing constant
    alpha = 2.0 / (lookback * float(multiplier) + 1.0)
    one_ma = 1.0 - alpha

    # ---- Initialization of smoothed_range and smoothed_volume ----
    # start from first bar (book starts at first bar, then updates over first_volume..first_volume+lookback-1)
    highest = h[0]
    lowest  = l[0]
    smoothed_range  = max(highest - lowest, 0.0)
    smoothed_volume = v[0]

    # Warm up across first_volume..first_volume+lookback-1 (if available)
    end_init = min(first_volume + lookback, n)
    for i in range(first_volume + 1, end_init):
        if h[i] > highest:
            highest = h[i]
        if l[i] < lowest:
            lowest = l[i]
        rng = max(highest - lowest, 0.0)
        smoothed_range  = alpha * rng + one_ma * smoothed_range
        smoothed_volume = alpha * v[i] + one_ma * smoothed_volume

    # ---- Main loop ----
    for icase in range(front_bad, n):
        # Range over a (lookback+1)-bar window: [icase-lookback .. icase] inclusive
        lo = l[icase]
        hi = h[icase]
        for k in range(1, lookback + 1):
            pk = icase - k
            if pk < 0:
                break
            if h[pk] > hi:
                hi = h[pk]
            if l[pk] < lo:
                lo = l[pk]
        window_range = max(hi - lo, 0.0)

        # Update smoothed range & volume
        smoothed_range  = alpha * window_range + one_ma * smoothed_range
        smoothed_volume = alpha * v[icase]     + one_ma * smoothed_volume

        # Aspect ratio (numerator only first)
        aspect_ratio = window_range / max(smoothed_range, EPS)
        # Divide by smoothed volume (if both positive), else set benign 1.0
        if v[icase] > 0.0 and smoothed_volume > 0.0:
            aspect_ratio /= smoothed_volume
        else:
            aspect_ratio = 1.0

        # Price momentum over 'lookback' bars, then normalized by smoothed_range
        raw = aspect_ratio * (c[icase] - c[icase - lookback])
        raw /= max(smoothed_range, EPS)

        # Final compression
        out[icase] = 100.0 * _normal_cdf(0.6 * raw) - 50.0

    # Bars before 'front_bad' are left at 0.0 (neutral), like the book.
    return out


# ------------------ quick demo ------------------
if __name__ == "__main__":
    # Tiny synthetic data just to show it runs.
    close = np.array([100, 101, 102, 101, 103, 104, 103, 105, 106, 104, 107, 108, 109, 108, 110], float)
    high  = close * 1.01
    low   = close * 0.99
    vol   = np.array([0, 0, 1200, 1300, 1250, 1400, 1500, 1600, 1550, 1700, 1650, 1800, 1750, 1850, 1900], float)

    vals = reactivity(high=high, low=low, close=close, volume=vol, lookback=5, multiplier=2.0)

    # Pretty print (zeros compact)
    pretty = [f"{x:.4f}" if abs(x) > 0 else "0.0" for x in vals]
    print("Reactivity:", pretty)
