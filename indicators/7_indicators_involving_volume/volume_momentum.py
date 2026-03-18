#!/usr/bin/env python3
"""
Volume Momentum (Masters, p. 207)

Inputs
------
volume       : sequence of nonnegative volumes
short_length : int (e.g., 10)
mult         : int >= 2 (long window = short_length * mult)

Output
------
np.ndarray of length n, scaled roughly to [-50, 50] (0 in leading/invalid region).
"""

from __future__ import annotations
import math
from typing import Sequence
import numpy as np

EPS = 1e-60  # just in case

def _normal_cdf_scalar(x: float) -> float:
    """Standard normal CDF using math.erf (robust; no numpy.erf dependency)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def volume_momentum(volume: Sequence[float], short_length: int, mult: int = 2) -> np.ndarray:
    if short_length < 1:
        raise ValueError("short_length must be >= 1")
    mult = max(int(mult), 2)

    v = np.asarray(volume, dtype=float)
    n = v.size
    out = np.zeros(n, dtype=float)

    long_length = short_length * mult
    # Number of undefined at start: need full long window
    front_bad = long_length - 1

    # Skip early zero-volume history (as in the book)
    nz = np.nonzero(v > 0.0)[0]
    if nz.size:
        front_bad += int(nz[0])
    front_bad = min(front_bad, n)

    # Set undefined region to 0.0 (neutral), then compute remaining bars
    if front_bad >= n:
        return out

    # Denominator = exp(ln(mult)/3) == mult^(1/3)
    denom_const = math.exp(math.log(float(mult)) / 3.0)

    for icase in range(front_bad, n):
        # short window: [icase - short_length + 1 .. icase]
        s0 = icase - short_length + 1
        short_sum = float(np.sum(v[s0:icase + 1]))

        # long window: [icase - long_length + 1 .. icase]
        # reuse the overlap: start from short_sum then add the earlier part
        L0 = icase - long_length + 1
        long_sum = short_sum + float(np.sum(v[L0: s0]))

        # convert to means
        short_avg = short_sum / float(short_length) if short_length > 0 else 0.0
        long_avg  = long_sum  / float(long_length)  if long_length  > 0 else 0.0

        if long_avg > 0.0 and short_avg > 0.0:
            val = math.log(short_avg / long_avg) / denom_const
            out[icase] = 100.0 * _normal_cdf_scalar(3.0 * val) - 50.0
        else:
            out[icase] = 0.0

    return out


# ---------- quick demo ----------
if __name__ == "__main__":
    vol = [0,0,0] + [120,150,140,100,95,130,160,155,170,140,180,175,165,190,185,170,160,175,190,200,180,175,190,210,205,195,185,200,210,205,195,185,180,170,165,160]
    vm = volume_momentum(vol, short_length=5, mult=3)
    print([round(float(x), 4) if x else 0.0 for x in vm[-10:]])

