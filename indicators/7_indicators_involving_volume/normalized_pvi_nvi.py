#!/usr/bin/env python3
"""
Normalized PVI / NVI (Masters, pp. 204–205)

- PVI: sum of log returns over lookback **only on bars where volume rises**
- NVI: sum of log returns over lookback **only on bars where volume falls**
- Normalize by sqrt(lookback) and by local volatility (std of log returns over
  volatility_length = max(2*lookback, 250)).
- Skip early zero-volume history exactly like the book.

Outputs arrays of length n with neutral 0.0 before the first computable index.
"""

from __future__ import annotations
import math
from typing import Literal
import numpy as np

EPS = 1e-300  # for safe logs

def normal_cdf_scalar(x: float) -> float:
    """Standard normal CDF using math.erf (no SciPy needed)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _variance_log_returns(logc: np.ndarray, icase: int, length: int) -> float:
    """
    Population variance of log-returns over [icase-length+1 .. icase], inclusive.
    Matches the C 'variance(1, ...)' routine (two-pass form, mean then variance).
    """
    # slice current and prior logs, then make the returns for the window
    seg  = logc[icase - length + 1 : icase + 1]
    prev = logc[icase - length : icase]
    r = seg - prev
    m = float(r.mean())
    return float(((r - m) ** 2).mean())

def _normalized_pvi_nvi(
    close, volume, lookback: int, kind: Literal["PVI", "NVI"]
) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = c.size
    if v.size != n:
        raise ValueError("close and volume must be the same length")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    # Volatility window (book uses this exact rule)
    volatility_length = max(2 * lookback, 250)

    out = np.zeros(n, dtype=float)

    # Skip early history with zero volume
    nz = np.nonzero(v > 0)[0]
    if nz.size == 0:
        return out  # never any volume
    first_volume = int(nz[0])

    # front_bad: need the whole volatility window, then add first_volume offset
    front_bad = min(volatility_length + first_volume, n)
    out[:front_bad] = 0.0  # neutral (book style)

    # Precompute log close
    logc = np.log(np.maximum(c, EPS))

    # Main loop
    for icase in range(front_bad, n):
        s = 0.0
        # Sum Eq. (7.23): select only bars where volume rises (PVI) or falls (NVI)
        for i in range(lookback):
            v_now  = v[icase - i]
            v_prev = v[icase - i - 1]
            if (kind == "PVI" and v_now > v_prev) or (kind == "NVI" and v_now < v_prev):
                # log close-to-close
                s += float(logc[icase - i] - logc[icase - i - 1])

        # Make independent of lookback
        s /= math.sqrt(float(lookback))

        # Local volatility = std of log returns over volatility_length (population std)
        var = _variance_log_returns(logc, icase, volatility_length)
        denom = math.sqrt(var)

        if denom > 0.0:
            z = s / denom
            out[icase] = 100.0 * normal_cdf_scalar(0.5 * z) - 50.0
        else:
            out[icase] = 0.0

    return out

def normalized_pvi(close, volume, lookback: int) -> np.ndarray:
    """Normalized Positive Volume Index (PVI)."""
    return _normalized_pvi_nvi(close, volume, lookback, kind="PVI")

def normalized_nvi(close, volume, lookback: int) -> np.ndarray:
    """Normalized Negative Volume Index (NVI)."""
    return _normalized_pvi_nvi(close, volume, lookback, kind="NVI")


# -------------------- quick demo --------------------
if __name__ == "__main__":
    # Small toy data; replace with your OHLCV
    close  = np.array([100, 101, 102, 101, 103, 104, 103, 105, 106, 104, 107, 108, 109, 108, 110], float)
    volume = np.array([  0,   0,   0,  15,  18,  20,  12,  30,  28,  25,  35,  37,  36,  38,  40], float)
    lb = 20  # keep small data; in real use pick >= 10–60

    pvi = normalized_pvi(close, volume, lb)
    nvi = normalized_nvi(close, volume, lb)

    # Pretty print like a Python list with rounded zeros
    print("PVI:", [round(float(x), 4) for x in pvi])
    print("NVI:", [round(float(x), 4) for x in nvi])
