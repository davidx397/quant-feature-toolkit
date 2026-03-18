# ma_difference.py
# Moving-Average Difference (normalized by ATR, then compressed with N(0,1) CDF)
# Ported from the book's C code on your page photo.

from __future__ import annotations
import math
from typing import Sequence, Tuple, Optional

try:
    import numpy as np
except ImportError:  # keep it usable without numpy, but numpy is recommended
    np = None  # type: ignore


def _as_array(x: Sequence[float]):
    """Convert to numpy array if available; otherwise keep as list."""
    if np is not None:
        return np.asarray(x, dtype=float)
    return list(map(float, x))


def normal_cdf(x: float) -> float:
    """Standard Normal CDF using erf (no SciPy needed)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _atr_at_index(
    i: int,
    period: int,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
) -> float:
    """
    Wilder-style ATR over 'period' bars ending at index i (inclusive).
    Requires an additional prior close at i - period to compute the first TR,
    which is why the calling code starts at: i >= period.
    """
    tr_sum = 0.0
    start = i - period + 1
    # first TR uses prev close at start-1
    prev_close = closes[start - 1]
    for k in range(start, i + 1):
        high = highs[k]
        low = lows[k]
        tr = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )
        tr_sum += tr
        prev_close = closes[k]
    return tr_sum / float(period)


def ma_difference(
    closes: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    short_length: int,
    long_length: int,
    lag: int,
) -> "np.ndarray | list":
    """
    Normalized Moving-Average Difference from the book page:

      output[i] = (short_MA - long_MA) / ( ATR(i, long_length+lag) *
                                           sqrt(| center_long - center_short |) )
      output[i] = 100 * Phi( 1.5 * output[i] ) - 50

    where:
      center_long  = 0.5*(long_length - 1) + lag
      center_short = 0.5*(short_length - 1)

    Returns an array with NaN (or None) for indices < front_bad,
    where front_bad = long_length + lag (ATR needs one extra prior close).
    """
    assert long_length > 0 and short_length > 0
    assert long_length >= short_length, "Book assumes long >= short"
    assert lag >= 0

    c = _as_array(closes)
    h = _as_array(highs)
    l = _as_array(lows)
    n = len(c)

    if len(h) != n or len(l) != n:
        raise ValueError("highs, lows, closes must be the same length")

    front_bad = long_length + lag  # ATR window needs a prior close
    out = [math.nan] * n if np is None else np.full(n, np.nan)

    # Precompute the constant “center distance” factor used in denominator
    center_long = 0.5 * (long_length - 1.0) + float(lag)
    center_short = 0.5 * (short_length - 1.0)
    center_diff = math.sqrt(abs(center_long - center_short))  # book code

    for i in range(front_bad, n):
        # ---- long MA (last long_length closes ending at i)
        long_sum = 0.0
        for k in range(i - long_length + 1, i + 1):
            long_sum += c[k]
        long_ma = long_sum / float(long_length)

        # ---- short MA (last short_length closes ending at i)
        short_sum = 0.0
        for k in range(i - short_length + 1, i + 1):
            short_sum += c[k]
        short_ma = short_sum / float(short_length)

        # ---- ATR over (long_length + lag) ending at i
        atr_val = _atr_at_index(i, long_length + lag, h, l, c)

        denom = (center_diff * atr_val)
        num = (short_ma - long_ma)
        z = num / (denom + 1e-60)  # guard as in the book

        # compress with normal CDF (scale 1.5), shift to [-50, 50] about 0
        out[i] = 100.0 * normal_cdf(1.5 * z) - 50.0

    return out


# ------------------------ demo / quick test ------------------------
if __name__ == "__main__":
    # Tiny made-up series just to show it runs.
    closes = [100, 101, 100, 102, 103, 105, 104, 106, 107, 108, 107, 109, 110]
    highs  = [c + 0.8 for c in closes]
    lows   = [c - 0.8 for c in closes]

    short_len = 3
    long_len  = 6
    lag       = 2

    mad = ma_difference(closes, highs, lows, short_len, long_len, lag)

    # Pretty print last few values
    if np is not None:
        print(np.round(mad, 4))
    else:
        print([None if (v is None or (isinstance(v,float) and math.isnan(v))) else round(v,4) for v in mad])
