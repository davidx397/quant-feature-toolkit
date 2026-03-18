#!/usr/bin/env python3
# deviation_from_predicted.py
# Timothy Masters — Deviation from Predicted Value (paired-market indicator)
# Exact port of VAR_DEVIATION from COMP_VAR.CPP (logs, windowed OLS, RMS normalize, compress).

from __future__ import annotations
import math
from typing import Iterable, List

def _normal_cdf(x: float) -> float:
    """Standard normal CDF using math.erf (no numpy required)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def deviation_from_predicted(
    close1: Iterable[float],   # dependent (Y) — e.g., member equity
    close2: Iterable[float],   # independent (X) — e.g., index
    lookback: int,             # window length (>=2)
    smooth_len: int = 1        # optional EMA smoothing length (>1 enables)
) -> List[float]:
    """
    Returns a list (same length as inputs) of the Deviation-from-Predicted indicator.
    Early values [0..lookback-2] are 0.0 to match the C code's 'neutral' front-bad region.

    Steps (per Masters):
      1) Over window [t-lookback+1 .. t], compute xmean, ymean of log prices.
      2) Compute slope coef = sum((x - xmean)*(y - ymean)) / sum((x - xmean)^2).
         If denom is 0, set coef=1 to avoid division by zero (as in the book code).
      3) For the same window, accumulate squared residuals of (y - ymean) - coef*(x - xmean).
         The final residual from the loop corresponds to the *current bar*.
      4) denom = sqrt( mean squared residual ); value = current_residual / denom.
      5) factor = lookback**(-1/6); output = 100 * Phi(factor * value) - 50.
      6) Optionally EMA-smooth (alpha = 2/(smooth_len+1)) from the first valid bar onward.
    """
    y = list(close1)
    x = list(close2)
    n = len(y)
    if len(x) != n:
        raise ValueError("close1 and close2 must have the same length")
    if lookback < 2:
        lookback = 2

    out = [0.0] * n
    front_bad = lookback - 1
    if front_bad > n:
        return out

    # Main computation
    for t in range(front_bad, n):
        # 1) Means of log prices over the window (inclusive of t)
        xmean = 0.0
        ymean = 0.0
        for i in range(lookback):
            k = t - i
            xmean += math.log(x[k])
            ymean += math.log(y[k])
        xmean /= lookback
        ymean /= lookback

        # 2) OLS slope coef of y on x (centered)
        xss = 0.0
        xy  = 0.0
        for i in range(lookback):
            k = t - i
            xdiff = math.log(x[k]) - xmean
            ydiff = math.log(y[k]) - ymean
            xss += xdiff * xdiff
            xy  += xdiff * ydiff
        coef = (xy / xss) if xss > 0.0 else 1.0

        # 3) Residuals across the window, counting backwards so 'diff' is current-bar residual at the end
        sumsq = 0.0
        diff  = 0.0
        for i in range(lookback - 1, -1, -1):
            k = t - i
            xdiff = math.log(x[k]) - xmean
            ydiff = math.log(y[k]) - ymean
            diff  = ydiff - coef * xdiff
            sumsq += diff * diff

        # 4) Normalize by RMS error and compress
        denom = math.sqrt(sumsq / lookback)
        if denom > 0.0:
            value  = diff / denom
            factor = lookback ** (-1.0 / 6.0)  # == 1 / exp(log(lookback)/6)
            out[t] = 100.0 * _normal_cdf(factor * value) - 50.0
        else:
            out[t] = 0.0

    # 5) Optional EMA smoothing of the computed series (from first valid bar)
    if smooth_len and smooth_len > 1:
        alpha = 2.0 / (smooth_len + 1.0)
        sm = out[front_bad]
        for t in range(front_bad + 1, n):
            sm = alpha * out[t] + (1.0 - alpha) * sm
            out[t] = sm

    return out

# -------------------- demo --------------------
if __name__ == "__main__":
    # Tiny synthetic example (replace with real series of equal length)
    idx  = [100,101,102,103,102,104,105,104,106,107,108,107,109,110,111]
    memb = [ 98, 99,101,102,101,103,104,103,105,106,107,106,108,109,110]

    vals = deviation_from_predicted(memb, idx, lookback=5, smooth_len=5)
    print([round(v, 4) for v in vals])
