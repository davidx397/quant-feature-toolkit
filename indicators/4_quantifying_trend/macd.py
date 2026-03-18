#!/usr/bin/env python3
"""
Masters-style MACD (normalized) + optional "MACD minus trigger"

Implements the code shown on pp. 120–121 of Timothy Masters,
*Statistically Sound Indicators for Financial Market Prediction*.

Key points:
- Uses EMA with alphas: 2/(N+1) for both short and long lengths.
- Normalizes (shortEMA - longEMA) by ATR * sqrt(|center difference|),
  where center difference = 0.5*(long_len-1) - 0.5*(short_len-1).
- Final scaling: 100*Phi(1.0*value) - 50 (Phi = standard normal CDF).
- Optional: subtract an EMA “trigger” of the normalized MACD (signal line).
"""

from __future__ import annotations
from math import erf, sqrt
from typing import Iterable, Tuple, Optional

import numpy as np


def _normal_cdf(x: np.ndarray | float) -> np.ndarray | float:
    """Standard normal CDF using erf (no SciPy dependency)."""
    return 0.5 * (1.0 + erf(np.asarray(x) / sqrt(2.0)))


def _atr_at_index(
    i: int,
    k: int,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> float:
    """
    Average True Range over the last k bars ending at index i (inclusive).
    k must be >= 1 and i >= 0. If k > i+1, it is clipped to i+1.
    """
    if k <= 0 or i < 0:
        return np.nan
    start = max(0, i - k + 1)
    tr_sum = 0.0
    for t in range(start, i + 1):
        prev_close = close[t - 1] if t > 0 else close[0]
        tr = max(high[t] - low[t], abs(high[t] - prev_close), abs(low[t] - prev_close))
        tr_sum += tr
    return tr_sum / (i - start + 1)


def masters_macd(
    close: Iterable[float],
    high: Iterable[float],
    low: Iterable[float],
    *,
    short_length: int = 12,
    long_length: int = 26,
    n_to_smooth: int = 9,          # if >1 and macd_minus_trigger=True, it’s the signal EMA length
    macd_minus_trigger: bool = False,
) -> np.ndarray:
    """
    Compute Masters-style normalized MACD series.

    Parameters
    ----------
    close, high, low : sequences of floats
        OHLC arrays of equal length.
    short_length : int
        Short EMA lookback (default 12).
    long_length : int
        Long EMA lookback (default 26).
    n_to_smooth : int
        If >1 and `macd_minus_trigger=True`, the trigger (signal) EMA length.
        Also used in ATR window selection (long_length + n_to_smooth).
    macd_minus_trigger : bool
        If True, subtract the trigger EMA from the normalized MACD.

    Returns
    -------
    np.ndarray
        Array of length N, with NaN in the first `long_length + max(0, n_to_smooth)` slots.
    """
    c = np.asarray(close, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(c)
    if not (len(h) == len(l) == n) or n == 0:
        raise ValueError("close, high, low must be same non-zero length")

    out = np.full(n, np.nan, dtype=float)

    # EMA alphas (Masters follows standard 2/(N+1))
    long_alpha = 2.0 / (long_length + 1.0)
    short_alpha = 2.0 / (short_length + 1.0)

    # Initialize EMAs at the first price (same as book snippet)
    long_sum = c[0]
    short_sum = c[0]
    out[0] = 0.0  # "poorly defined" at the first element, but mirrors the book

    # Precompute the center-difference factor (constant)
    center_diff = 0.5 * (long_length - 1.0) - 0.5 * (short_length - 1.0)
    denom_center = sqrt(abs(center_diff)) if center_diff != 0.0 else 1.0

    # Loop over bars
    for i in range(1, n):
        # EMA updates
        long_sum = long_alpha * c[i] + (1.0 - long_alpha) * long_sum
        short_sum = short_alpha * c[i] + (1.0 - short_alpha) * short_sum

        # ATR lookback k = long_length + n_to_smooth (clipped to available history)
        k = long_length + max(n_to_smooth, 0)
        k = min(k, i)
        atr_i = _atr_at_index(i, k, h, l, c) if k >= 1 else np.nan

        # Normalized MACD value (protect denominator)
        denom = (denom_center * (atr_i if np.isfinite(atr_i) else 0.0)) + 1e-15
        value = (short_sum - long_sum) / denom

        # Gaussian compression to ~[-50, 50]
        out[i] = 100.0 * _normal_cdf(1.0 * value) - 50.0

    # Optional: subtract trigger line (EMA of normalized MACD)
    if macd_minus_trigger and n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        # Start smoothing at the first defined index
        first_def = int(long_length + max(0, n_to_smooth))
        first_def = min(first_def, n - 1)
        # If we don't have that much history yet, start at earliest finite
        if not np.isfinite(out[first_def]):
            finite_idx = np.where(np.isfinite(out))[0]
            first_def = int(finite_idx[0]) if finite_idx.size else n  # nothing to do if empty

        if first_def < n:
            smoothed = out[first_def]
            for i in range(first_def + 1, n):
                smoothed = alpha * out[i] + (1.0 - alpha) * smoothed
                out[i] -= smoothed

    # Mask the early region as "undefined", like the book
    front_bad = long_length + max(0, n_to_smooth)
    out[:min(front_bad, n)] = np.nan
    return out


# ----------------------------- Demo -----------------------------
if __name__ == "__main__":
    # Small synthetic OHLC for quick smoke test
    rng = np.random.default_rng(0)
    N = 200
    base = np.cumsum(0.1 + 0.05 * rng.standard_normal(N))
    close = base
    high = close + 0.3 + 0.2 * rng.random(N)
    low = close - 0.3 - 0.2 * rng.random(N)

    macd_norm = masters_macd(
        close, high, low,
        short_length=12, long_length=26,
        n_to_smooth=9,
        macd_minus_trigger=False,
    )
    macd_minus_sig = masters_macd(
        close, high, low,
        short_length=12, long_length=26,
        n_to_smooth=9,
        macd_minus_trigger=True,
    )

    print("Normalized MACD (last 5):", np.round(macd_norm[-5:], 3))
    print("MACD - trigger (last 5): ", np.round(macd_minus_sig[-5:], 3))
