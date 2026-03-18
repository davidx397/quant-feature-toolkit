#!/usr/bin/env python3
"""
Intraday Intensity & Chaikin's Money Flow (Masters, pp. 181–182)

Implements two variants:
1) intraday_intensity_cmf(...)          -> Chaikin's Money Flow
2) intraday_intensity_normalized(...)   -> II normalized by EMA(volume)

Both follow the book's steps:
- Find the first bar with volume > 0 (first_volume)
- Compute the per-bar intraday-intensity numerator:
      100 * (2C - H - L) / (H - L) * Volume
  (guarding against H == L)
- Optionally smooth the numerator by a simple moving average over `lookback`
- Normalize:
    • CMF: divide by average volume over last `lookback` bars (same window)
    • Normalized II: divide by EMA(volume) with alpha = 2/(n_to_smooth+1)

Returns numpy arrays; leading undefined bars are set to 0.0 like the book’s “neutral”.
"""

from __future__ import annotations
from typing import Iterable, Tuple
import numpy as np

EPS = 1e-60


def _first_nonzero_volume(volume: np.ndarray) -> int:
    nz = np.nonzero(volume > 0)[0]
    return int(nz[0]) if nz.size else len(volume)  # if no nonzero volume, return n


def _intraday_numerator(high: np.ndarray,
                        low: np.ndarray,
                        close: np.ndarray,
                        volume: np.ndarray) -> np.ndarray:
    """Per-bar numerator: 100 * (2C - H - L)/(H - L) * V, with H>L guard."""
    num = np.zeros_like(close, dtype=float)
    rng = high - low
    mask = rng > 0.0
    # where H>L, compute; else stays 0
    num[mask] = 100.0 * (2.0 * close[mask] - high[mask] - low[mask]) / rng[mask] * volume[mask]
    return num


def _rolling_mean_last_k(x: np.ndarray, k: int) -> np.ndarray:
    """
    Rolling mean of the *last k* values, aligned to the right:
    out[i] = mean(x[i-k+1 : i+1]) for i >= k-1; earlier values = 0.
    """
    if k <= 1:
        return x.copy()
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out = np.zeros_like(x, dtype=float)
    i = np.arange(k - 1, len(x))
    out[i] = (csum[i + 1] - csum[i - k + 1]) / float(k)
    return out


def intraday_intensity_cmf(open_: Iterable[float],
                           high: Iterable[float],
                           low: Iterable[float],
                           close: Iterable[float],
                           volume: Iterable[float],
                           lookback: int) -> np.ndarray:
    """
    Chaikin's Money Flow per Masters (pp. 181–182).

    Steps:
      1) Compute per-bar numerator 100*(2C-H-L)/(H-L)*V from first nonzero volume onward.
      2) If lookback > 1, smooth the *numerator* by SMA over `lookback`
         (backward loop in C; here done as right-aligned rolling mean).
      3) For each bar i >= front_bad = first_volume + (lookback-1),
         divide the smoothed numerator by the average volume over the same window.

    Returns
    -------
    numpy.ndarray of shape (n,), floats. Leading undefineds set to 0.0.
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = len(c)
    if not (len(h) == len(l) == len(v) == n):
        raise ValueError("high, low, close, volume must have same length")

    out = np.zeros(n, dtype=float)

    first_vol = _first_nonzero_volume(v)
    if first_vol >= n:
        return out  # no valid volume at all

    # Raw numerator from first_vol onward
    num = np.zeros(n, dtype=float)
    num[first_vol:] = _intraday_numerator(h[first_vol:], l[first_vol:], c[first_vol:], v[first_vol:])

    # Optional numerator smoothing (SMA over lookback)
    if lookback > 1:
        num_sm = _rolling_mean_last_k(num, lookback)
    else:
        num_sm = num

    # CMF normalization: divide by average volume over the same window
    front_bad = first_vol + max(lookback - 1, 0)
    out[:front_bad] = 0.0

    if lookback <= 0:
        return out

    # Right-aligned rolling average volume
    v_avg = _rolling_mean_last_k(v, lookback)

    valid = (np.arange(n) >= front_bad) & (v_avg > 0.0)
    out[valid] = num_sm[valid] / v_avg[valid]
    # where v_avg == 0, keep 0.0 per book
    return out


def intraday_intensity_normalized(open_: Iterable[float],
                                  high: Iterable[float],
                                  low: Iterable[float],
                                  close: Iterable[float],
                                  volume: Iterable[float],
                                  lookback: int,
                                  n_to_smooth: int) -> np.ndarray:
    """
    General normalized Intraday Intensity:
      - Same numerator as CMF
      - If lookback > 1, smooth numerator by SMA(lookback)
      - Denominator is EMA(volume) with alpha = 2/(n_to_smooth+1)
        (only applied when n_to_smooth > 0)

    Returns array; leading undefineds set to 0.0.
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = len(c)
    if not (len(h) == len(l) == len(v) == n):
        raise ValueError("high, low, close, volume must have same length")

    out = np.zeros(n, dtype=float)

    first_vol = _first_nonzero_volume(v)
    if first_vol >= n:
        return out  # no valid volume

    # Numerator
    num = np.zeros(n, dtype=float)
    num[first_vol:] = _intraday_numerator(h[first_vol:], l[first_vol:], c[first_vol:], v[first_vol:])

    # Optional numerator SMA
    if lookback > 1:
        num_sm = _rolling_mean_last_k(num, lookback)
    else:
        num_sm = num

    # Denominator: EMA of volume if requested
    if n_to_smooth and n_to_smooth > 0:
        alpha = 2.0 / (n_to_smooth + 1.0)
        den = np.zeros(n, dtype=float)
        den[first_vol] = v[first_vol]
        for i in range(first_vol + 1, n):
            den[i] = alpha * v[i] + (1.0 - alpha) * den[i - 1]

        # Normalize where denominator > 0
        mask = den > 0.0
        out[mask] = num_sm[mask] / den[mask]
        # elsewhere remains 0.0
    else:
        # No denominator smoothing requested → just return the (optionally) smoothed numerator as-is
        out = num_sm

    # Per book, define “front_bad” to mirror where a full SMA window first exists
    front_bad = first_vol + max(lookback - 1, 0)
    out[:front_bad] = 0.0
    return out


# ---------------------- Demo ----------------------
if __name__ == "__main__":
    # Tiny toy data just to show usage; replace with real series.
    o = np.array([10, 10.1, 10.0, 10.3, 10.2, 10.25, 10.4, 10.45, 10.5, 10.55])
    h = np.array([10.2, 10.3, 10.1, 10.5, 10.4, 10.35, 10.5, 10.55, 10.6, 10.65])
    l = np.array([ 9.9, 10.0,  9.9, 10.1, 10.1, 10.15, 10.3, 10.35, 10.4, 10.45])
    c = np.array([10.1, 10.05, 10.2, 10.25, 10.2, 10.3, 10.45, 10.4, 10.55, 10.6])
    v = np.array([0, 0, 1200, 1500, 1300, 1600, 1800, 1700, 1750, 1900])  # note zeros at start

    lookback = 3
    cmf = intraday_intensity_cmf(o, h, l, c, v, lookback=lookback)
    ii_norm = intraday_intensity_normalized(o, h, l, c, v, lookback=lookback, n_to_smooth=10)

    # Pretty print last few rows (zeros shown as 0.0)
    np.set_printoptions(precision=4, suppress=True)
    print("CMF:", [round(float(x), 4) for x in cmf])
    print("Normalized II:", [round(float(x), 4) for x in ii_norm])
