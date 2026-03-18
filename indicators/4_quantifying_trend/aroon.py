# Aroon.py
# ------------------------------------------------------------
# Aroon Up, Aroon Down, and Aroon Difference (Up - Down)
# Converted from Timothy Masters' C code in
# "Statistically Sound Indicators for Financial Market Prediction".
#
# Notes:
# - The book’s loop searches the last `lookback` bars (including the
#   current bar) for the most-recent highest high and lowest low.
# - The percentage is 100 * (lookback - bars_since_extreme) / lookback.
# - Masters sets the first output value to a neutral number; here you
#   can choose:
#       * neutralize_first=True  -> set output[0] to 50 (Up/Down) or 0 (Diff)
#       * strict_lookback=False  -> compute even when fewer than `lookback`
#         bars exist (the original code does this by breaking when i<0).
#
# Usage:
#   python Aroon.py
# ------------------------------------------------------------
from __future__ import annotations

from typing import Iterable, Tuple, Optional, Literal
import numpy as np


def _as_1d(a: Iterable[float]) -> np.ndarray:
    """Convert to a 1D float array without copying when possible."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Input must be 1D.")
    return arr


def aroon_up(
    high: Iterable[float],
    lookback: int,
    *,
    neutralize_first: bool = True,
    strict_lookback: bool = False,
) -> np.ndarray:
    """
    Compute Aroon Up (0..100).

    high: sequence of high prices
    lookback: window size (integer > 0)
    neutralize_first: set the very first value to 50.0 to mimic book’s neutral init
    strict_lookback: if True, set the first `lookback` bars to NaN (require full history);
                     if False, compute using truncated history like the book’s loop.
    """
    h = _as_1d(high)
    n = h.size
    if lookback <= 0:
        raise ValueError("lookback must be positive.")

    out = np.empty(n, dtype=float)

    # Optionally mark first lookback bars undefined (NaN)
    if strict_lookback:
        out[:lookback] = np.nan

    # Book sets the very first output to neutral
    if neutralize_first:
        out[0] = 50.0

    for icase in range(n):
        # If strict and insufficient history, skip
        if strict_lookback and icase < lookback - 1:
            continue

        # Search the window [icase - lookback + 1, icase]
        imax = icase
        xmax = h[icase]
        for i in range(icase - 1, icase - lookback, -1):
            if i < 0:
                break
            if h[i] > xmax:
                xmax = h[i]
                imax = i

        out[icase] = 100.0 * (lookback - (icase - imax)) / lookback

    return out


def aroon_down(
    low: Iterable[float],
    lookback: int,
    *,
    neutralize_first: bool = True,
    strict_lookback: bool = False,
) -> np.ndarray:
    """
    Compute Aroon Down (0..100).

    low: sequence of low prices
    lookback: window size (integer > 0)
    neutralize_first: set the very first value to 50.0 to mimic book’s neutral init
    strict_lookback: if True, set the first `lookback` bars to NaN (require full history);
                     if False, compute using truncated history like the book’s loop.
    """
    l = _as_1d(low)
    n = l.size
    if lookback <= 0:
        raise ValueError("lookback must be positive.")

    out = np.empty(n, dtype=float)

    if strict_lookback:
        out[:lookback] = np.nan

    if neutralize_first:
        out[0] = 50.0

    for icase in range(n):
        if strict_lookback and icase < lookback - 1:
            continue

        imin = icase
        xmin = l[icase]
        for i in range(icase - 1, icase - lookback, -1):
            if i < 0:
                break
            if l[i] < xmin:
                xmin = l[i]
                imin = i

        out[icase] = 100.0 * (lookback - (icase - imin)) / lookback

    return out


def aroon_diff(
    high: Iterable[float],
    low: Iterable[float],
    lookback: int,
    *,
    neutralize_first: bool = True,
    strict_lookback: bool = False,
) -> np.ndarray:
    """
    Aroon Difference = Aroon Up - Aroon Down  (range roughly [-100, 100]).
    """
    up = aroon_up(high, lookback, neutralize_first=neutralize_first, strict_lookback=strict_lookback)
    dn = aroon_down(low, lookback, neutralize_first=neutralize_first, strict_lookback=strict_lookback)

    diff = up - dn
    if neutralize_first:
        diff[0] = 0.0
    return diff


# ----------------- Demo -----------------
if __name__ == "__main__":
    # Tiny demo to show shapes/values. Replace with your own OHLC.
    high = np.array([10, 11, 12, 11, 13, 13, 12, 14, 13, 13], dtype=float)
    low  = np.array([ 9,  9, 10, 10, 11, 11, 11, 12, 12, 12], dtype=float)

    lookback = 5

    up  = aroon_up(high, lookback, neutralize_first=True, strict_lookback=False)
    dn  = aroon_down(low,  lookback, neutralize_first=True, strict_lookback=False)
    diff = aroon_diff(high, low, lookback, neutralize_first=True, strict_lookback=False)

    np.set_printoptions(precision=2, suppress=True)
    print("Aroon Up   :", up)
    print("Aroon Down :", dn)
    print("Aroon Diff :", diff)
