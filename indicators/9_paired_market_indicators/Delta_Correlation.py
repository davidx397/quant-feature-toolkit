#!/usr/bin/env python3
"""
Delta Correlation (Masters — Paired-Market Indicators)

- Rolling Spearman rho between two markets (close2 vs close1) over `lookback`.
- Scale to book units: 50 * rho  (range ~[-50, +50]).
- Delta version subtracts the value from `delta_len` bars ago.
- Early/undefined region is filled with 0.0, matching the book’s “neutral”.

This is a direct Python port of the VAR_(DELTA)CORRELATION block in COMP_VAR.CPP.
"""

from __future__ import annotations
import numpy as np

def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """
    Average ranks for ties (1-based), like the C code does via sorting + tie blocks.
    Returns float ranks of shape (n,).
    """
    x = np.asarray(x)
    n = x.size
    order = np.argsort(x, kind="mergesort")  # stable
    sorted_x = x[order]

    ranks_sorted = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        # find the tie block [i, j)
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # average rank for the block; ranks are 1-based
        avg_rank = 0.5 * (i + (j - 1)) + 1.0
        ranks_sorted[i:j] = avg_rank
        i = j

    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted
    return ranks

def _spearman_window(x: np.ndarray, y: np.ndarray) -> float:
    """
    Spearman rho on one window: Pearson on average ranks (with tie averaging).
    Returns value in [-1, 1].
    """
    rx = _rankdata_avg(x)
    ry = _rankdata_avg(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom <= 0.0:
        return 0.0
    return float((rx * ry).sum() / denom)

def spearman_corr_series(close1, close2, lookback: int) -> np.ndarray:
    """
    Rolling Spearman correlation, scaled as 50*rho, neutral 0.0 up front.

    Parameters
    ----------
    close1, close2 : array-like (same length), chronological order
    lookback       : int >= 2

    Returns
    -------
    np.ndarray of length n with 0.0 for the first (lookback-1) bars.
    """
    c1 = np.asarray(close1, dtype=float)
    c2 = np.asarray(close2, dtype=float)
    if c1.shape != c2.shape:
        raise ValueError("close1 and close2 must have the same length")
    if lookback < 2:
        lookback = 2

    n = c1.size
    out = np.zeros(n, dtype=float)
    front_bad = min(lookback - 1, n)

    # Compute indicator for all remaining bars (mirrors the C code)
    for i in range(front_bad, n):
        s = i - lookback + 1
        # NOTE: Masters uses xptr=close2, yptr=close1
        rho = _spearman_window(c2[s:i+1], c1[s:i+1])
        out[i] = 50.0 * rho

    # leading region already 0.0
    return out

def delta_correlation(close1, close2, lookback: int, delta_len: int) -> np.ndarray:
    """
    Delta of the rolling Spearman (50*rho): out[t] = rho50[t] - rho50[t - delta_len].
    Early region set to 0.0 per the book.

    Parameters
    ----------
    close1, close2 : array-like (same length)
    lookback       : int >= 2
    delta_len      : int >= 1
    """
    base = spearman_corr_series(close1, close2, lookback)
    n = base.size
    if delta_len < 1:
        delta_len = 1

    out = np.zeros_like(base)
    front_bad = (lookback - 1) + delta_len
    front_bad = min(front_bad, n)

    for i in range(front_bad, n):
        out[i] = base[i] - base[i - delta_len]

    # ensure the newly undefined block is 0.0 (like the C code)
    # (the zeros are already there, so nothing else to do)
    return out

# -------------------------- demo --------------------------
if __name__ == "__main__":
    # Toy example: two related series with small drift and noise
    rng = np.random.default_rng(123)
    n = 80
    a = np.cumsum(0.05 + 0.2 * rng.standard_normal(n)) + 100.0
    b = a * 0.7 + np.cumsum(0.05 + 0.3 * rng.standard_normal(n)) + 50.0

    lookback = 10
    delta_len = 5

    rho50 = spearman_corr_series(a, b, lookback)
    dcor  = delta_correlation(a, b, lookback, delta_len)

    # Print compact tails with clean formatting
    print("Spearman (50*rho) tail:", [round(float(x), 3) for x in rho50[-10:]])
    print("Delta Corr tail       :", [round(float(x), 3) for x in dcor[-10:]])
