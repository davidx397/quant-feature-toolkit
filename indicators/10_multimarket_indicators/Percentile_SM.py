#!/usr/bin/env python3
"""
Percentile Rank of a Single-Market Indicator (Masters)
------------------------------------------------------

Recreates VAR_TREND_RANK and VAR_CMMA_RANK:
- Compute the chosen single-market indicator for *each* market.
- At each bar, take the vector of indicator values across markets.
- Return the percentile of the *target market's* value within that vector,
  using Masters' exact rule:
      percentile = 100 * (# of values <= target) / (n_markets - 1)
- Finally center by subtracting 50. (No Phi transform here.)
- Leading undefined bars are set to 0.0 just like the book.

Front-bad (undefined region):
  TREND_RANK: max(lookback - 1, atr_length)
  CMMA_RANK : max(lookback, atr_length)
"""

from __future__ import annotations
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "4_quantifying_trend"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "5_deviation_from_expectation_cmma"))

from legendre_based_trend import legendre_trend_np as legendre_trend
from cmma import cmma_np as cmma


def _as_2d(a) -> np.ndarray:
    """
    Accept a list[list[float]] or 2D array shaped (n_markets, n_bars).
    Returns a float64 np.ndarray with that shape.
    """
    arr = np.asarray(a, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Expected a 2D array shaped (n_markets, n_bars).")
    return arr

def _first_pctile(x: np.ndarray) -> float:
    """
    Masters' first_pctile: percentile of x[0] w.r.t. x[1:].
    Returns 0..100 with smallest→0 and largest→100 (ties count as <=).
    """
    n = x.size
    if n < 2:
        return 50.0  # neutral fallback
    first = x[0]
    count = np.count_nonzero(x[1:] <= first)
    return 100.0 * count / (n - 1.0)

def _compute_indicator_matrix(indicator: str,
                              open_: np.ndarray, high: np.ndarray,
                              low: np.ndarray, close: np.ndarray,
                              lookback: int, atr_length: int) -> np.ndarray:
    """
    Compute chosen indicator per market → matrix (n_markets, n_bars).
    """
    n_markets, n = close.shape
    out = np.zeros_like(close, dtype=float)

    if indicator.lower() == "trend":
        # front_bad = max(lookback-1, atr_length) handled by caller
        for m in range(n_markets):
            # Masters trend is linear Legendre-based; your function matches that
            out[m] = legendre_trend(
                close[m], high[m], low[m], open_[m],
                lookback=lookback, atr_length=atr_length, order="linear"
            )
    elif indicator.lower() == "cmma":
        # front_bad = max(lookback, atr_length) handled by caller
        for m in range(n_markets):
            out[m] = cmma(
                close[m], high[m], low[m], open_[m],
                lookback=lookback, atr_length=atr_length, compress=1.0
            )
    else:
        raise ValueError("indicator must be 'trend' or 'cmma'")
    return out

def percentile_single_indicator(
    indicator: str,
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
    lookback: int, atr_length: int,
    target_market: int = 0,
) -> np.ndarray:
    """
    Cross-sectional percentile rank of a target market's indicator vs. peers.

    Parameters
    ----------
    indicator      : "trend" or "cmma"
    open_, high, low, close : arrays shaped (n_markets, n_bars)
    lookback, atr_length    : ints as in Masters
    target_market           : which market to rank (default 0 to match Masters)

    Returns
    -------
    np.ndarray length n_bars, with 0.0 for undefined region, then percentile-50.
    """
    O = _as_2d(open_)
    H = _as_2d(high)
    L = _as_2d(low)
    C = _as_2d(close)
    if not (O.shape == H.shape == L.shape == C.shape):
        raise ValueError("OHLC arrays must all have shape (n_markets, n_bars).")

    n_markets, n = C.shape
    if not (0 <= target_market < n_markets):
        raise ValueError("target_market out of range.")

    # compute per-market indicator series
    mat = _compute_indicator_matrix(indicator, O, H, L, C, lookback, atr_length)  # (M, N)

    # Arrange rows so that target market is first (to mimic first_pctile on x[0])
    # This exactly matches Masters' pattern of passing a row where the "first" item is the one ranked
    order = np.r_[target_market, np.arange(n_markets)[:target_market], np.arange(n_markets)[target_market+1:]]
    mat_reordered = mat[order]  # (M, N) with target first

    # front_bad per indicator
    front_bad = max(lookback - 1, atr_length) if indicator.lower() == "trend" else max(lookback, atr_length)

    out = np.zeros(n, dtype=float)
    # For each bar, compute percentile of first element vs the rest, then center at 0 by subtracting 50
    for t in range(front_bad, n):
        out[t] = _first_pctile(mat_reordered[:, t]) - 50.0

    return out

# ------------------------ demo ------------------------
if __name__ == "__main__":
    # Tiny synthetic example with 4 markets, 120 bars
    rng = np.random.default_rng(7)
    n_markets, n = 4, 120

    base = np.cumsum(0.02 + 0.1 * rng.standard_normal((n_markets, n)), axis=1) + 100.0
    close = np.maximum(base, 1e-6)
    high  = close * (1.0 + 0.005 + 0.002 * rng.standard_normal((n_markets, n)))
    low   = close * (1.0 - 0.005 + 0.002 * rng.standard_normal((n_markets, n)))
    open_ = close * (1.0 + 0.0005 * rng.standard_normal((n_markets, n)))

    lookback, atr_length = 20, 10

    # Percentile rank of market 0’s TREND
    trend_rank = percentile_single_indicator(
        "trend", open_, high, low, close, lookback, atr_length, target_market=0
    )
    # Percentile rank of market 0’s CMMA
    cmma_rank = percentile_single_indicator(
        "cmma", open_, high, low, close, lookback, atr_length, target_market=0
    )

    np.set_printoptions(precision=3, suppress=True)
    print("TREND_RANK (tail):", trend_rank[-10:])
    print("CMMA_RANK  (tail):", cmma_rank[-10:])
