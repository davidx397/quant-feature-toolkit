#!/usr/bin/env python3
"""
Absorption Ratio & Shift (Masters) — NumPy version

- Window uses current bar: [t-lookback+1 .. t]
- Mean return per market over the window is computed via the
  single ratio trick: log(C_t / C_{t-lookback+1}) / (lookback-1)
  (identical to summing log returns).  Then we build the (demeaned)
  covariance matrix of log returns across markets and take its eigenvalues.
- Absorption Ratio = 100 * EMA( sum of top-k eigenvalues ) /
                           EMA( sum of all eigenvalues )
  with alpha = 2 / (lookback/2 + 1) as in the book.
- Shift = standardized short-vs-long mean difference of the AR series,
  computed *after* AR is formed (work backwards; see code).

Refs: VAR_ABS_RATIO / VAR_ABS_SHIFT in COMP_VAR.CPP.  # Masters
"""

from __future__ import annotations
import numpy as np

EPS = 1e-30

def _window_means(close: np.ndarray, t: int, lookback: int) -> np.ndarray:
    """
    Mean log-return per market over [t-lookback+1 .. t].
    Uses log(C_t / C_{t-LB+1}) / (LB-1) per Masters (Eq. 11.7 trick).
    """
    c0 = close[:, t]
    c1 = close[:, t - lookback + 1]
    return np.log(np.maximum(c0, EPS) / np.maximum(c1, EPS)) / (lookback - 1.0)

def _cov_window(close: np.ndarray, t: int, lookback: int, means: np.ndarray) -> np.ndarray:
    """
    Covariance of demeaned log-returns across markets over the same window.
    Diagonal gets a tiny floor (1e-60) like the C++ to avoid div-by-zero later.
    """
    M = close.shape[0]
    L = lookback - 1
    cov = np.zeros((M, M), dtype=float)
    for k in range(L):  # k = 0..L-1 corresponds to differences: t-k vs t-k-1
        r = np.log(np.maximum(close[:, t - k], EPS) / np.maximum(close[:, t - k - 1], EPS)) - means
        # outer product accumulation
        cov += np.outer(r, r)
    cov /= L
    # tiny diagonal floor (the original code uses this before a correlation branch)
    diag = np.diag_indices_from(cov)
    cov[diag] = np.maximum(cov[diag], 1e-60)
    return cov

def absorption_ratio(close: np.ndarray, lookback: int, fraction: float) -> np.ndarray:
    """
    Absorption Ratio time series.
    Args:
      close    : array shape (n_markets, n_bars)
      lookback : >= 2 (current bar included)
      fraction : fraction of components (0..1) to include in 'top-k' sum
                 (k = round(fraction * n_markets), at least 1)
    Returns:
      array length n_bars with 0.0 up to (lookback-1), then AR (%).
    """
    C = np.asarray(close, dtype=float)
    M, N = C.shape
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    k = int(round(fraction * M))
    if k < 1:
        k = 1

    out = np.zeros(N, dtype=float)
    front_bad = lookback - 1
    alpha = 2.0 / (lookback / 2.0 + 1.0)  # same smoothing as Masters

    sm_num = 0.0
    sm_den = 0.0

    for t in range(front_bad, N):
        means = _window_means(C, t, lookback)
        cov = _cov_window(C, t, lookback, means)

        # Symmetric eigendecomposition; sort descending
        evals = np.linalg.eigh(cov)[0][::-1]
        # Clip tiny negative eigenvalues that can arise numerically
        evals = np.maximum(evals, 0.0)

        top = float(evals[:k].sum())
        tot = float(evals.sum())

        if t == front_bad:
            sm_num, sm_den = top, tot
        else:
            sm_num = alpha * top + (1.0 - alpha) * sm_num
            sm_den = alpha * tot + (1.0 - alpha) * sm_den

        out[t] = 100.0 * sm_num / (sm_den + EPS)

    return out

def absorption_shift(
    close: np.ndarray,
    lookback: int,
    fraction: float,
    long_lookback: int,
    short_lookback: int,
) -> np.ndarray:
    """
    Standardized shift of Absorption Ratio (post-process), per VAR_ABS_SHIFT.
    Args:
      close, lookback, fraction : as in absorption_ratio()
      long_lookback             : L_long (>= short_lookback + 1)
      short_lookback            : L_short
    Returns:
      array length n_bars with front region zeroed (as in Masters).
    """
    if long_lookback < short_lookback + 1:
        long_lookback = short_lookback + 1

    ar = absorption_ratio(close, lookback, fraction)
    N = ar.size
    front_bad = (lookback - 1) + (long_lookback - 1)  # matches cpp back-fill

    out = ar.copy()
    # Work backwards, standardizing the short-vs-long mean difference
    for t in range(N - 1, front_bad - 1, -1):
        # short stats
        s_vals = out[t - short_lookback + 1 : t + 1]
        # long stats (same endpoint)
        L_vals = out[t - long_lookback + 1 : t + 1]

        s_mean = float(s_vals.mean())
        L_mean = float(L_vals.mean())
        L_var  = float((L_vals * L_vals).mean() - L_mean * L_mean)  # same (slightly biased) formula

        out[t] = 0.0 if L_var <= 0.0 else (s_mean - L_mean) / np.sqrt(L_var)

    # Zero the leading region as done in the C++ (work backwards then pad)
    out[:front_bad] = 0.0
    return out

# ---------------- demo ----------------
if __name__ == "__main__":
    rng = np.random.default_rng(7)
    M, N = 8, 400
    # Synthetic lognormal-ish prices with mild cross-correlation
    shocks = rng.standard_normal((M, N)) * 0.8 + rng.standard_normal((1, N)) * 0.2
    close = np.exp(np.cumsum(shocks * 0.01, axis=1)) * (100 + 5 * rng.random((M, 1)))

    lookback = 60
    fraction = 0.2   # top 20% eigenvalues
    long_L  = 40
    short_L = 10

    ar = absorption_ratio(close, lookback, fraction)
    sh = absorption_shift(close, lookback, fraction, long_L, short_L)

    np.set_printoptions(precision=3, suppress=True)
    print("Absorption Ratio (tail):", ar[-10:])
    print("Absorption Shift (tail):", sh[-10:])
