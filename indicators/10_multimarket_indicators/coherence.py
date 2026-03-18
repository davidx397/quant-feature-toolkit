#!/usr/bin/env python3
"""
Coherence & Delta-Coherence (Masters) — NumPy version

- Window: [t - lookback + 1 .. t]  (current bar INCLUDED)
- For each t:
   1) Compute log returns for each market within the window (lookback-1 returns).
   2) Subtract per-market mean return (within the window).
   3) Cov = (X @ X.T) / (lookback - 1)
   4) Corr = Cov / (sqrt(Cov_ii) * sqrt(Cov_jj)); set diag = 1.
   5) Eigendecompose Corr (symmetric): eigh → sort evals DESC.
   6) factor = 0.5 * (M - 1)
      value = Σ_i ((factor - i) / factor) * evals[i]
      sum   = Σ_i evals[i]
      out   = 200 * (value / sum - 0.5)

- Delta-Coherence: out[t] -= out[t - long_lookback], with front_bad shifted accordingly.

Reference: COMP_VAR.CPP VAR_COHERENCE / VAR_DELTA_COHERENCE.
"""

from __future__ import annotations
import numpy as np

EPS = 1e-60

def _as_2d(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 2:
        raise ValueError("Expected a 2D array shaped (n_markets, n_bars).")
    return a

def coherence(close, lookback: int) -> np.ndarray:
    """
    Parameters
    ----------
    close    : array-like, shape (M, N) of prices (positive)
    lookback : int >= 2

    Returns
    -------
    np.ndarray length N, leading zeros for front_bad = lookback - 1.
    """
    C = _as_2d(close)
    M, N = C.shape
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    if M < 2:
        raise ValueError("Need at least 2 markets")

    out = np.zeros(N, dtype=float)
    front_bad = lookback - 1

    for t in range(front_bad, N):
        # returns window: (M, lookback-1)
        R = np.log(np.maximum(C[:, t - (lookback - 1):t + 1], EPS))
        R = R[:, 1:] - R[:, :-1]

        # demean by market (window mean)
        R = R - R.mean(axis=1, keepdims=True)

        # covariance (M x M)
        Cov = (R @ R.T) / (lookback - 1)

        # correlation
        std = np.sqrt(np.clip(np.diag(Cov), EPS, None))
        Corr = Cov / (std[:, None] * std[None, :])
        np.fill_diagonal(Corr, 1.0)

        # eigenvalues (symmetric → eigh), sort DESC
        evals = np.linalg.eigh(Corr)[0][::-1]

        factor = 0.5 * (M - 1)
        total  = float(evals.sum())
        weighted = 0.0
        for i in range(M):
            weighted += (factor - i) * evals[i] / factor

        out[t] = 200.0 * (weighted / (total + EPS) - 0.5)

    # leading undefined = 0 (Masters' neutral)
    out[:front_bad] = 0.0
    return out

def delta_coherence(close, lookback: int, long_lookback: int) -> np.ndarray:
    """
    Delta-Coherence: coherence(t) - coherence(t - long_lookback)
    """
    base = coherence(close, lookback)
    out = base.copy()
    front_bad = (lookback - 1) + long_lookback
    for t in range(front_bad, len(out)):
        out[t] = base[t] - base[t - long_lookback]
    out[:front_bad] = 0.0
    return out

# ------------------ demo ------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    M, N = 6, 300
    # toy prices: random walk with mild common component
    common = np.cumsum(0.002 + 0.01 * rng.standard_normal(N))
    close = []
    for m in range(M):
        idio = np.cumsum(0.01 * rng.standard_normal(N))
        series = 100.0 * np.exp(common + 0.4 * idio / (1 + m))
        close.append(series)
    close = np.vstack(close)

    lookback = 50
    coh = coherence(close, lookback)
    dcoh = delta_coherence(close, lookback, long_lookback=20)

    np.set_printoptions(precision=3, suppress=True)
    print("Coherence (tail):      ", coh[-10:])
    print("Delta-Coherence (tail):", dcoh[-10:])
