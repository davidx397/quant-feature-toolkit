#!/usr/bin/env python3
"""
Purify (Masters) — standardized residual of `predicted` after removing structure explained by `predictor`.

Exact translation of the C++ Purify::compute() design:
- Build predictors from the *predictor* series:
    • Trend      : dot(log(predictor), Legendre-1) over a window (trend_length)
    • Accel      : dot(log(predictor), Legendre-2) over a window (accel_length)
    • Volatility : mean(|log(p_t / p_{t-1})|) over a window (vol_length-1 diffs)
  (Any of the three may be disabled by setting its length to 0.)

- Response (b):
    • log(predicted) if use_log_pred is True
    • predicted     otherwise

- Fit linear model by least squares (SVD-backed in np.linalg.lstsq).
- Compute RMS error over the lookback training rows.
- Return the standardized residual for the *current* bar:
      (actual - predicted) / (RMS_error + 1e-6)

This mirrors Purify::compute() in the provided source.  (Masters, “Purify” class). 
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable, Tuple, List
import numpy as np

EPS = 1e-30  # tiny to avoid log(0)

def _legendre_2(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Discrete 'Legendre-like' first (linear) and second (quadratic) vectors, length n,
    normalized to unit length and centered (for the quadratic).
    Matches the style used throughout Masters' code.
    """
    if n < 2:
        raise ValueError("n must be >= 2")

    # c1: linear ramp mapped to [-1, 1], then normalized
    c1 = np.array([2.0 * i / (n - 1.0) - 1.0 for i in range(n)], dtype=float)
    c1 /= math.sqrt(np.dot(c1, c1))

    # c2: square of c1, then center and normalize
    c2 = c1 * c1
    c2 -= c2.mean()
    norm = math.sqrt(np.dot(c2, c2))
    if norm == 0.0:
        norm = 1.0
    c2 /= norm

    return c1, c2

@dataclass
class PurifyConfig:
    lookback: int            # number of training rows (bars) used per t
    trend_length: int = 0    # >0 to include trend predictor
    accel_length: int = 0    # >0 to include acceleration predictor
    vol_length: int = 0      # >0 to include volatility predictor (uses vol_length-1 diffs)
    use_log_pred: bool = True

class Purifier:
    """
    Stateful helper that precomputes Legendre vectors at construction
    (same pattern as Masters’ class, which stores Legendre1/2 sized to `lookback`,
    then uses only the first L entries for inner windows of length L).
    """
    def __init__(self, cfg: PurifyConfig):
        if cfg.lookback < 2:
            raise ValueError("lookback must be >= 2")
        self.cfg = cfg
        # Legendre arrays are built at size = lookback (like the C++ ctor).
        self.leg1, self.leg2 = _legendre_2(cfg.lookback)

    def _trend_feat(self, predictor: np.ndarray, end_idx: int, length: int) -> float:
        """Trend feature: dot(log(predictor window), leg1[:length])."""
        start = end_idx - length + 1
        x = np.log(np.maximum(predictor[start:end_idx+1], EPS))
        # Use the first `length` entries of the precomputed vector (matches C++)
        return float(np.dot(self.leg1[:length], x))

    def _accel_feat(self, predictor: np.ndarray, end_idx: int, length: int) -> float:
        """Acceleration feature: dot(log(predictor window), leg2[:length])."""
        start = end_idx - length + 1
        x = np.log(np.maximum(predictor[start:end_idx+1], EPS))
        return float(np.dot(self.leg2[:length], x))

    def _vol_feat(self, predictor: np.ndarray, end_idx: int, length: int) -> float:
        """
        Volatility feature: mean over window of |log(p_t / p_{t-1})|.
        The C++ sums over (length-1) differences and then divides by (length-1).
        """
        if length <= 1:
            return 0.0
        start = end_idx - length + 1
        w = predictor[start:end_idx+1]
        r = np.abs(np.log(np.maximum(w[1:], EPS) / np.maximum(w[:-1], EPS)))
        return float(r.mean())

    def _design_row(self, predictor: np.ndarray, end_idx: int) -> List[float]:
        """Build one row of the design matrix at a specific end index."""
        feats: List[float] = []
        if self.cfg.trend_length > 0:
            feats.append(self._trend_feat(predictor, end_idx, self.cfg.trend_length))
        if self.cfg.accel_length > 0:
            feats.append(self._accel_feat(predictor, end_idx, self.cfg.accel_length))
        if self.cfg.vol_length > 0:
            feats.append(self._vol_feat(predictor, end_idx, self.cfg.vol_length))
        feats.append(1.0)  # constant
        return feats

    def _response_val(self, predicted: np.ndarray, idx: int) -> float:
        """b = log(pred) or raw pred at a given index, per use_log_pred."""
        if self.cfg.use_log_pred:
            return float(np.log(max(predicted[idx], EPS)))
        return float(predicted[idx])

    def compute_at(self, predicted: np.ndarray, predictor: np.ndarray, t: int) -> float:
        """
        Compute standardized residual at bar t, using `lookback` training rows:
          rows correspond to end_idx = t, t-1, ..., t-(lookback-1)
        and then return the standardized current residual (row for end_idx=t).
        """
        L = self.cfg.lookback
        # Build design matrix A (L x (npred+1)) and response b (L,)
        A = np.empty((L, (self.cfg.trend_length > 0) + (self.cfg.accel_length > 0) + (self.cfg.vol_length > 0) + 1), float)
        b = np.empty(L, float)

        # Fill from current pointer and move backward (matches C++ “current case first”)
        for icase in range(L):
            end_idx = t - icase
            A[icase, :] = self._design_row(predictor, end_idx)
            b[icase] = self._response_val(predicted, end_idx)

        # Solve A * coef ~= b (SVD-backed)
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)

        # RMS error over the training rows
        resid = b - A @ coef
        mse = float(np.sqrt(np.mean(resid * resid)))

        # Standardized residual for the *current* bar (icase == 0 → row 0)
        pred_now = float(np.dot(A[0, :], coef))
        diff_now = b[0] - pred_now
        return float(diff_now / (mse + 1e-6))

def purify_series(
    predicted: Iterable[float],
    predictor: Iterable[float],
    lookback: int,
    trend_length: int = 0,
    accel_length: int = 0,
    vol_length: int = 0,
    use_log_pred: bool = True,
) -> np.ndarray:
    """
    Vectorized convenience wrapper: compute the Purify standardized residual for each bar.

    Undefined front region is filled with 0.0 (Masters’ neutral style). We require enough
    history to support both the outer lookback rows and the inner predictor windows.
    A conservative front_bad that matches the C++ memory access pattern is:

        front_bad = lookback + max(trend_length, accel_length, vol_length) - 2

    Parameters
    ----------
    predicted, predictor : iterables of floats (same length)
    lookback             : training rows per bar (>= 2)
    trend_length         : inner window for trend predictor (0 to disable)
    accel_length         : inner window for accel predictor (0 to disable)
    vol_length           : inner window for volatility predictor (0 to disable)
    use_log_pred         : if True, regress log(predicted) (like the C++ flag)

    Returns
    -------
    np.ndarray of standardized residuals (length n), leading neutral region = 0.0
    """
    pred = np.asarray(list(predicted), dtype=float)
    pred = np.where(pred > 0, pred, EPS)  # protect log when enabled
    prd  = np.asarray(list(predictor), dtype=float)
    n = pred.size
    if prd.size != n:
        raise ValueError("predicted and predictor must have the same length")
    if lookback < 2:
        raise ValueError("lookback must be >= 2")

    max_inner = max(trend_length, accel_length, vol_length, 1)
    front_bad = lookback + max_inner - 2
    front_bad = min(front_bad, n)

    out = np.zeros(n, dtype=float)
    cfg = PurifyConfig(
        lookback=lookback,
        trend_length=trend_length,
        accel_length=accel_length,
        vol_length=vol_length,
        use_log_pred=use_log_pred,
    )
    engine = Purifier(cfg)

    # Start once we have enough history for *every* row + inner windows
    for t in range(front_bad, n):
        out[t] = engine.compute_at(pred, prd, t)

    return out

# ------------------------- demo -------------------------
if __name__ == "__main__":
    # Tiny smoke test (replace with real data)
    rng = np.random.default_rng(7)
    n = 120
    # Predictor series (e.g., market index level)
    predictor = np.cumsum(0.02 + 0.1 * rng.standard_normal(n)) + 100.0
    predictor = np.maximum(predictor, 1e-3)
    # Predicted series (e.g., some indicator influenced by predictor)
    predicted = np.exp(0.01 * np.arange(n) / n) * (1.0 + 0.1 * np.sin(np.linspace(0, 6, n))) * 50.0

    vals = purify_series(
        predicted=predicted,
        predictor=predictor,
        lookback=30,
        trend_length=15,
        accel_length=10,
        vol_length=12,
        use_log_pred=True,
    )

    # Show last few standardized residuals
    print("Purify (tail):", np.round(vals[-8:], 4))
