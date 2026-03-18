#!/usr/bin/env python3
# trend_cmma_diff.py
# Masters — Indicator Differences for pairs trading (TrendDiff, CMMADiff)

from __future__ import annotations
import math
import numpy as np

EPS = 1e-60

# ---------------- helpers ----------------
def _normal_cdf(x):
    x = np.asarray(x, float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

def _atr_log(icase: int, length: int, o, h, l, c) -> float:
    """ATR on LOG 'true range'; window includes current bar."""
    if length == 0:
        return math.log(max(h[icase] / max(l[icase], EPS), EPS))
    s = 0.0
    for i in range(icase - length + 1, icase + 1):
        tr = h[i] / max(l[i], EPS)
        tr = max(tr, h[i] / max(c[i-1], EPS))
        tr = max(tr, c[i-1] / max(l[i], EPS))
        s += math.log(tr)
    return s / float(length)

# --------- base indicators (same math as TREND_CMMA.CPP) ---------
def _trend(close, high, low, open_, lookback: int, atr_length: int) -> np.ndarray:
    n = len(close)
    out = np.zeros(n, float)
    front_bad = max(lookback - 1, atr_length)
    if n <= front_bad:  # nothing to do
        return out

    # first-order Legendre coefficients (length = lookback)
    w = np.array([2.0 * i / (lookback - 1.0) - 1.0 for i in range(lookback)], float)
    w /= math.sqrt((w * w).sum())

    logc = np.log(np.maximum(close, EPS))

    for icase in range(front_bad, n):
        start = icase - lookback + 1
        seg   = logc[start:icase+1]
        dot   = float((seg * w).sum())       # regression coefficient
        mean  = float(seg.mean())

        # denom: ATR(log) * k (k = lookback-1, except 2 when lookback==2)
        k = (lookback - 1) if lookback != 2 else 2
        denom = _atr_log(icase, atr_length, open_, high, low, close) * k

        val = (dot * 2.0) / (denom + EPS)    # fitted change / ATR path

        # R^2 degradation
        y_off = seg - mean
        pred_off = w * dot
        rsq = 1.0 - float(((y_off - pred_off) ** 2).mean() / (y_off.var() + EPS))
        if rsq < 0.0:
            rsq = 0.0
        val *= rsq

        out[icase] = 100.0 * _normal_cdf(val) - 50.0
    # leading neutral region already 0.0
    return out

def _cmma(close, high, low, open_, lookback: int, atr_length: int) -> np.ndarray:
    n = len(close)
    out = np.zeros(n, float)
    front_bad = max(lookback, atr_length)
    if n <= front_bad:
        return out

    logc = np.log(np.maximum(close, EPS))

    # rolling mean of log close over window that EXCLUDES current bar
    # for clarity, compute directly
    for icase in range(front_bad, n):
        ma_log = float(logc[icase - lookback: icase].mean())
        denom  = _atr_log(icase, atr_length, open_, high, low, close)
        if denom > 0.0:
            denom *= math.sqrt(lookback + 1.0)
            z = (logc[icase] - ma_log) / (denom + EPS)
            out[icase] = 100.0 * _normal_cdf(z) - 50.0
        else:
            out[icase] = 0.0
    return out

# ---------------- pairs “difference” indicators ----------------
def trend_diff(
    open1, high1, low1, close1,
    open2, high2, low2, close2,
    lookback: int, atr_length: int) -> np.ndarray:
    """Trend difference = Trend(market1) - Trend(market2). No extra transform."""
    t1 = _trend(close1, high1, low1, open1, lookback, atr_length)
    t2 = _trend(close2, high2, low2, open2, lookback, atr_length)
    n = len(t1)
    front_bad = max(lookback - 1, atr_length)  # per TREND code
    out = np.zeros(n, float)
    out[front_bad:] = t1[front_bad:] - t2[front_bad:]
    return out

def cmma_diff(
    open1, high1, low1, close1,
    open2, high2, low2, close2,
    lookback: int, atr_length: int) -> np.ndarray:
    """CMMA difference = CMMA(market1) - CMMA(market2). No extra transform."""
    c1 = _cmma(close1, high1, low1, open1, lookback, atr_length)
    c2 = _cmma(close2, high2, low2, open2, lookback, atr_length)
    n = len(c1)
    front_bad = max(lookback, atr_length)      # per CMMA code
    out = np.zeros(n, float)
    out[front_bad:] = c1[front_bad:] - c2[front_bad:]
    return out

# ---------------- demo ----------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 300
    # two synthetic markets that move together but not perfectly
    base = np.cumsum(0.02 + 0.4 * rng.standard_normal(n)) + 100
    mkt1 = base + 0.8 * rng.standard_normal(n)
    mkt2 = base + 0.8 * rng.standard_normal(n) + 2.0  # slight offset

    # OHLC from closes (toy)
    def ohlc_from_close(c):
        c = np.asarray(c, float)
        h = c * (1.0 + 0.003 + 0.002 * rng.random(c.size))
        l = c * (1.0 - 0.003 - 0.002 * rng.random(c.size))
        o = np.r_[c[0], c[:-1]]
        return o, h, l, c

    o1, h1, l1, c1 = ohlc_from_close(mkt1)
    o2, h2, l2, c2 = ohlc_from_close(mkt2)

    lookback, atr_len = 20, 10
    td = trend_diff(o1, h1, l1, c1, o2, h2, l2, c2, lookback, atr_len)
    cd = cmma_diff(o1, h1, l1, c1, o2, h2, l2, c2, lookback, atr_len)

    print("TrendDiff (last 8):", [round(float(x), 4) for x in td[-8:]])
    print("CMMADiff  (last 8):", [round(float(x), 4) for x in cd[-8:]])
