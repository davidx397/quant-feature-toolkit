#!/usr/bin/env python3
"""
PVR & CVR (Masters, pp. 172–173) — NumPy version, self-contained

- PVR  = ratio of log(price) variances (short / long)
- CVR  = ratio of log-return variances (short / long)
- Output is transformed with F CDF (per Masters’ code) and centered to ~[-50,50].

Transforms (exactly as on the page):
    if CVR:  out = 100 * F_CDF( 4, 4*mult, ratio ) - 50
    if PVR:  out = 100 * F_CDF( 2, 2*mult, mult*ratio ) - 50

No external deps beyond NumPy. Includes a robust, pure-Python F CDF via
regularized incomplete beta using a continued-fraction (Lentz/Numerical Recipes).
"""

from __future__ import annotations
import math
from typing import Tuple
import numpy as np

EPS = 1e-60

# ---------- Regularized incomplete beta (pure Python) ----------
def _betacf(a: float, b: float, x: float, max_iter: int = 200, tol: float = 3e-14) -> float:
    am, bm = 1.0, 1.0
    az = 1.0
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    aold = 0.0

    for m in range(1, max_iter + 1):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        aold = az
        am, bm = ap / bpp, bp / bpp
        az, bz = app / bpp, 1.0
        if abs(az - aold) < tol * abs(az):
            return az
    return az

def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    else:
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def f_cdf(ndf1: int, ndf2: int, F: float) -> float:
    if F <= 0.0:
        return 0.0
    x = ndf2 / (ndf2 + ndf1 * F)
    prob = 1.0 - _betainc_reg(0.5 * ndf2, 0.5 * ndf1, x)
    return 0.0 if prob < 0.0 else (1.0 if prob > 1.0 else prob)

# ---------- Core helpers ----------
def _rolling_sums(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    s1 = np.concatenate(([0.0], np.cumsum(x)))
    s2 = np.concatenate(([0.0], np.cumsum(x * x)))
    return s1, s2

def _window_var(prefix: Tuple[np.ndarray, np.ndarray], start: int, end_inclusive: int) -> float:
    s1, s2 = prefix
    L = end_inclusive - start + 1
    sum_x = s1[end_inclusive + 1] - s1[start]
    sum_x2 = s2[end_inclusive + 1] - s2[start]
    mean = sum_x / L
    return max(sum_x2 / L - mean * mean, 0.0)

def _variance_ratio_series(
    close: np.ndarray,
    short_length: int,
    mult: int,
    use_change: bool,
) -> np.ndarray:
    n = close.size
    long_length = short_length * mult
    out = np.zeros(n, dtype=float)

    if use_change:
        # CVR: variance of log returns
        logp = np.log(np.maximum(close, EPS))
        r = np.empty_like(logp)
        r[0] = np.nan
        r[1:] = logp[1:] - logp[:-1]
        pre = _rolling_sums(np.nan_to_num(r))
        front_bad = long_length
        for i in range(front_bad, n):
            start_L = i - long_length + 1
            start_S = i - short_length + 1
            denom = _window_var(pre, start_L, i)
            numer = _window_var(pre, start_S, i)
            out[i] = (numer / denom) if denom > 0.0 else 1.0
    else:
        # PVR: variance of log prices
        x = np.log(np.maximum(close, EPS))
        pre = _rolling_sums(x)
        front_bad = long_length - 1
        for i in range(front_bad, n):
            start_L = i - long_length + 1
            start_S = i - short_length + 1
            denom = _window_var(pre, start_L, i)
            numer = _window_var(pre, start_S, i)
            out[i] = (numer / denom) if denom > 0.0 else 1.0

    out[:front_bad] = 0.0
    return out

def pvr(close, short_length: int, mult: int = 2) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    ratio = _variance_ratio_series(c, short_length, mult, use_change=False)
    out = np.zeros_like(ratio)
    for i, r in enumerate(ratio):
        out[i] = 100.0 * f_cdf(2, 2 * mult, mult * r) - 50.0 if r > 0 else 0.0
    return out

def cvr(close, short_length: int, mult: int = 2) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    ratio = _variance_ratio_series(c, short_length, mult, use_change=True)
    out = np.zeros_like(ratio)
    for i, r in enumerate(ratio):
        out[i] = 100.0 * f_cdf(4, 4 * mult, r) - 50.0 if r > 0 else 0.0
    return out

# ---------- Pretty print helper (list style, 4dp, fix -0.0) ----------
def as_rounded_list(arr, ndigits: int = 4):
    arr = np.asarray(arr, dtype=float).ravel()
    out = []
    for x in arr:
        y = round(float(x), ndigits)
        out.append(0.0 if abs(y) < 1e-12 else y)
    return out

# ---------- Demo ----------
if __name__ == "__main__":
    close = np.array(
        [100, 101, 102, 101, 103, 104, 103, 105, 106, 104, 107, 108, 109, 108, 110],
        dtype=float,
    )
    short = 5
    mult = 2

    pvr_vals = pvr(close, short, mult)
    cvr_vals = cvr(close, short, mult)

    print("PVR:", as_rounded_list(pvr_vals))
    print("CVR:", as_rounded_list(cvr_vals))
