# PVR_CVR_numpy.py
# NumPy implementation of Price Variance Ratio (PVR) and Change Variance Ratio (CVR)
# per Timothy Masters. Outputs are 100*F_CDF(...) - 50, so ~[-50, +50] with 0 ≈ neutral.

from __future__ import annotations
import math
from typing import Iterable
import numpy as np

EPS = 1e-15

# --------- Special functions: F CDF via regularized incomplete beta ---------

def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

def _betacf(a: float, b: float, x: float, max_iter: int = 200, tol: float = 1e-12) -> float:
    # Continued fraction for incomplete beta (Numerical Recipes, Lentz’s method)
    am = bm = 1.0
    az = 1.0
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    bz = 1.0 - qab * x / qap
    if abs(bz) < 1e-30:
        bz = 1e-30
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
        if abs(bpp) < 1e-30:
            bpp = 1e-30
        am, bm = az / bpp, bz / bpp
        az = app / bpp
        bz = 1.0
        if abs(az - aold) < tol * abs(az):
            return az
        aold = az
    return az

def _incbeta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = _log_beta(a, b)
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
        return front * _betacf(a, b, x)
    else:
        front = math.exp(b * math.log(1.0 - x) + a * math.log(x) - lbeta) / b
        return 1.0 - front * _betacf(b, a, 1.0 - x)

def f_cdf_scalar(d1: float, d2: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    z = (d1 * x) / (d1 * x + d2)
    return _incbeta(d1 / 2.0, d2 / 2.0, z)

def f_cdf(d1: float, d2: float, x: np.ndarray) -> np.ndarray:
    vec = np.vectorize(lambda t: f_cdf_scalar(d1, d2, float(t)))
    return vec(x)

# --------- Rolling variance helpers (population variance: divide by N) ---------

def _rolling_var(arr: np.ndarray, win: int) -> np.ndarray:
    """Population variance of arr over trailing window `win` at each index.
    For i < win-1 the value is NaN (not enough history).
    """
    arr = np.asarray(arr, dtype=float)
    n = arr.size
    if win < 1 or win > n:
        raise ValueError("window length must be in [1, len(arr)]")

    csum = np.cumsum(arr)
    csum2 = np.cumsum(arr * arr)

    # sums over windows ending at i
    s = csum[win-1:] - np.concatenate(([0.0], csum[:-win]))
    s2 = csum2[win-1:] - np.concatenate(([0.0], csum2[:-win]))

    mean = s / win
    var = (s2 / win) - mean * mean  # population variance

    out = np.full(n, np.nan)
    out[win-1:] = var
    return out

# --------- Indicators ---------

def pvr(close: Iterable[float], short_length: int, mult: int) -> np.ndarray:
    """
    PVR: ratio of log-price variances (short / long), mapped by F_CDF(2, 2*mult, mult*ratio).
    front_bad = long_length - 1 (set to 0.0).
    """
    c = np.asarray(close, dtype=float)
    if c.ndim != 1:
        raise ValueError("close must be 1-D")
    if short_length < 1 or mult < 1:
        raise ValueError("short_length and mult must be >= 1")

    long_length = short_length * int(mult)
    if long_length > len(c):
        raise ValueError("window lengths exceed series length")

    logp = np.log(c)
    v_short = _rolling_var(logp, short_length)
    v_long  = _rolling_var(logp, long_length)
    ratio = v_short / (v_long + EPS)

    # Only valid from index long_length-1
    out = np.zeros_like(c)
    x = np.clip(mult * ratio, 0.0, 1e12)
    y = f_cdf(2.0, 2.0 * mult, x)
    out[long_length-1:] = 100.0 * y[long_length-1:] - 50.0
    return out

def cvr(close: Iterable[float], short_length: int, mult: int) -> np.ndarray:
    """
    CVR: ratio of log-return variances (short / long), mapped by F_CDF(4, 4*mult, ratio).
    front_bad = long_length (set to 0.0) because returns need one extra prior bar.
    """
    c = np.asarray(close, dtype=float)
    if c.ndim != 1:
        raise ValueError("close must be 1-D")
    if short_length < 1 or mult < 1:
        raise ValueError("short_length and mult must be >= 1")

    long_length = short_length * int(mult)
    if long_length > len(c) - 1:
        raise ValueError("series too short for CVR windows")

    r = np.diff(np.log(c))  # length n-1, aligned to bars 1..n-1
    v_short_r = _rolling_var(r, short_length)   # valid from index short_length-1 in r
    v_long_r  = _rolling_var(r, long_length)    # valid from index long_length-1 in r

    # Align back to bar indices (shift by 1 because r[k] belongs to bar k+1)
    n = c.size
    v_short = np.full(n, np.nan)
    v_long  = np.full(n, np.nan)
    v_short[short_length:] = v_short_r[short_length-1:]
    v_long[long_length:]   = v_long_r[long_length-1:]

    ratio = v_short / (v_long + EPS)

    out = np.zeros(n)
    x = np.clip(ratio, 0.0, 1e12)
    y = f_cdf(4.0, 4.0 * mult, x)
    out[long_length:] = 100.0 * y[long_length:] - 50.0
    return out

# --------- quick demo ---------
if __name__ == "__main__":
    closes = np.array([100, 101, 102, 103, 104, 103, 104, 105, 106, 105, 106, 107, 108, 109, 110], float)
    s, m = 5, 3
    print("PVR:", np.round(pvr(closes, s, m), 2))
    print("CVR:", np.round(cvr(closes, s, m), 2))
