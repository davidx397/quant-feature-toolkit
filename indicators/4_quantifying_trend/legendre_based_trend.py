# legendre_trend_numpy.py
import numpy as np
from math import erf, sqrt

def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def legendre_3_np(n: int):
    """First three normalized, near-orthogonal Legendre-like vectors as numpy arrays."""
    t = np.linspace(-1.0, 1.0, n)                 # c1 before norm
    c1 = t / np.linalg.norm(t)

    c2 = t**2
    c2 -= c2.mean()
    c2 /= np.linalg.norm(c2)

    c3 = t**3
    c3 -= c3.mean()
    c3 /= np.linalg.norm(c3)
    # remove projection on c1 for better orthogonality
    c3 = c3 - np.dot(c3, c1) * c1
    c3 /= np.linalg.norm(c3)
    return c1, c2, c3

def _atr_log_window(icase: int, length: int, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> float:
    """Average True Range in log-space over [icase-length+1 .. icase]."""
    start = icase - length + 1
    # windowed arrays
    hw = h[start:icase+1]
    lw = l[start:icase+1]
    cprev = c[start-1:icase]  # aligned so len==length
    # three ratio candidates each bar
    term1 = hw / lw
    term2 = hw / cprev
    term3 = cprev / lw
    term = np.maximum.reduce([term1, term2, term3])
    return float(np.log(term).sum() / length)

def legendre_trend_np(close, high, low, open_, lookback: int, atr_length: int, order: str = "linear"):
    """
    NumPy implementation of Masters' Legendre-based trend.
    Returns a numpy array scaled to ~[-50, 50] via 100*Phi(x)-50.
    """
    c = np.asarray(close, float)
    h = np.asarray(high,  float)
    l = np.asarray(low,   float)
    o = np.asarray(open_, float)
    n = len(c)
    if not (len(h)==len(l)==len(o)==n):
        raise ValueError("OHLC lengths must match")
    if lookback < 2 or atr_length < 1:
        raise ValueError("lookback>=2 and atr_length>=1 required")

    out = np.zeros(n, float)
    front_bad = max(lookback - 1, atr_length)

    c1, c2, c3 = legendre_3_np(lookback)
    if   order == "linear":    coef = c1
    elif order == "quadratic": coef = c2
    elif order == "cubic":     coef = c3
    else: raise ValueError("order must be 'linear', 'quadratic', or 'cubic'")

    for icase in range(front_bad, n):
        start = icase - lookback + 1
        logs = np.log(c[start:icase+1])           # length = lookback
        mean_log = logs.mean()

        # regression “coefficient” (dot with Legendre basis)
        dot_prod = float(np.dot(logs, coef))
        raw_change = 2.0 * dot_prod               # domain [-1,1] → ΔX=2

        kfac = (2 if lookback == 2 else (lookback - 1))
        denom = _atr_log_window(icase, atr_length, h, l, c) * kfac
        val = raw_change / (denom + 1e-60)

        # R^2 degradation
        y0   = logs - mean_log                    # centered true y
        yhat = dot_prod * coef                    # centered prediction
        yss  = float(np.dot(y0, y0))
        sse  = float(np.dot(y0 - yhat, y0 - yhat))
        rsq  = 1.0 - sse / (yss + 1e-60)
        val *= rsq

        out[icase] = 100.0 * normal_cdf(val) - 50.0

    out[:front_bad] = 0.0
    return out

# quick checker
if __name__ == "__main__":
    c = np.array([100,101,102,101,103,104,106,105,107,110], float)
    h = c*1.01; l = c*0.99; o = c.copy()
    for od in ("linear","quadratic","cubic"):
        print(od, legendre_trend_np(c,h,l,o,lookback=5,atr_length=5,order=od))
