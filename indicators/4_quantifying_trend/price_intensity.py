# price_intensity_numpy.py
import numpy as np
EPS = 1e-12

def _erf_approx(x: np.ndarray) -> np.ndarray:
    # Vectorized Abramowitz–Stegun erf approximation
    x = np.asarray(x, dtype=float)
    sign = np.sign(x)
    ax   = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    # Horner form for speed
    y = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - y * np.exp(-ax * ax))

def _normal_cdf_vec(x: np.ndarray) -> np.ndarray:
    # Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
    return 0.5 * (1.0 + _erf_approx(x / np.sqrt(2.0)))


def price_intensity_np(
    open_, high, low, close, n_to_smooth: int = 10
) -> np.ndarray:
    """
    Masters-style Price Intensity (vectorized with NumPy).

    Raw per bar: (Close - Open) / denom, where
      denom = max{ H-L, |H - prevC|, |prevC - L| }  (Wilder TR-style)
    Optional EMA smoothing with alpha = 2/(n_to_smooth+1).
    Final: 100 * Phi(0.8 * sqrt(max(1, n_to_smooth)) * value) - 50.

    Returns
    -------
    np.ndarray of shape (n,), float
    """
    o = np.asarray(open_,  dtype=float)
    h = np.asarray(high,   dtype=float)
    l = np.asarray(low,    dtype=float)
    c = np.asarray(close,  dtype=float)
    if not (len(o) == len(h) == len(l) == len(c)):
        raise ValueError("open, high, low, close must have same length")
    n = c.size

    # prev close (aligned), first is NaN then fixed below
    c_prev = np.r_[np.nan, c[:-1]]

    # denominator components (vectorized)
    d1 = h - l
    d2 = np.abs(h - c_prev)
    d3 = np.abs(c_prev - l)
    denom = np.maximum.reduce([d1, d2, d3])

    # first bar fallback (no prev close)
    denom[0] = max(h[0] - l[0], EPS)
    denom = np.where(denom < EPS, EPS, denom)

    raw = (c - o) / denom

    # Optional EMA smoothing (Wilder-style alpha by convention here)
    if n_to_smooth > 1:
        alpha = 2.0 / (n_to_smooth + 1.0)
        sm = np.empty_like(raw)
        sm[0] = raw[0]
        for i in range(1, n):
            sm[i] = alpha * raw[i] + (1.0 - alpha) * sm[i-1]
    else:
        sm = raw

    # Final compression
    scale = 0.8 * np.sqrt(float(max(1, n_to_smooth)))
    out = 100.0 * _normal_cdf_vec(scale * sm) - 50.0
    return out

# ---- quick demo ----
if __name__ == "__main__":
    o = np.array([10, 10.2, 10.1, 10.4, 10.3, 10.35, 10.5, 10.55, 10.45, 10.7])
    h = np.array([10.3, 10.4, 10.2, 10.5, 10.4, 10.55, 10.6, 10.6, 10.55, 10.8])
    l = np.array([ 9.9, 10.0, 10.0, 10.2, 10.2, 10.25, 10.4, 10.45, 10.35, 10.6])
    c = np.array([10.2, 10.1, 10.4, 10.3, 10.35, 10.5, 10.55, 10.45, 10.7, 10.75])

    pi = price_intensity_np(o, h, l, c, n_to_smooth=10)
    print(np.round(pi, 3))
