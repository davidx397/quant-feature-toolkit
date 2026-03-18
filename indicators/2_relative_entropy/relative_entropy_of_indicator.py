"""
Relative Entropy of an Indicator (book-style, self-contained)

- Discretizes an indicator into equal-width bins.
- Computes Shannon entropy of the empirical bin probabilities.
- Returns *relative* entropy: H / log(nbins)  ∈ [0, 1].

If NumPy is available it will use it for speed; otherwise it falls back to a pure-Python path.
"""

from __future__ import annotations
import math
from typing import Iterable, Optional

try:  # Optional acceleration
    import numpy as _np  # type: ignore
except Exception:  # NumPy not available
    _np = None


def relative_entropy_indicator(x: Iterable[float], nbins: Optional[int] = None) -> float:
    """
    Parameters
    ----------
    x : Iterable[float]
        Indicator values (NaN/inf are ignored).
    nbins : int or None
        If None, choose per book's rules:
            n >= 10000 -> 20
            n >=  1000 -> 10
            n >=   100 -> 5
            else        -> 3

    Returns
    -------
    float
        Relative entropy in [0, 1]. 0 means all mass in one bin; 1 ~ uniform.
    """
    if _np is not None:
        return _relative_entropy_numpy(x, nbins)
    else:
        return _relative_entropy_pure_python(x, nbins)


# -------------------- NumPy path --------------------
def _relative_entropy_numpy(x: Iterable[float], nbins: Optional[int]) -> float:
    import numpy as np  # local import to keep module self-contained

    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return 0.0

    if nbins is None:
        if n >= 10000:
            nbins = 20
        elif n >= 1000:
            nbins = 10
        elif n >= 100:
            nbins = 5
        else:
            nbins = 3

    xmin = float(arr.min())
    xmax = float(arr.max())
    denom = (xmax - xmin) + 1e-60  # insurance against zero range

    # Map values to integer bin indices [0, nbins-1], origin 0
    factor = (nbins - 1e-9) / denom  # subtract a hair to avoid top spillover
    k = np.floor(factor * (arr - xmin)).astype(int)
    k = np.clip(k, 0, nbins - 1)

    counts = np.bincount(k, minlength=nbins).astype(float)
    p = counts / n
    mask = p > 0
    H = -np.sum(p[mask] * np.log(p[mask]))  # Shannon entropy
    return float(H / math.log(nbins))


# -------------------- Pure-Python path --------------------
def _relative_entropy_pure_python(x: Iterable[float], nbins: Optional[int]) -> float:
    vals = [float(v) for v in x if math.isfinite(float(v))]
    n = len(vals)
    if n == 0:
        return 0.0

    if nbins is None:
        if n >= 10000:
            nbins = 20
        elif n >= 1000:
            nbins = 10
        elif n >= 100:
            nbins = 5
        else:
            nbins = 3

    xmin = min(vals)
    xmax = max(vals)
    denom = (xmax - xmin) + 1e-60  # insurance against zero range

    factor = (nbins - 1e-9) / denom  # subtract a hair to avoid top spillover
    counts = [0] * nbins

    for v in vals:
        k = int(math.floor(factor * (v - xmin)))
        if k < 0:
            k = 0
        elif k >= nbins:
            k = nbins - 1
        counts[k] += 1

    # Shannon entropy
    H = 0.0
    inv_n = 1.0 / n
    for c in counts:
        if c > 0:
            p = c * inv_n
            H -= p * math.log(p)

    return H / math.log(nbins)


# -------------------- Demo / quick tests --------------------
if __name__ == "__main__":
    # Constant series → relative entropy = 0
    print("const:", relative_entropy_indicator([5, 5, 5, 5, 5]))

    # Linear ramp → low entropy
    print("ramp:", relative_entropy_indicator(range(100)))

    # Random normal → higher entropy
    import random
    rnd = [random.gauss(0, 1) for _ in range(10000)]
    print("normal:", relative_entropy_indicator(rnd))
