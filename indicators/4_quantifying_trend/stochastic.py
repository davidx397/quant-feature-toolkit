import numpy as np

import numpy as np

def stochastic_oscillator(close, high, low, lookback, n_to_smooth=1):
    """
    Stochastic %K with optional 0/1/2 'fast' EMA smoothings (2/3, 1/3).
    Returns a NumPy array in [0, 100], NaN for the first lookback-1 bars.
    """
    close = np.asarray(close, dtype=float)
    high  = np.asarray(high,  dtype=float)
    low   = np.asarray(low,   dtype=float)
    if not (len(close) == len(high) == len(low)):
        raise ValueError("close, high, low must have the same length.")
    if lookback < 1:
        raise ValueError("lookback must be >= 1.")
    if n_to_smooth not in (0, 1, 2):
        raise ValueError("n_to_smooth must be 0, 1, or 2.")

    n = len(close)
    out = np.full(n, np.nan)

    front_bad = lookback - 1
    denom_eps = 1e-60

    sto_1 = None
    sto_2 = None

    for icase in range(front_bad, n):
        # range over lookback (inclusive of current bar)
        max_val = -1e60
        min_val =  1e60
        for j in range(lookback):
            h = high[icase - j]
            l = low [icase - j]
            if h > max_val: max_val = h
            if l < min_val: min_val = l

        sto_0 = (close[icase] - min_val) / (max_val - min_val + denom_eps)

        if n_to_smooth == 0:
            out[icase] = 100.0 * sto_0
            continue

        # ---- First valid bar: output raw; seed sto_1; do NOT touch sto_2 yet
        if icase == front_bad:
            sto_1 = sto_0
            out[icase] = 100.0 * sto_0
            continue

        # ---- From here on we have a prior sto_1
        sto_1 = (2.0/3.0) * sto_1 + (1.0/3.0) * sto_0
        if n_to_smooth == 1:
            out[icase] = 100.0 * sto_1
            continue

        # ---- n_to_smooth == 2: seed sto_2 on the second valid bar, then smooth
        if sto_2 is None:                # this is icase == front_bad + 1
            sto_2 = sto_1
            out[icase] = 100.0 * sto_1
        else:
            sto_2 = (2.0/3.0) * sto_2 + (1.0/3.0) * sto_1
            out[icase] = 100.0 * sto_2

    return out


# ---- quick example ----
if __name__ == "__main__":
    # toy data
    c = np.array([10, 10.5, 10.2, 10.8, 11.0, 10.7, 11.1, 11.3, 11.0], float)
    h = c + 0.2
    l = c - 0.2

    k_raw = stochastic_oscillator(c, h, l, lookback=5, n_to_smooth=0)
    k_1   = stochastic_oscillator(c, h, l, lookback=5, n_to_smooth=1)
    k_2   = stochastic_oscillator(c, h, l, lookback=5, n_to_smooth=2)
    print("Raw  %K:", k_raw)
    print("1x smoothed:", k_1)
    print("2x smoothed:", k_2)
