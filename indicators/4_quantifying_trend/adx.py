#!/usr/bin/env python3
"""
ADX (Average Directional Index) — Timothy Masters style
-------------------------------------------------------
- Uses Wilder "true range" and directional moves.
- Two-stage initialization (sum, then Wilder smoothing) to seed ADX.
- After seeding, ADX is Wilder-smoothed DX.

Inputs
------
high, low, close : 1D iterables of floats (same length)
lookback         : int, typical 14

Returns
-------
adx, di_plus, di_minus : numpy arrays (percent scale for ADX; DI are fractions)
    ADX is NaN until index 2*lookback-1 (first fully valid value).

Notes
-----
This follows the book’s page sequence (primary init, secondary init, then main loop).
Early DX values (before the first valid ADX) are left NaN to avoid confusion.
"""

from __future__ import annotations
import numpy as np

EPS = 1e-10

def _true_range(h, l, c_prev):
    """Wilder True Range for a single bar."""
    return max(h - l, abs(h - c_prev), abs(l - c_prev))

def adx_masters(high, low, close, lookback: int = 14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    if not (len(h) == len(l) == n):
        raise ValueError("high, low, close must have the same length")
    if n < 2*lookback + 1:
        # Still compute, but expect NaNs up front
        pass

    # Outputs
    adx = np.full(n, np.nan)         # percent scale (0..100)
    di_plus = np.full(n, np.nan)     # fraction (0..1)
    di_minus = np.full(n, np.nan)    # fraction (0..1)

    # Precompute one-step moves (DM+ / DM-) and TR per bar 1..n-1
    dm_p = np.zeros(n)
    dm_m = np.zeros(n)
    tr   = np.zeros(n)

    for i in range(1, n):
        up   = h[i] - h[i-1]
        down = l[i-1] - l[i]

        # Positive/negative directional movement (pick the larger; zero the other)
        if up >= down and up > 0:
            dm_p[i] = up
            dm_m[i] = 0.0
        elif down > up and down > 0:
            dm_p[i] = 0.0
            dm_m[i] = down
        else:
            dm_p[i] = 0.0
            dm_m[i] = 0.0

        tr[i] = _true_range(h[i], l[i], c[i-1])

    # -------- Primary initialization (simple sums over first `lookback` bars) --------
    # bars considered: indices 1..lookback (inclusive)
    DMP_sum = dm_p[1:lookback+1].sum()
    DMM_sum = dm_m[1:lookback+1].sum()
    ATR     = tr[1:lookback+1].sum()  # running total for Wilder seeding (we'll smooth from here)

    # We could output early DXs here, but we keep them NaN for clarity.

    # -------- Secondary initialization (Wilder smoothing for DMs & ATR) -------------
    # Also accumulate the first block of DX values to seed ADX as an average.
    alpha = 1.0 / lookback
    dx_block = []

    for i in range(lookback+1, min(2*lookback, n)):
        # Wilder smoothing of the *sums* (Masters’ code uses the sums, not means)
        DMP_sum = (1 - alpha) * DMP_sum + dm_p[i]
        DMM_sum = (1 - alpha) * DMM_sum + dm_m[i]
        ATR     = (1 - alpha) * ATR     + tr[i]

        dip = DMP_sum / (ATR + EPS)
        dim = DMM_sum / (ATR + EPS)
        dx  = abs(dip - dim) / (dip + dim + EPS)

        di_plus[i]  = dip
        di_minus[i] = dim
        dx_block.append(dx)

    # Seed ADX as the simple average of the last `lookback` DX values (Wilder)
    if dx_block:
        adx_seed_index = min(2*lookback - 1, n - 1)
        adx_seed = np.mean(dx_block[-lookback:])  # first valid ADX (as a fraction 0..1)
        # Store at the last index we filled in secondary init
        adx[adx_seed_index] = 100.0 * adx_seed
    else:
        adx_seed = np.nan

    # -------- Main loop (Wilder-smoothed ADX going forward) -------------------------
    ADX_prev = adx_seed  # fraction 0..1
    for i in range(max(2*lookback, 1), n):
        DMP_sum = (1 - alpha) * DMP_sum + dm_p[i]
        DMM_sum = (1 - alpha) * DMM_sum + dm_m[i]
        ATR     = (1 - alpha) * ATR     + tr[i]

        dip = DMP_sum / (ATR + EPS)
        dim = DMM_sum / (ATR + EPS)
        dx  = abs(dip - dim) / (dip + dim + EPS)

        di_plus[i]  = dip
        di_minus[i] = dim

        # Wilder smoothing for ADX
        if np.isnan(ADX_prev):
            ADX_prev = dx  # fallback if very short data
        else:
            ADX_prev = (1 - alpha) * ADX_prev + alpha * dx

        adx[i] = 100.0 * ADX_prev

    return adx, di_plus, di_minus


# ------------------------- Demo / quick test ---------------------------------
if __name__ == "__main__":
    # Tiny toy series just to show it runs; replace with real market data.
    h = [10, 11, 12, 12.5, 12.7, 12.3, 12.9, 13.2, 13.1, 13.6, 13.5, 13.9, 14.2, 14.1, 14.6, 14.9, 14.7, 15.0, 15.2, 15.0, 15.3]
    l = [ 9, 10, 10.8, 11.7, 12.2, 11.8, 12.2, 12.9, 12.7, 13.0, 13.0, 13.3, 13.8, 13.7, 14.0, 14.2, 14.1, 14.5, 14.9, 14.7, 15.0]
    c = [ 9.5,10.6,11.2,12.1,12.5,12.0,12.6,13.0,12.9,13.4,13.2,13.7,14.0,13.9,14.3,14.6,14.5,14.8,15.0,14.9,15.2]

    adx, dip, dim = adx_masters(h, l, c, lookback=5)

    # Print a compact table
    import pandas as pd
    df = pd.DataFrame({
        "High": h, "Low": l, "Close": c,
        "DI+": dip, "DI-": dim, "ADX": adx
    })
    # Show last few rows where ADX is valid
    print(df.tail(8).to_string(index=False, float_format=lambda x: f"{x:7.4f}"))
