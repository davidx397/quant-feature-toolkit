# mcpt.py
# ---------------------------------------
# ROC/threshold optimizer + MCPT (p-values)
# Converted from the book's C code to Python.

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Tuple, Optional
import numpy as np

EPS = 1e-30

# ---------- utils ----------

def _profit_factor(win: float, lose: float) -> float:
    """win and lose are already-summed positive magnitudes."""
    return win / (lose + EPS)

def profit_factor_of_returns(returns: np.ndarray) -> float:
    """PF if you traded every bar long (wins are positive returns)."""
    pos = returns[returns > 0.0].sum()
    neg = (-returns[returns <= 0.0]).sum()
    return _profit_factor(pos, neg)

# ---------- core: threshold optimizer (long vs short) ----------

@dataclass
class OptThreshResult:
    high_thresh: float     # threshold for LONG side (>= threshold)
    pf_long: float         # profit factor for LONG side
    low_thresh: float      # threshold for SHORT side (< threshold)
    pf_short: float        # profit factor for SHORT side
    pf_all: float          # PF using all trades as "long"

def opt_thresh(
    signal_vals: Iterable[float],
    returns: Iterable[float],
    min_kept: int = 30,
    flip_sign: bool = False,
) -> OptThreshResult:
    """
    Sweep indicator thresholds on sorted (indicator, return) pairs and
    compute the best PF for long (>= thresh) and short (< thresh).
    Mirrors the book's logic incl. tie-handling and minimum-trade floor.
    """
    sig = np.asarray(signal_vals, dtype=float).copy()
    ret = np.asarray(returns, dtype=float).copy()
    if sig.shape != ret.shape:
        raise ValueError("signal_vals and returns must have the same length")
    if flip_sign:
        sig = -sig

    # sort by indicator ascending, carry paired returns
    order = np.argsort(sig, kind="mergesort")
    sig = sig[order]
    ret = ret[order]
    n = len(sig)

    # wins/losses for entire dataset (treat every bar as a long)
    win_all = ret[ret > 0.0].sum()
    lose_all = (-ret[ret <= 0.0]).sum()
    pf_all = _profit_factor(win_all, lose_all)

    # initialize "all above" set (i.e., threshold at the smallest value)
    win_above = win_all
    lose_above = lose_all
    win_below = 0.0
    lose_below = 0.0

    best_high_pf = _profit_factor(win_above, lose_above)
    best_high_index = 0

    # Move one case at a time from "above" to "below", skipping ties properly
    # We consider threshold == sig[i+1] (first occurrence of that value).
    best_low_pf = -1.0
    best_low_index = n - 1  # not really used except for symmetry

    i = 0
    while i < n - 1:
        # remove current case from the "above" bucket and add to "below"
        if ret[i] > 0.0:
            win_above -= ret[i]
            win_below += ret[i]
        else:
            lose_above += ret[i]  # ret[i] <= 0.0 → add negative number
            lose_below -= ret[i]

        # skip duplicates: only the FIRST occurrence of a threshold is valid
        if sig[i + 1] == sig[i]:
            i += 1
            continue

        n_above = n - (i + 1)
        n_below = i + 1

        # record LONG (>= threshold) if enough cases remain above
        if n_above >= min_kept:
            pf_candidate = _profit_factor(win_above, -lose_above)  # lose_above is negative sum
            if pf_candidate > best_high_pf:
                best_high_pf = pf_candidate
                best_high_index = i + 1

        # record SHORT (< threshold) if enough cases collected below
        if n_below >= min_kept:
            pf_candidate = _profit_factor(win_below, lose_below)
            if pf_candidate > best_low_pf:
                best_low_pf = pf_candidate
                best_low_index = i + 1

        i += 1

    # Prepare final outputs
    high_thresh = sig[best_high_index]
    low_thresh = sig[best_low_index] if best_low_pf >= 0 else sig[0]  # fallback

    return OptThreshResult(
        high_thresh=high_thresh,
        pf_long=best_high_pf,
        low_thresh=low_thresh,
        pf_short=max(best_low_pf, 0.0),
        pf_all=pf_all,
    )

# ---------- MCPT (Monte-Carlo Permutation Test) ----------

@dataclass
class MCPTResult:
    # baseline (unpermuted) optimal params & PFs
    high_thresh: float
    pf_long: float
    low_thresh: float
    pf_short: float
    pf_all: float
    best_side_pf: float

    # p-values (include the unpermuted replication in the denominator)
    pval_long: float
    pval_short: float
    pval_best: float

def mcpt(
    signal_vals: Iterable[float],
    returns: Iterable[float],
    *,
    nreps: int = 2000,          # total reps INCLUDING the unpermuted one
    min_kept: int = 30,
    flip_sign: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> MCPTResult:
    """
    Monte-Carlo Permutation Test for a pair of systems (long & short).
    Replication 0 uses the original returns (no shuffle). Replications 1..nreps-1
    permute 'returns' and re-optimize thresholds to compute PFs.

    p-values are (count / nreps), where 'count' starts at 1 for the unpermuted
    sample (the book's (k+1)/(m+1) convention).
    """
    sig = np.asarray(signal_vals, dtype=float)
    base_ret = np.asarray(returns, dtype=float)
    if sig.shape != base_ret.shape:
        raise ValueError("signal_vals and returns must have the same length")
    if rng is None:
        rng = np.random.default_rng()

    # counters start at 1 (include the original sample per the book)
    long_count = 1
    short_count = 1
    best_count = 1

    # these will be set after the first (unpermuted) replication
    high_thresh = low_thresh = np.nan
    pf_long = pf_short = pf_all = np.nan
    original_best_pf = np.nan

    work_permute = base_ret.copy()

    for irep in range(nreps):
        if irep > 0:
            rng.shuffle(work_permute)   # Fisher-Yates via NumPy

        res = opt_thresh(sig, work_permute, min_kept=min_kept, flip_sign=flip_sign)
        best_pf = max(res.pf_long, res.pf_short)

        if irep == 0:
            # save the baseline (unpermuted) params & PFs
            high_thresh = res.high_thresh
            pf_long = res.pf_long
            low_thresh = res.low_thresh
            pf_short = res.pf_short
            pf_all = res.pf_all
            original_best_pf = best_pf
        else:
            # tally permutation “exceedances”
            if res.pf_long >= pf_long:
                long_count += 1
            if res.pf_short >= pf_short:
                short_count += 1
            if best_pf >= original_best_pf:
                best_count += 1

    pval_long = long_count / float(nreps)
    pval_short = short_count / float(nreps)
    pval_best = best_count / float(nreps)

    return MCPTResult(
        high_thresh=high_thresh,
        pf_long=pf_long,
        low_thresh=low_thresh,
        pf_short=pf_short,
        pf_all=pf_all,
        best_side_pf=original_best_pf,
        pval_long=pval_long,
        pval_short=pval_short,
        pval_best=pval_best,
    )

# ---------- quick demo ----------
if __name__ == "__main__":
    # toy data
    rng = np.random.default_rng(42)
    n = 1000
    indicator = rng.normal(size=n)
    # make returns mildly correlated with indicator (so MCPT finds something)
    returns = 0.002 * indicator + 0.01 * rng.normal(size=n)

    res = mcpt(indicator, returns, nreps=501, min_kept=50, rng=rng)
    print(res)
