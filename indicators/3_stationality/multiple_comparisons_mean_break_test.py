# mean_break_mcpt.py
# Multiple-Comparisons Mean-Break Test (Python/Numpy)
# Converts the C/C++ routine in your photos (pp. 71–73) into a compact Python API.

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional
import numpy as np

@dataclass
class MeanBreakResult:
    # winning split
    best_recent: int              # size of the "recent" block that won
    cut_index: int                # index where split occurs (older = x[:cut], recent = x[cut:])
    mean_recent: float
    mean_prior: float
    diff: float                   # mean_recent - mean_prior
    abs_diff: float
    # multiple-comparisons / MCPT
    candidates: np.ndarray        # all recent sizes that were evaluated
    stats_by_recent: np.ndarray   # diffs for each candidate on original data
    p_value: float                # family-wise (max-abs) Monte Carlo p-value
    p_long: float                 # one-sided p for positive diff (trend up)
    p_short: float                # one-sided p for negative diff (trend down)

def _select_candidates(n: int, max_recent: Optional[int], comparisons: Optional[int]) -> np.ndarray:
    """Choose which recent-window sizes to test."""
    R = min(max_recent if max_recent is not None else n - 1, n - 1)
    all_recents = np.arange(1, R + 1, dtype=int)                 # 1..R (most recent length)
    if comparisons is None or comparisons >= len(all_recents):
        return all_recents
    # Evenly spaced recents in 1..R
    idx = np.linspace(0, len(all_recents) - 1, comparisons).round().astype(int)
    return np.unique(all_recents[idx])

def _diff_for_recent(x: np.ndarray, r: int) -> float:
    """Mean difference for a given recent size r."""
    cut = x.size - r
    mean_recent = x[cut:].mean()
    mean_prior  = x[:cut].mean()
    return mean_recent - mean_prior

def mean_break_mcpt(
    x: Iterable[float],
    *,
    max_recent: Optional[int] = None,
    comparisons: Optional[int] = None,
    nreps: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> MeanBreakResult:
    """
    Multiple-Comparisons Mean-Break Test (MCPT).

    Parameters
    ----------
    x : 1-D iterable of float
        Chronological series (oldest → newest). NaNs are ignored.
    max_recent : int, optional
        Maximum size of the recent block to consider. Default: n-1.
    comparisons : int, optional
        If given, down-samples the set of candidate recent sizes to this many
        evenly-spaced values (controls the number of multiple comparisons).
    nreps : int
        Number of Monte-Carlo permutations (includes the unpermuted original via +1 in the p-value).
    rng : numpy.random.Generator, optional
        Random generator (default: np.random.default_rng()).

    Returns
    -------
    MeanBreakResult
        Contains the best split, all candidate stats, and p-values.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]  # drop NaN/inf
    n = x.size
    if n < 3:
        raise ValueError("Need at least 3 observations")

    rng = rng or np.random.default_rng()

    # Candidates: recent sizes to test (1..max_recent), possibly down-sampled.
    candidates = _select_candidates(n, max_recent, comparisons)

    # Observed stats across candidates
    diffs = np.array([_diff_for_recent(x, r) for r in candidates], dtype=float)
    abs_diffs = np.abs(diffs)

    # Winner on original ordering (family-wise across candidates)
    j = int(abs_diffs.argmax())
    best_recent = int(candidates[j])
    cut = n - best_recent
    best_diff = float(diffs[j])
    best_abs  = float(abs_diffs[j])
    mean_recent = float(x[cut:].mean())
    mean_prior  = float(x[:cut].mean())

    # Monte-Carlo permutation test (max-abs across the SAME candidate set each replicate)
    # k+1 over nreps for an unbiased p-value (includes the unpermuted case implicitly).
    count_twosided = 1
    count_long = 1     # one-sided (>= observed diff if diff>0, else close to 0)
    count_short = 1    # one-sided (<= observed diff if diff<0)
    for _ in range(nreps - 1):
        xp = rng.permutation(x)
        diffs_p = np.array([_diff_for_recent(xp, r) for r in candidates], dtype=float)

        if np.max(np.abs(diffs_p)) >= best_abs:
            count_twosided += 1
        if best_diff >= 0 and np.max(diffs_p) >= best_diff:
            count_long += 1
        if best_diff < 0 and np.min(diffs_p) <= best_diff:
            count_short += 1

    p_two = count_twosided / float(nreps)
    p_long = (count_long / float(nreps)) if best_diff >= 0 else (1.0 / nreps)
    p_short = (count_short / float(nreps)) if best_diff < 0 else (1.0 / nreps)

    return MeanBreakResult(
        best_recent=best_recent,
        cut_index=cut,
        mean_recent=mean_recent,
        mean_prior=mean_prior,
        diff=best_diff,
        abs_diff=best_abs,
        candidates=candidates,
        stats_by_recent=diffs,
        p_value=p_two,
        p_long=p_long,
        p_short=p_short,
    )

# ---- quick demo ----
if __name__ == "__main__":
    # Synthetic example: a level shift on the last ~30 points
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 200), rng.normal(0.8, 1, 30)]
    res = mean_break_mcpt(x, max_recent=60, comparisons=25, nreps=2000, rng=rng)
    print(f"Best recent size: {res.best_recent} (cut @ {res.cut_index})")
    print(f"Mean recent: {res.mean_recent:.4f} | Mean prior: {res.mean_prior:.4f}")
    print(f"Diff: {res.diff:.4f}   | |Diff|: {res.abs_diff:.4f}")
    print(f"P(two-sided, max-abs): {res.p_value:.4f} | p_long: {res.p_long:.4f} | p_short: {res.p_short:.4f}")
