"""
Serial-Correlation Mean-Break Test (Python)

Port of the book's routine on pp. 79–81.
- Works on a single variable series x (oldest → newest).
- Guards against serial correlation by testing (corr_lag+1) disjoint
  sub-sequences (offsets), each sampled with stride = corr_lag + 1.
- For each offset and for each recent window size in [min_recent, max_recent],
  it computes |mean(recent) - mean(older)| and returns the max.
- If irep > 0, performs a Monte-Carlo permutation (shuffles the sampled
  subsequence) with seed = irep.

Returns a dict with the best break info.
Requires: numpy
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Optional, Dict, Any
import numpy as np


@dataclass
class MeanBreakResult:
    crit: float                 # maximum absolute mean difference
    recent_count: int           # size of the 'recent' set on the right of the break
    break_index: int            # 0-based index in the original series where the recent set starts
    offset: int                 # which offset (0..corr_lag) found the maximum
    stride: int                 # stride used (= corr_lag + 1)
    mean_old: float             # mean of the older (left) side at the optimum
    mean_recent: float          # mean of the recent (right) side at the optimum


def compute_break_mean_corr(
    x: Sequence[float],
    min_recent: int,
    max_recent: int,
    corr_lag: int = 0,
    irep: int = 0,
) -> MeanBreakResult:
    """
    Serial-correlation mean-break test.

    Parameters
    ----------
    x : 1D sequence of floats
        Time series (oldest → newest).
    min_recent, max_recent : int
        Inclusive bounds for the number of most-recent samples on the right of the break.
    corr_lag : int, default 0
        Maximum lag of serial correlation to guard against.
        The routine samples with stride = corr_lag + 1 and tries all offsets 0..corr_lag.
    irep : int, default 0
        Replication/seed. 0 = use original order. >0 = shuffle the sampled subsequence
        (Monte-Carlo permutation) with RNG seed = irep.

    Returns
    -------
    MeanBreakResult
        Details for the best (maximum |mean difference|) break.
    """
    x = np.asarray(x, dtype=float)
    n = int(x.size)
    if n < 4:
        raise ValueError("x must contain at least 4 observations.")

    if min_recent < 1 or max_recent < min_recent:
        raise ValueError("Require 1 <= min_recent <= max_recent.")

    stride = int(corr_lag) + 1
    rng = np.random.default_rng(irep if irep > 0 else None)

    best = MeanBreakResult(
        crit=-np.inf, recent_count=-1, break_index=-1, offset=-1,
        stride=stride, mean_old=np.nan, mean_recent=np.nan
    )

    # Try each offset (0..corr_lag): these are the disjoint sub-sequences
    for offset in range(stride):
        idx = np.arange(offset, n, stride)
        if idx.size < 4:
            continue  # need enough to form both sides

        subseq = x[idx].copy()

        # Monte-Carlo permutation: shuffle subsequence when irep>0
        if irep > 0:
            rng.shuffle(subseq)

        # We take the RIGHT side as the most recent items
        # (x is oldest→newest, and idx ascends, so "recent" == tail of subseq).
        for recent in range(min_recent, min(max_recent, subseq.size - 1) + 1):
            n2 = recent
            n1 = subseq.size - n2
            if n1 < 1:  # must have at least one case on the left
                break

            left = subseq[:n1]
            right = subseq[n1:]

            mean_old = float(left.mean())
            mean_recent = float(right.mean())
            crit = abs(mean_recent - mean_old)

            if crit > best.crit:
                # Break starts at the first index of the right set in ORIGINAL series
                start_idx_in_sub = n1  # position within 'subseq'
                break_index = int(idx[start_idx_in_sub])  # map back to original index

                best = MeanBreakResult(
                    crit=crit,
                    recent_count=n2,
                    break_index=break_index,
                    offset=offset,
                    stride=stride,
                    mean_old=mean_old,
                    mean_recent=mean_recent,
                )

    if not np.isfinite(best.crit):
        raise RuntimeError("No valid break found; try relaxing bounds or corr_lag.")

    return best


# ---- example usage (remove or adapt as you like) ----
if __name__ == "__main__":
    # Synthetic example: step change near the end, plus noise
    rng = np.random.default_rng(42)
    left = rng.normal(0.0, 0.6, size=250)
    right = rng.normal(1.0, 0.6, size=60)
    series = np.concatenate([left, right])

    res = compute_break_mean_corr(
        series, min_recent=20, max_recent=120, corr_lag=1, irep=0
    )
    print("Max |mean diff|:", res.crit)
    print("Break starts at original index:", res.break_index)
    print("Recent count (right side size):", res.recent_count)
    print("Offset / stride:", res.offset, "/", res.stride)
    print("Means (old, recent):", res.mean_old, res.mean_recent)
