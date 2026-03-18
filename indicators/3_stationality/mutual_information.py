# ---------------- Mutual Information (book-style) ----------------
# No external dependencies. Copy/paste as-is.

from math import log
from typing import Iterable, List, Tuple, Optional

def compute_mi_from_bins(
    pred_bin: Iterable[int],
    target_bin: Iterable[int],
    nbins_pred: int,
    nbins_target: int,
    pred_marginal: Optional[Iterable[float]] = None,
    target_marginal: Optional[Iterable[float]] = None,
) -> float:
    """
    Mutual Information between a predictor and a target given pre-binned indices.

    Parameters
    ----------
    pred_bin : iterable of int
        Length-n vector of predictor bin IDs (origin 0, each in [0, nbins_pred-1]).
    target_bin : iterable of int
        Length-n vector of target bin IDs (origin 0, each in [0, nbins_target-1]).
    nbins_pred : int
        Number of predictor bins.
    nbins_target : int
        Number of target bins.
    pred_marginal : iterable of float, optional
        Predictor marginal distribution (length nbins_pred, nonnegative, sums to 1).
        If None, it is computed from pred_bin.
    target_marginal : iterable of float, optional
        Target marginal distribution (length nbins_target, nonnegative, sums to 1).
        If None, it is computed from target_bin.

    Returns
    -------
    float
        Mutual information (natural log units, like the C code).
    """
    pred_bin = list(pred_bin)
    target_bin = list(target_bin)
    if len(pred_bin) != len(target_bin):
        raise ValueError("pred_bin and target_bin must have the same length")
    n = len(pred_bin)
    if n == 0:
        return 0.0

    # Build contingency matrix (nbins_pred x nbins_target)
    bin_counts: List[List[int]] = [[0] * nbins_target for _ in range(nbins_pred)]
    for i in range(n):
        pi = pred_bin[i]
        tj = target_bin[i]
        if not (0 <= pi < nbins_pred) or not (0 <= tj < nbins_target):
            raise ValueError("Bin indices out of range")
        bin_counts[pi][tj] += 1

    # Marginals (if not supplied)
    if pred_marginal is None:
        pred_marginal = [0.0] * nbins_pred
        for i in range(nbins_pred):
            pred_marginal[i] = sum(bin_counts[i][j] for j in range(nbins_target)) / float(n)
    else:
        pred_marginal = list(pred_marginal)

    if target_marginal is None:
        target_marginal = [0.0] * nbins_target
        for j in range(nbins_target):
            target_marginal[j] = sum(bin_counts[i][j] for i in range(nbins_pred)) / float(n)
    else:
        target_marginal = list(target_marginal)

    # Compute MI = sum pxy * log( pxy / (px * py) )
    MI = 0.0
    for i in range(nbins_pred):
        px = pred_marginal[i]
        if px <= 0.0:
            continue
        for j in range(nbins_target):
            py = target_marginal[j]
            if py <= 0.0:
                continue
            pxy = bin_counts[i][j] / float(n)
            if pxy > 0.0:
                MI += pxy * log(pxy / (px * py))
    return MI


# ---------- Optional helpers to bin raw values into (roughly) equal-count bins ----------

def _quantile_edges(x: List[float], nbins: int) -> List[float]:
    """Compute nbins-1 internal cut points using simple quantiles (inclusive method)."""
    if nbins < 2:
        return []
    xs = sorted(x)
    m = len(xs)
    edges = []
    for k in range(1, nbins):
        # Rank at k/nbins (inclusive): position p in [0, m-1]
        p = (k * (m - 1)) / nbins
        lo = int(p)
        hi = min(lo + 1, m - 1)
        w = p - lo
        edges.append(xs[lo] * (1 - w) + xs[hi] * w)
    return edges

def bin_equal_count(x: Iterable[float], nbins: int) -> Tuple[List[int], List[float]]:
    """
    Discretize raw values into ~equal-count bins (origin 0). Returns (bin_ids, marginal).
    Ties are handled naturally by threshold comparisons.

    Notes: This is a simple quantile-based binning; exact equal counts are not guaranteed.
    """
    x = list(x)
    if len(x) == 0:
        return [], [0.0] * nbins
    edges = _quantile_edges(x, nbins)  # nbins-1 edges
    # Assign bins
    bins: List[int] = []
    for v in x:
        # find first edge greater than v; index is bin id
        b = 0
        while b < len(edges) and v > edges[b]:
            b += 1
        bins.append(b)
    # Marginal distribution
    counts = [0] * nbins
    for b in bins:
        counts[b] += 1
    marginal = [c / float(len(x)) for c in counts]
    return bins, marginal


# ---------------- Demo (remove or keep as a quick test) ----------------
if __name__ == "__main__":
    # Example with raw values → bin to 5×4 grid → compute MI
    import random
    random.seed(0)

    # Correlated toy data
    n = 1000
    x = [random.random() for _ in range(n)]
    y = [0.7 * xv + 0.3 * random.random() for xv in x]

    pred_bins, pred_marg = bin_equal_count(x, nbins=5)
    targ_bins, targ_marg = bin_equal_count(y, nbins=4)

    mi = compute_mi_from_bins(
        pred_bins, targ_bins, 5, 4, pred_marginal=pred_marg, target_marginal=targ_marg
    )
    print(f"Mutual Information (nats): {mi:.4f}")
