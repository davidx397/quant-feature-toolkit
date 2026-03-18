# roc_table.py
from typing import Iterable, List, Optional, TextIO
import sys

BINS_DEFAULT: List[float] = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40,
                             0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]

def print_roc(
    signal_vals: Iterable[float],
    returns: Iterable[float],
    bins: Optional[List[float]] = None,
    out: TextIO = sys.stdout,
) -> None:
    """
    Print a ROC-like profit-factor table across indicator thresholds.

    signal_vals: indicator values, length n
    returns:     paired next-bar returns, length n
    bins:        fractiles in (0,1); default is 13 bins from the book
    out:         stream to write (e.g., sys.stdout or open('out.txt','w'))
    """
    # Materialize & sanity checks
    sig = list(signal_vals)
    ret = list(returns)
    n = len(sig)
    if n != len(ret):
        raise ValueError("signal_vals and returns must have the same length")
    if n < 2:
        return

    # Sort by indicator ascending, moving returns in lockstep
    pairs = sorted(zip(sig, ret), key=lambda x: x[0])
    sig_sorted = [s for s, _ in pairs]
    ret_sorted = [r for _, r in pairs]

    # Header
    print("\n\nProfit factor above and below various thresholds", file=out)
    print(
        f"\n\n{'Threshold':>10} {'Frac Gtr/Eq':>10} {'Long PF':>10} {'Short PF':>10} "
        f"{'Frac Less':>10} {'Short PF':>10} {'Long PF':>10}",
        file=out,
    )

    # Use provided bins or default
    bins = bins or BINS_DEFAULT

    for b in bins:
        # Unbiased index estimate: int(b * (n+1)) - 1, clamped at 0
        k = int(b * (n + 1)) - 1
        if k < 0:
            k = 0

        # Back up to the start of any tied block on the threshold
        while k > 0 and sig_sorted[k - 1] == sig_sorted[k]:
            k -= 1

        # Skip degenerate ends
        if k == 0 or k == n - 1:
            continue

        # Tally wins/losses BELOW threshold (i < k)
        win_below  = sum(r for r in ret_sorted[:k] if r > 0.0)
        lose_below = sum(-r for r in ret_sorted[:k] if r < 0.0)

        # Tally wins/losses AT/ABOVE threshold (i >= k)
        win_above  = sum(r for r in ret_sorted[k:] if r > 0.0)
        lose_above = sum(-r for r in ret_sorted[k:] if r < 0.0)

        # Format row
        line = f"{sig_sorted[k]:8.3f} {(n - k)/n:10.3f}"

        line += f" {win_above/lose_above:10.4f}" if lose_above > 0 else f" {'Inf':>10}"
        line += f" {lose_above/win_above:10.4f}" if win_above > 0 else f" {'Inf':>10}"

        line += f" {k/n:10.3f}"

        line += f" {win_below/lose_below:10.4f}" if lose_below > 0 else f" {'Inf':>10}"
        line += f" {lose_below/win_below:10.4f}" if win_below > 0 else f" {'Inf':>10}"

        print(line, file=out)


# --- quick demo ---
if __name__ == "__main__":
    # Tiny example: replace with your real arrays
    import random
    random.seed(0)
    n = 200
    signals = [random.random() for _ in range(n)]
    # make returns weakly related to signals just to see different PFs
    returns = [(s - 0.5) * 0.02 + random.gauss(0, 0.01) for s in signals]
    print_roc(signals, returns)
