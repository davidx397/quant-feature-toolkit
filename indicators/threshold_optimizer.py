from typing import List, Dict

def opt_thresholds(
    signal_vals: List[float],
    returns: List[float],
    min_kept: int = 10,
    flip_sign: bool = False,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """
    Port of the book's C routine (opt_thresh).
    - Sorts indicator ascending while carrying paired returns.
    - Starts with the threshold below the smallest value (all cases in the 'above' set),
      then moves one case at a time from ABOVE  ->  BELOW as the threshold rises.
    - Skips new thresholds inside tied blocks (because rule is '>= threshold' for above,
      '< threshold' for below).
    - Tracks the best profit factor for the long side (ABOVE set) and short side (BELOW set),
      subject to a minimum number of kept cases (min_kept) on each side.

    Returns a dict with:
      pf_all     : profit factor if always long (entire dataset)
      high_thresh: best long threshold (use >= high_thresh)
      pf_high    : profit factor for long side at that threshold
      low_thresh : best short threshold (use <  low_thresh)
      pf_low     : profit factor for short side at that threshold
    """
    if len(signal_vals) != len(returns):
        raise ValueError("signal_vals and returns must have the same length.")
    n = len(signal_vals)
    if n == 0:
        raise ValueError("Empty inputs.")

    # 1) Copy & (optionally) flip sign, then sort by signal ascending (carry returns)
    if flip_sign:
        paired = sorted(zip((-x for x in signal_vals), returns), key=lambda t: t[0])
    else:
        paired = sorted(zip(signal_vals, returns), key=lambda t: t[0])

    work_signal = [s for s, _ in paired]
    work_return = [r for _, r in paired]

    # 2) Initialize running sums
    win_above = win_below = 0.0
    lose_above = lose_below = 0.0

    # At start, threshold sits below the smallest value -> everyone in ABOVE set
    for r in work_return:
        if r > 0.0:
            win_above += r
        else:
            lose_above += -r

    # Overall profit factor if always long
    pf_all = win_above / (lose_above + eps)

    # Track best long (ABOVE) and short (BELOW)
    best_high_pf = pf_all
    best_high_index = 0            # threshold = work_signal[0] (smallest) puts all in ABOVE

    best_low_pf = -1.0
    best_low_index = n - 1         # safe default; updated when we find a valid split

    # 3) Sweep thresholds: move one case at a time from ABOVE -> BELOW
    for i in range(n - 1):
        r = work_return[i]

        # Remove this case from ABOVE
        if r > 0.0:
            win_above -= r
        else:
            lose_above += r  # note r <= 0, so adding increases losses

        # Add this case to BELOW
        if r > 0.0:
            lose_below += r
        else:
            win_below -= r

        # New trial threshold is at work_signal[i+1].
        # Skip if tied with current (only first occurrence of a tied block is valid).
        if work_signal[i + 1] == work_signal[i]:
            continue

        # Check long side (ABOVE) if we have enough cases
        if (n - (i + 1)) >= min_kept:
            pf_high = win_above / (lose_above + eps)
            if pf_high > best_high_pf:
                best_high_pf = pf_high
                best_high_index = i + 1

        # Check short side (BELOW) if we have enough cases
        if (i + 1) >= min_kept:
            pf_low = win_below / (lose_below + eps)
            if pf_low > best_low_pf:
                best_low_pf = pf_low
                best_low_index = i + 1

    # 4) Map indices back to thresholds
    high_thresh = work_signal[best_high_index]
    low_thresh  = work_signal[best_low_index]

    return {
        "pf_all": pf_all,
        "high_thresh": high_thresh,  # go long when indicator >= high_thresh
        "pf_high": best_high_pf,
        "low_thresh": low_thresh,    # go short when indicator <  low_thresh
        "pf_low": best_low_pf,
    }
