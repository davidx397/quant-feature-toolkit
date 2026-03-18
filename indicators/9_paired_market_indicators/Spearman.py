# spearman.py
# Timothy Masters-style Spearman rho with tie correction.
# - Mirrors the C code structure:
#   * Sort x (moving y), rank x with average ranks inside ties, accumulate tie correction
#   * Sort y (moving x-ranks), rank y similarly, accumulate tie correction
#   * Compute rho from tie-corrected sums and squared rank differences

from math import sqrt

def spearman_rho(var1, var2):
    """
    Returns Spearman's rho in [-1, 1].

    Parameters
    ----------
    var1, var2 : sequences (same length)
        Numeric iterables. Equality is used to detect ties (like the C code).

    Notes
    -----
    - Uses average ranks within ties: rank = 0.5 * (j + k + 1) for a tie block [j..k-1] (0-based).
    - Tie corrections: sum( ties^3 - ties ) applied to the x and y rank variances.
    - Final formula matches the C code:
         ssx = (n^3 - n - tie_x) / 12
         ssy = (n^3 - n - tie_y) / 12
         rankerr = sum( (x_rank - y_rank)^2 )
         rho = 0.5*(ssx + ssy - rankerr) / sqrt(ssx*ssy + 1e-20)
    """
    x = list(var1)
    y = list(var2)
    n = len(x)
    if len(y) != n:
        raise ValueError("var1 and var2 must have the same length")
    if n < 2:
        return 0.0

    # ---- sort helper: sort a, move b along ----
    def sort_move(a, b):
        pairs = sorted(zip(a, b), key=lambda t: t[0])
        a_sorted = [t[0] for t in pairs]
        b_moved  = [t[1] for t in pairs]
        return a_sorted, b_moved

    # ---- rank-with-tie-correction: modifies arr in place to ranks; returns tie_correction ----
    def rank_in_place(arr):
        tie_corr = 0.0
        j = 0
        nloc = len(arr)
        while j < nloc:
            val = arr[j]
            k = j + 1
            # find extent of the tie block [j .. k-1]
            while k < nloc and arr[k] == val:
                k += 1
            ntied = k - j
            tie_corr += ntied * ntied * ntied - ntied
            rank = 0.5 * (j + k + 1.0)   # average rank, 1-based
            # assign that average rank to the whole block
            for i in range(j, k):
                arr[i] = rank
            j = k
        return tie_corr

    # 1) Sort x (move y), convert x to ranks, accumulate tie correction
    x, y = sort_move(x, y)
    x_tie_corr = rank_in_place(x)  # x now holds ranks

    # 2) Sort y (move x-ranks), convert y to ranks, accumulate tie correction
    y, x = sort_move(y, x)         # move x's ranks along with y values
    y_tie_corr = rank_in_place(y)  # y now holds ranks; x still holds the corresponding x-ranks

    # 3) Final sums
    dn = float(n)
    ssx = (dn*dn*dn - dn - x_tie_corr) / 12.0
    ssy = (dn*dn*dn - dn - y_tie_corr) / 12.0

    rankerr = 0.0
    for j in range(n):
        diff = x[j] - y[j]  # x and y are aligned pairs after the second sort
        rankerr += diff * diff

    rho = 0.5 * (ssx + ssy - rankerr) / sqrt(ssx * ssy + 1.0e-20)
    # Clamp tiny numeric drift
    if rho > 1.0:  rho = 1.0
    if rho < -1.0: rho = -1.0
    return rho


# ---------- quick check ----------
if __name__ == "__main__":
    a = [10, 20, 30, 40, 50, 60]
    b = [ 1,  2,  3,  4,  7,  6]
    print("rho =", spearman_rho(a, b))  # ~ 0.9429
