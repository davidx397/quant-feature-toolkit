def median(x):
    """
    Sorts `x` in-place (like the C code) and returns the median.
    """
    n = len(x)
    if n == 0:
        raise ValueError("median undefined for empty list")
    x.sort()  # in-place, ascending
    if n % 2 == 1:
        return x[n // 2]
    else:
        return 0.5 * (x[n // 2 - 1] + x[n // 2])
