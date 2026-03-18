#!/usr/bin/env python3
"""
IQR per Masters' C code: sort ascending, return x[3*n/4] - x[n/4].
Note: this is an index-based hinge (no interpolation), matching qsort + indexing.
"""

from typing import List, Sequence

def iqr_inplace(x: List[float]) -> float:
    """Sorts x in place (like the C code) and returns x[3*n//4] - x[n//4]."""
    n = len(x)
    if n == 0:
        raise ValueError("IQR undefined for empty list")
    x.sort()
    return x[(3 * n) // 4] - x[n // 4]

def iqr(x: Sequence[float]) -> float:
    """Non-mutating wrapper."""
    y = list(x)
    return iqr_inplace(y)


if __name__ == "__main__":
    data = [3.0, 1.5, 2.2, 7.1, -0.4, 5.0, 6.2, 0.3]
    print("IQR:", iqr(data))
