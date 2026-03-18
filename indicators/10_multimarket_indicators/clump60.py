#!/usr/bin/env python3
"""
Clumped 60 (Masters): sort ascending, pick ~40th and ~60th fractiles:
    k = int(0.4 * (n + 1)) - 1; clamp at 0
    m = n - k - 1
Return:
    x[k] if x[k] > 0
    else x[m] if x[m] < 0
    else 0
This mirrors the C code's exact indexing and tie behavior.
"""

from typing import List, Sequence

def clump60_inplace(x: List[float]) -> float:
    n = len(x)
    if n == 0:
        raise ValueError("clump60 undefined for empty list")
    x.sort()
    k = int(0.4 * (n + 1)) - 1
    if k < 0:
        k = 0
    m = n - k - 1
    if x[k] > 0.0:
        return x[k]
    elif x[m] < 0.0:
        return x[m]
    else:
        return 0.0

def clump60(x: Sequence[float]) -> float:
    y = list(x)
    return clump60_inplace(y)


if __name__ == "__main__":
    data = [-2.0, -0.5, -0.1, 0.0, 0.2, 0.4, 1.1, 3.0]
    print("Clump60:", clump60(data))
