#!/usr/bin/env python3
"""
Range (max - min), matching the C loop (no sorting, no mutation).
"""

from typing import Sequence

def range_spread(x: Sequence[float]) -> float:
    n = len(x)
    if n == 0:
        raise ValueError("range undefined for empty sequence")
    xmin = xmax = x[0]
    for i in range(1, n):
        xi = x[i]
        if xi < xmin:
            xmin = xi
        if xi > xmax:
            xmax = xi
    return xmax - xmin


if __name__ == "__main__":
    data = [3.0, 1.5, 2.2, 7.1, -0.4]
    print("Range:", range_spread(data))
