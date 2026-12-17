"""Day 2 benchmark: loop vs vectorized z-score. Run: python benchmarks.py"""
import timeit
import numpy as np
from claimlens.data.generator import zscore, zscore_loop

N = 1_000_000
x = np.random.default_rng(0).lognormal(10, 1, N)
as_list = x.tolist()

loop_s = min(timeit.repeat(lambda: zscore_loop(as_list), number=1, repeat=3))
vec_s = min(timeit.repeat(lambda: zscore(x), number=1, repeat=3))
print(f"rows: {N:,}")
print(f"loop:       {loop_s * 1000:8.1f} ms")
print(f"vectorized: {vec_s * 1000:8.1f} ms")
print(f"speed-up:   {loop_s / vec_s:8.1f}x")
