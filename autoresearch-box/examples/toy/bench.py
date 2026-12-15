"""Times count_primes and prints the primary metric, primes_ms, for the experiment tool.

Exits 1 without the metric when a count is wrong, so a change that breaks the function is a crash.
"""
import sys
import time

from primes import count_primes

# Prime counts below each limit, from published tables of the prime-counting function.
EXPECTED = {10: 4, 100: 25, 1000: 168, 6000: 783}

for limit, expected in EXPECTED.items():
    got = count_primes(limit)
    if got != expected:
        sys.exit(f"count_primes({limit}) returned {got}, expected {expected}")

best = None
for _ in range(3):
    start = time.perf_counter()
    count_primes(6000)
    took = (time.perf_counter() - start) * 1000
    best = took if best is None else min(best, took)
print(f"METRIC primes_ms={best:.2f}")
