"""The toy project's quality check: counts at the small limits the bench does not time.

Exits 1 when a count is wrong, so the experiment tool reverts a change that breaks them.
"""
import sys

from primes import count_primes

# Prime counts below each limit: none below 2, then 2 below 3, then 2 and 3 below 4.
EXPECTED = {0: 0, 1: 0, 2: 0, 3: 1, 4: 2, 5: 2}

wrong = [f"count_primes({limit}) returned {count_primes(limit)}, expected {expected}" for limit, expected in EXPECTED.items() if count_primes(limit) != expected]
if wrong:
    sys.exit("\n".join(wrong))
