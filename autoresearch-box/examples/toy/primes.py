"""A deliberately slow prime counter: the box's example project for autoresearch runs."""


def count_primes(limit):
    """The number of primes below limit."""
    count = 0
    for n in range(2, limit):
        if all(n % d for d in range(2, n)):
            count += 1
    return count
