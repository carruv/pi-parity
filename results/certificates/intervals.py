"""Verify every prime and composite in the 14 short intervals. Python 3.10+.

Input lines in lucas.txt contain p, a witness g and all prime factors
of p-1 with multiplicity. Lines are sorted by p. No primality library
is used, and a failed test always stops the run.
"""
from csv import DictReader
from math import gcd, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent


def root(n, k):
    """Integer k-th root, with all trial powers of polynomial size in n."""
    lo, hi = 0, 1 << ((n.bit_length() + k - 1) // k)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**k <= n:
            lo = mid
        else:
            hi = mid
    return lo


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def certified():
    limit = 100000
    flags = bytearray([1])*(limit+1)
    for i in range(2, limit+1):
        if flags[i]:
            for j in range(i*i, limit+1, i):
                flags[j] = 0
    known = {i for i in range(2, limit+1) if flags[i]}
    last = limit
    with (HERE/'lucas.txt').open() as f:
        for index, line in enumerate(f, 1):
            p, g, *factors = map(int, line.split())
            require(p > last and prod(factors) == p-1, (index, p))
            require(all(q in known for q in factors), ('Unproved factor', p))
            require(pow(g, p-1, p) == 1, ('Fermat', p))
            for q in set(factors):
                require(pow(g, (p-1)//q, p) != 1, ('Order', p, g, q))
            known.add(p)
            last = p
    print('Lucas certificates verified', index, flush=True)
    return known


def main():
    known = certified()
    checked = primes = 0
    small = prod(i for i in known if i <= 97)
    with (HERE/'parities.csv').open() as f:
        rows = list(DictReader(f))
    require(len(rows) == 14, len(rows))
    for row in rows:
        b, k, x, r, count = [int(row[t]) for t in
                             ('base', 'exponent', 'x', 'shift', 'short_count')]
        require(x == b**k and 0 < r < x-100000, (b, k, x))
        for j in range(2, x.bit_length()):
            q, v = root(x, j), root(x-r, j)
            require(q**j <= x < (q+1)**j, (x, j))
            require(v**j < x-r < (v+1)**j, (x-r, j))
            require(v == q - (q**j == x), (x, r, j))
        found = 0
        for n in range(x-r+1, x+1):
            if n in known:
                found += 1
            elif gcd(n, small) > 1:
                continue
            else:
                # A failed Fermat congruence proves compositeness.
                require(any(pow(a, n-1, n) != 1 for a in range(2, 33)),
                        ('No compositeness witness found', n))
        require(found == count, (x, r, found, count))
        print(f'{b}^{k}   shift {r}   primes {found}', flush=True)
        checked += r
        primes += found
    require((checked, primes) == (751359, 11213), (checked, primes))
    print('Integers checked', checked, 'primes', primes, 'composites', checked-primes)
    print('The absolute parities are not tested by this calculation.')


if __name__ == '__main__':
    main()
