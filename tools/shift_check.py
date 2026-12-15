#!/usr/bin/env python3
"""The shift used by campaign B:  parity(pi(x)) = parity(pi(x - r)) + #{primes in (x - r, x]}  (mod 2).

    python3 tools/shift_check.py r <expression> [--seed S]     r for a value: an integer in [10^4, 10^5] drawn from
                                                             SHA-256 of "<seed>:<expression>" (seed 20261124)
    python3 tools/shift_check.py count <x> <r>               number of primes in (x - r, x], with PARI/GP
    python3 tools/shift_check.py table [--count]             checks every r of results/RISULTATI-v1.0.txt and,
                                                             with --count, every count of primes (minutes per value)

The primes are counted with PARI/GP: forprime walks through the interval and every prime found is proved prime
with isprime (a primality certificate, not a probable-prime test). Environment: GP = the gp executable (default gp).
x is written as in the program: 123, 1e26, 10^30, 2^97, optionally followed by +N or -N.
"""
import argparse
import hashlib
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261124
# In campaign A the value 10^26 was written "1e26"; r was drawn from that spelling.
SPELLING_USED_FOR_R = {"10^26": "1e26"}


def parse(s):
    s = s.strip()
    offset = 0
    for sign in "+-":
        i = s.find(sign, 1)
        if i > 0:
            offset = int(s[i + 1:]) * (1 if sign == "+" else -1)
            s = s[:i]
            break
    if "e" in s.lower():
        a, b = s.lower().split("e")
        v = int(a) * 10 ** int(b)
    elif "^" in s:
        a, b = s.split("^")
        v = int(a) ** int(b)
    else:
        v = int(s)
    return v + offset


def r_for(expression, seed=SEED):
    """r in [10^4, 10^5], deterministic in (seed, expression): different for every value, reproducible."""
    h = int(hashlib.sha256(f"{seed}:{expression}".encode()).hexdigest(), 16)
    return random.Random(h).randint(10 ** 4, 10 ** 5)


def count_primes(x, r, gp="gp"):
    """#{primes p : x - r < p <= x}, with PARI/GP; every prime given by forprime is proved with isprime."""
    program = f'c=0; forprime(p={x - r + 1}, {x}, if(!isprime(p), error("composite: "p)); c++); print(c)'
    t = time.time()
    out = subprocess.run([gp, "-q", "-f", "--default", "parisizemax=1000000000"], input=program, capture_output=True,
                         text=True)
    if out.returncode != 0 or not out.stdout.strip().isdigit():
        raise SystemExit(f"PARI/GP failed: {out.stdout} {out.stderr}")
    return int(out.stdout.strip()), time.time() - t


def table(count, gp):
    rows = []
    for line in open(ROOT / "results" / "RISULTATI-v1.0.txt", encoding="utf-8"):
        m = re.match(r"^(\S+\^\S+)\s+(\d)\s+(\d)\s+(\d+)\s+(\d+)\s+(A = B)", line)
        if m:
            rows.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))
    bad = 0
    for expression, parity_a, parity_b, r, primes in rows:
        r_expected = r_for(SPELLING_USED_FOR_R.get(expression, expression))
        ok = r == r_expected
        text = f"{expression}: r = {r} (from the seed: {r_expected})"
        if count:
            c, seconds = count_primes(parse(expression), r, gp)
            ok &= c == primes
            text += f", primes in (x - r, x] = {primes} (PARI/GP: {c}, {seconds:.0f} s)"
        print(text + (" ok" if ok else " DIFFERENT"), flush=True)
        bad += not ok
    print(f"{len(rows)} values, differences {bad}")
    return 1 if bad or not rows else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["r", "count", "table"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--gp", default=__import__("os").environ.get("GP", "gp"))
    a = ap.parse_args()
    if a.what == "r":
        print(r_for(a.args[0], a.seed))
    elif a.what == "count":
        x, r = parse(a.args[0]), int(a.args[1])
        c, seconds = count_primes(x, r, a.gp)
        print(f"primes in ({x - r}, {x}]: {c} ({seconds:.1f} s)")
    else:
        sys.exit(table(a.count, a.gp))


if __name__ == "__main__":
    main()
