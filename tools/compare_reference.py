#!/usr/bin/env python3
"""The GPU program against the reference implementation (reference/parity_reference.cpp).

    python3 tools/compare_reference.py [--random 200] [--seed 1]

Parity of pi(x) from both programs for x = 10^k (k = 6..14) and for random x <= 10^12 (fixed seed).
Exit status 0 if they agree everywhere. Environment: PI_PARITY_BUILD = build folder (default build).
"""
import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / os.environ.get("PI_PARITY_BUILD", "build")
EXE = ".exe" if os.name == "nt" else ""
PROGRAM = BUILD / "gpu" / f"pi_parity{EXE}"
REFERENCE = BUILD / f"reference{EXE}"


def program_parity(x):
    out = subprocess.run([str(PROGRAM), "run", str(x)], capture_output=True, text=True, encoding="utf-8")
    lines = [line for line in out.stdout.splitlines() if line.startswith("CSV,")]
    if out.returncode != 0 or not lines:
        raise SystemExit(f"run of {x} failed (status {out.returncode}):\n{out.stdout[-1500:]}\n{out.stderr[-1500:]}")
    return int(lines[-1].split(",")[3])


def reference_parities(xs):
    out = subprocess.run([str(REFERENCE), *map(str, xs)], capture_output=True, text=True, check=True)
    return {int(a): int(b) for a, b in (line.split() for line in out.stdout.splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    g = random.Random(a.seed)
    xs = [10 ** k for k in range(6, 15)] + [g.randint(2, 10 ** 12) for _ in range(a.random)]
    reference = reference_parities(xs)
    bad = 0
    for x in xs:
        p = program_parity(x)
        if p != reference[x]:
            bad += 1
            print(f"DIFFERENT x={x}: program {p}, reference {reference[x]}", flush=True)
    print(f"program vs reference: {len(xs)} values of x (10^6..10^14 and {a.random} random x <= 10^12, seed {a.seed}), "
          f"differences {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
