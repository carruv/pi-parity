#!/usr/bin/env python3
"""End-to-end validation of the GPU program.

    python3 tools/validate_end_to_end.py [--kmax 24] [--only 12,15,18,21]

1. x = 10^k, k = 12..kmax: T mod 4 and parity of pi(x) equal to data/T_powers_of_10.csv; no GPU block errors.
2. For k <= 14: T_odd(10^k) mod 2^32 (run with --m32) equal to the value computed from the reference
   implementation, independent code:  T_odd(x) = sum_j (-1)^j [T(x/2^j) - T(x/2^(j+1))].
3. Two runs with different z, block length and batch (k = 20 with --m32, k = 22): the same T_odd.
--only: only step 1 for the listed k (quick check before a long run).
Environment: PI_PARITY_BUILD = build folder (default build).
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / os.environ.get("PI_PARITY_BUILD", "build")
EXE = ".exe" if os.name == "nt" else ""
PROGRAM = BUILD / "gpu" / f"pi_parity{EXE}"
REFERENCE = BUILD / f"reference{EXE}"


def run(x, *options):
    """Runs the program; returns the fields of its CSV line."""
    out = subprocess.run([str(PROGRAM), "run", str(x), *options], capture_output=True, text=True, encoding="utf-8")
    lines = [line for line in out.stdout.splitlines() if line.startswith("CSV,")]
    if out.returncode not in (0, 7) or not lines:
        raise SystemExit(f"run of {x} failed (status {out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    f = lines[-1].split(",")
    return dict(T_mod4=int(f[2]), parity=int(f[3]), T_odd=int(f[4]), block_errors=int(f[5]), seconds=float(f[6]),
                z=int(f[7]), block_length=int(f[8]))


def reference_T(x):
    if x < 1:
        return 0
    out = subprocess.run([str(REFERENCE), "--T", str(x)], capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def reference_T_odd(x):
    values = []
    j = 0
    while (x >> j) >= 1:
        values.append(reference_T(x >> j))
        j += 1
    values.append(0)
    return sum((-1) ** j * (values[j] - values[j + 1]) for j in range(len(values) - 1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    table = {int(r["k"]): r for r in csv.DictReader(open(ROOT / "data" / "T_powers_of_10.csv", encoding="utf-8"))}
    ok = True
    ks = [int(k) for k in a.only.split(",")] if a.only else list(range(12, a.kmax + 1))
    for k in ks:
        m32 = not a.only and k <= 20
        r = run(10 ** k, *(["--m32"] if m32 else []))
        expected_T, expected_parity = int(table[k]["T"]), int(table[k]["pi_parity"])
        good = r["T_mod4"] == expected_T % 4 and r["parity"] == expected_parity and r["block_errors"] == 0
        extra = ""
        if not a.only and k <= 14:
            t_odd = reference_T_odd(10 ** k) % 2 ** 32
            extra = f"; T_odd mod 2^32 {r['T_odd']}, reference {t_odd}"
            good &= t_odd == r["T_odd"]
        print(f"1e{k}: T mod 4 {r['T_mod4']} (table {expected_T % 4}), parity {r['parity']} (table {expected_parity}), "
              f"block errors {r['block_errors']}, {r['seconds']:.2f} s{extra} -> {'ok' if good else 'FAILED'}", flush=True)
        ok &= good
    if not a.only:
        for k, options in ((20, ["--m32"]), (22, [])):
            if k > a.kmax:
                continue
            r1 = run(10 ** k, *options)
            r2 = run(10 ** k, *options, "--zk", "16", "--block-length", "4093", "--batch", "12000")
            same = r1["T_odd"] == r2["T_odd"] and r1["T_mod4"] == r2["T_mod4"] and r1["block_errors"] == r2["block_errors"] == 0
            print(f"1e{k}: z={r1['z']} L={r1['block_length']} -> T_odd {r1['T_odd']}; z={r2['z']} L={r2['block_length']} "
                  f"-> T_odd {r2['T_odd']} (mod 2^{32 if options else 8}): {'equal' if same else 'DIFFERENT'}", flush=True)
            ok &= same
    print("END-TO-END:", "all ok" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
