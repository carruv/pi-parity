#!/usr/bin/env python3
"""Slope of log10(operation count) against log10(x), from counts.csv.

    python3 results/operation_counts/fit_counts.py [--from 18] [--to 24]

For each series (work_total, work_direct, work_tail, work_mertens): the least-squares line through the points
(log10 x, log10 count) for x = 10^from .. 10^to, with a 95% confidence interval for the slope (Student t with
n - 2 degrees of freedom), and the local slopes between consecutive decades. Needs only the Python standard library.
"""
import argparse
import csv
import math
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160}  # Student t, two-sided 95%, by degrees of freedom


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    residual = sum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys))
    stderr = math.sqrt(residual / (n - 2) / sxx) if n > 2 else float("nan")
    return slope, T95.get(n - 2, 1.96) * stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="lo", type=float, default=18)
    ap.add_argument("--to", dest="hi", type=float, default=24)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(__file__).with_name("counts.csv"), encoding="utf-8")))
    for series in ("work_total", "work_direct", "work_tail", "work_mertens"):
        points = sorted((float(r["log10_x"]), math.log10(float(r[series]))) for r in rows)
        chosen = [(e, v) for e, v in points if a.lo <= e <= a.hi]
        slope, half = fit([e for e, _ in chosen], [v for _, v in chosen])
        local = " ".join(f"{(v2 - v1) / (e2 - e1):.4f}" for (e1, v1), (e2, v2) in zip(points, points[1:]))
        print(f"{series:13s} slope 1e{a.lo:g}..1e{a.hi:g}: {slope:.4f} ± {half:.4f}   local: {local}")


if __name__ == "__main__":
    main()
