# Operation counts of the CPU algorithm

`counts.csv` lists, for x = 10^12, ..., 10^24, how many elementary operations the CPU algorithm (grouped-S,
`src/core/grouped_s.hpp`) performs to compute T(x) mod 4. The counts are
deterministic: they do not depend on the machine, on its load, or on the number of threads.

`fit_counts.py` fits a straight line to log10(count) against log10(x) and prints the slope with a 95% confidence
interval, and the local slopes between consecutive decades (standard library only):

```sh
python3 results/operation_counts/fit_counts.py              # fit on 10^18..10^24
python3 results/operation_counts/fit_counts.py --from 12    # fit on 10^12..10^24
```

## Columns

| column | meaning |
|---|---|
| x, log10_x | the argument |
| walk_iterations | iterations of Sladkey's walk for D(y) (steps, stack operations, mediants, final rows) |
| hyperbola_iterations | iterations of the hyperbola method, one per column (not used by this variant: 0) |
| div64, div128, divq | divisions with a 64-bit dividend, software 128-bit divisions, hardware 128/64 divisions |
| direct_terms | square-free d <= z, i.e. evaluations of D in the direct part |
| tail_terms, tail_runs | u in the tail, and runs of equal t_u in it |
| mertens_steps | steps of the recursion for M on the points t_n |
| sieve_cells | cells marked by the sieves (μ, τ, primes) |
| work_mertens, work_direct, work_tail | elementary work of each phase: the sum of walk_iterations, hyperbola_iterations, tail_terms, tail_runs, mertens_steps and sieve_cells done in that phase (divisions are already inside these iterations) |
| work_total | the sum of the three phases |
| z, U, L, N0 | parameters of the run: end of the direct part, end of the tail, sieve limit of M, number of points t_n above L |

## How the counts were produced

With the counting build of the CPU program of the development repository (`pparity_oc`, compiled with
`-DPP_OPCOUNT`), at development commit f2101cd (2026-11-21), command `pparity_oc T <x> --header`, which prints one
line `ops,...` with the totals. The same program, with the same counters, is part of version 1.0 (see Versions in
the main README; it is not in this repository). The default z of version 1.0 differs from the one of that commit:
with the z and L of each row passed explicitly (`--z <z> --L <L>`), version 1.0 gives exactly the rows 10^12, 10^14
and 10^16 of the table (checked). The computation at 10^24 takes about 10 minutes on 8 threads.
