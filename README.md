# pi-parity

Computes the parity of π(x), the number of primes up to x, for x up to 2^107 ≈ 1.6·10^32, without listing the
primes. The program runs on a CPU together with an NVIDIA GPU; a short reference implementation runs on any CPU.

## Results

Parity 1 means that π(x) is odd. The values below are those of `results/RISULTATI-v1.0.txt`, fixed on 2026-11-28.
They were computed with version 1.0 of the program, which is not part of this repository (see Versions).

**Agree with published values** (exact π(x) in the OEIS, or the parities on H. Lifchitz's page):

| x | parity of π(x) | published value |
|---|---|---|
| 10^26 | 1 | π(10^26), OEIS A006880 |
| 2^92 | 0 | π(2^92), OEIS A007053 |
| 5^40 | 0 | H. Lifchitz |
| 3^60 | 0 | H. Lifchitz |
| 2^93 | 1 | H. Lifchitz |
| 2^94 | 1 | H. Lifchitz |
| 10^30 | 1 | H. Lifchitz |

**Differ from the values listed on H. Lifchitz's page** (as of 15 December 2026):

| x | parity of π(x) |
|---|---|
| 2^95 | 0 |
| 2^96 | 1 |
| 10^31 | 0 |

**New** (computed twice on different machines; not yet independently confirmed):

| x | parity of π(x) |
|---|---|
| 5^41 | 1 |
| 3^61 | 1 |
| 2^97 | 1 |
| 10^32 | 0 |

## How the values were checked

- Every value was computed twice, on different machines and with different parameters: campaign A at x,
  campaign B at x − r, with the primes in (x − r, x] counted separately with PARI/GP (each one proved prime with
  `isprime`). r was drawn from a fixed seed. Both campaigns gave the same parity for all 14 values.
- The program agrees with the exact values of π(10^k) for every k ≤ 29 it was run on (OEIS A006880), with π(2^92)
  (OEIS A007053), and with the reference implementation for every x it was compared on.
- 2^96 was computed three more times with M kept modulo 2^32 (`--m32`), with the parameters of A, with those of B,
  and with the CPU walk for all small d: the three values of T_odd(2^96) agree mod 2^32 and agree with A mod 2^8.
- 10^31 was computed once more along the second path (CPU walk for all small d, `--m32`): it agrees with A mod 2^8.
- For 2^95, 2^96 and 10^31 the parities of π(⌊x^(1/k)⌋), k ≥ 2, used in the last step were checked against exact
  values of π (primecount).
- Inside every run: an end-of-block check on every GPU block, 0.1% of the GPU blocks recomputed with direct
  divisions, and M(10^j) compared with OEIS A084237. All runs behind the table ended with no block errors and no
  differences.

The run files of all these runs are in `results/runs/` (see `results/README.md`).

## Build and run

Requirements: GCC (MinGW-w64 on Windows, for example WinLibs), CMake ≥ 3.16, git, the CUDA Toolkit (tested with
12.8, 13.2 and 13.3; it must not be newer than the CUDA version supported by the driver, shown by `nvidia-smi`) and
an NVIDIA GPU; on Windows also the Visual Studio Build Tools (nvcc needs MSVC). Python 3 for the validation scripts.
On Ubuntu 24.04: `apt install build-essential cmake git python3` and the CUDA Toolkit.

All commands below run from the root of the repository (after `git clone` and `cd pi-parity`):

```sh
tools/build.sh                     # or: cmake -S . -B build -DPI_PARITY_CUDA_ARCH=sm_89 && cmake --build build
build/gpu/pi_parity run 1e24       # about 75 s on a laptop GPU (NVIDIA T500, 4 cores), 27 s on an RTX 4090
build/gpu/pi_parity --help         # options
```

The last lines of the output are

```
RESULT x=1000000000000000000000000 T mod 4 = 3, T_odd mod 2^8 = ..., parity of pi = 0, block errors = 0, ...
```

`--runfile run.json` writes a run file with the parameters, the partial sums and the checks. For long runs use
`--checkpoint FILE` (and `--resume` after an interruption), or `tools/run_queue.sh` on a remote machine.
On a new Linux machine with an NVIDIA driver, `bash tools/cloud_setup.sh` installs what is missing, builds and runs
the quick validation.

**Without a GPU.** The reference implementation is one short file that follows the formula line by line
(x up to about 10^14):

```sh
g++ -O2 -o parity_reference reference/parity_reference.cpp    # tools/build.sh also builds it as build/reference
./parity_reference 1e12            # prints: 1000000000000 0
```

**Tests.** `tools/validate.sh --quick` (6 to 10 minutes) or `tools/validate.sh` (full); `build/core_tests <section>`
and `ctest` for the CPU parts; `tools/compare_reference.py` compares the program with the reference implementation.

## Integrity of the results file

```sh
cd results
sha256sum -c RISULTATI-v1.0.sha256.txt                              # RISULTATI-v1.0.txt: OK
ots verify -f RISULTATI-v1.0.txt RISULTATI-v1.0.txt.upgraded.ots    # OpenTimestamps, Bitcoin blocks of 2026-11-29
```

`RISULTATI-v1.0.txt.upgraded.ots` is the OpenTimestamps receipt of 2026-11-29 completed with its Bitcoin
attestations (blocks 978059 and 978065, mined on 2026-11-29); the original receipt is kept unchanged next to it as
`RISULTATI-v1.0.txt.ots`. `ots verify` checks the block headers with a local Bitcoin node. Without one,
`ots --no-bitcoin verify -f RISULTATI-v1.0.txt RISULTATI-v1.0.txt.upgraded.ots` prints the Merkle root that each
block must have, to compare on any block explorer; the web verifier at opentimestamps.org does the same check. The
client is installed with `pipx install opentimestamps-client` (or `pip install` inside a virtual environment;
Ubuntu 24.04 refuses `pip install` into the system Python).

## Versions

The results were computed with version 1.0 of the program (development commit
`2a9872f5579770ee48dda479bb1d9964683e5c0b`), whose comments were in Italian and referred to internal working notes.
It is not published. Its source archive is fixed by the SHA-256 in `results/ORIGINAL-SOURCE.sha256.txt`,
time-stamped with OpenTimestamps (`results/ORIGINAL-SOURCE.tar.ots`), and is available from the author on request.

Version 1.1, in this repository, rewrites the code for readability without changing the computation. It gave
identical results, partial sums included, in every run where it was compared with version 1.0 or with the run files
of the campaigns: 10^26 (with version 1.0 on the same machine, and with the run files of A1, A2 and of the check m0
of C, the last one with the parts that depend on M compared mod 2^8), 2^92 and 5^40 (run files of A1, same cut),
2^96 with `--m32` (run file of the check c0 of C: T_odd mod 2^32 = 678934203 in both; the cut d\* differed, so the
parts that depend on it were compared by their sum); outside the table, 10^24 (with version 1.0 on the same machine,
on Windows and on Linux), 10^22 with `--m32` (with version 1.0 on the same machine, on Windows) and 10^27, 10^28,
10^29 (the validation run files of version 1.0 with a fixed cut, `results/runs/V/*-dstar*`). The other values of the
table were computed with version 1.0 only.

## Limits

- x ≤ 2^107: up to there every intermediate value fits its word size with a margin; the conditions are checked at
  run time (see `docs/METHOD.md`, section 5). The program refuses larger x.
- Hardware used for the results: rented machines with an NVIDIA GeForce RTX 4090 and 24-61 threads of an AMD EPYC
  CPU; development on a laptop with an NVIDIA T500.
- Indicative times on such a rented machine (RTX 4090, 30 threads): 2^92 6 min, 2^97 32 min, 10^30 1.4 h,
  10^31 4.5 h, 10^32 14-15 h. Memory: up to about 8 GB (13 GB with `--m32`).

## Method

`docs/METHOD.md` describes the identities and the program. In short: T(x) = Σ_{n ≤ x} 2^ω(n) satisfies
T(x) ≡ 1 + 2Π(x) (mod 4), where Π counts prime powers, and π(x) follows from Π(x) and the parities of π at the
roots ⌊x^(1/k)⌋. T(x) is computed from T(x) = Σ_d μ(d) D(x/d²), with the terms of large d regrouped through the
Mertens function. For each small d, D_odd(y), the number of pairs of odd a, b with ab ≤ y = x/d², is summed over
the odd columns a ≤ √y: on the GPU with a division-free recurrence for a ≥ 2y^(1/3) and with quotients estimated
in floating point and corrected in integer arithmetic for y^(1/3)/64 ≤ a < 2y^(1/3), and on the CPU for the
smaller a. The smallest d (below a cut d\*) are computed instead on the CPU with Sladkey's walk, except those with
y above the threshold `--ymax-walk` (default 2^93), which stay on the GPU; the Mertens values and the rest of the
sum come from one segmented sieve on the CPU.

A paper on the method is in preparation.

## Acknowledgements and references

- H. Lifchitz, *Quick computation of the parity of π(x)*, 1998 (corrected 2001),
  http://www.primenumbers.net/Henri/us/ParPius.htm: computing the parity of π(x) without listing the primes; his
  published parities are used for comparison.
- T. Tao, E. Croot III, H. Helfgott, *Deterministic methods to find primes*, Math. Comp. 81 (2012), and the
  Polymath4 project (arXiv:1009.3956).
- R. Sladkey, *A successive approximation algorithm for computing the divisor summatory function*,
  arXiv:1206.3369: the walk along the hyperbola and the division-free recurrence.
- J. Pawlewicz, *Counting square-free numbers*, arXiv:1107.4890: the closure ⌊t_n/k⌋ = t_{nk²} used for the
  Mertens values.
- K. Walisch, *primecount* (https://github.com/kimwalisch/primecount): exact values of π for the checks.
- The PARI Group, *PARI/GP* (https://pari.math.u-bordeaux.fr): the counts of primes in the shifts of campaign B.
- OEIS A006880, A007053, A084237 (data in `data/oeis/`).

The code was written with Claude Opus 5.5 (Anthropic), under the author's direction.

## License and citation

Author: Giovanni Carrubba. MIT license (`LICENSE`). To cite this work, see `CITATION.cff`.
