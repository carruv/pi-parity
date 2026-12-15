# Method

This page describes what the program computes and how, at the level of formulas and program structure. Source
files are named where each part is implemented.

## 1. The identities

Let ω(n) be the number of distinct prime factors of n, τ(n) the number of divisors, μ the Möbius function,
M(t) = Σ_{n ≤ t} μ(n) the Mertens function, and

  T(x) = Σ_{n ≤ x} 2^ω(n).

**Parity from T.** 2^ω(n) equals 1 for n = 1, 2 for a prime power p^k (k ≥ 1), and is a multiple of 4 otherwise.
Hence

  T(x) ≡ 1 + 2 Π(x)  (mod 4),   Π(x) = #{p^k ≤ x : p prime, k ≥ 1}.

The prime powers p^k ≤ x with k ≥ 2 are the primes p ≤ x^(1/k), so

  π(x) ≡ Π(x) − Σ_{k ≥ 2} π(⌊x^(1/k)⌋)  (mod 2).

Computing the parity of π(x) in this way, without listing the primes, goes back to H. Lifchitz, *Quick computation
of the parity of π(x)* (1998, corrected 2001); the connection between divisor counts mod 4 and the parity of π is
also the starting point of the parity result of the Polymath4 project (T. Tao, E. Croot III, H. Helfgott,
*Deterministic methods to find primes*, Math. Comp. 81 (2012)).

**T as a sum over squares.** Since 2^ω = μ² ∗ 1 (Dirichlet convolution) and μ² = Σ_{d² | n} μ(d),

  T(x) = Σ_{d ≤ √x} μ(d) D(⌊x/d²⌋),   D(y) = Σ_{n ≤ y} τ(n) = #{(a, b) : ab ≤ y}.

This plain formula is what `reference/parity_reference.cpp` evaluates, with D by the hyperbola method
D(y) = 2 Σ_{i ≤ √y} ⌊y/i⌋ − ⌊√y⌋².

**Grouping.** For a parameter z, the terms with d > z are regrouped by u = ⌊x/d²⌋ (Dirichlet hyperbola in the
variables d and u):

  T(x) = Σ_{d ≤ z} μ(d) D(x/d²) + Σ_{u ≤ U} τ(u) M(t_u) − D(U) M(z),   U = ⌊x/(z+1)²⌋,  t_u = ⌊√(x/u)⌋.

The value of T does not depend on z; z only moves work between the two sums.

**Mertens on the points t_n.** All values of M that are needed lie on S = {t_n = ⌊√(x/n)⌋}. Since
⌊t_n/k⌋ = t_{nk²}, S is closed under t ↦ ⌊t/k⌋, and on S the recursion

  M(t) = 1 − Σ_{k ≥ 2} M(⌊t/k⌋)

(written with the k > √t terms grouped by the value of ⌊t/k⌋) gives every M(t_n) from a sieved table of M up to
L ≈ x^(2/5). This closure is equation (10) of J. Pawlewicz, *Counting square-free numbers* (arXiv:1107.4890).

**D by a walk.** For the terms d ≤ z, D(y) is computed by R. Sladkey's walk along the hyperbola (*A successive
approximation algorithm for computing the divisor summatory function*, arXiv:1206.3369): the lattice points under
ab = y are counted by convex polygons, following the boundary with slopes from the Stern–Brocot tree.

`src/core/grouped_s.hpp` implements this CPU algorithm ("grouped-S"); the GPU program uses it for the roots
⌊x^(1/k)⌋, k ≥ 2, which are all below 2^54.

## 2. The odd-only form

The GPU program works with odd numbers only. With T_odd(x) = Σ_{m odd ≤ x} 2^ω(m):

  T(x) ≡ T_odd(x) + 2⌊log₂ x⌋  (mod 4)

because, writing n = 2^j m with m odd, T(x) = T_odd(x) + 2 Σ_{j ≥ 1} T_odd(x/2^j), and 2·T_odd(y) ≡ 2 (mod 4) for every
y ≥ 1 (T_odd(y) is odd for the same reason as T); there are ⌊log₂ x⌋ values of j ≥ 1 with x/2^j ≥ 1. The same
grouping as above gives

  T_odd(x) = Σ_{d odd ≤ z} μ(d) D_odd(x/d²) + Σ_{u odd ≤ U} τ(u) M'(t_u) − D_odd(U) M'(z),

  M'(t) = Σ_{d odd ≤ t} μ(d) = Σ_{k ≥ 0} M(⌊t/2^k⌋),
  D_odd(y) = #{(a, b) odd : ab ≤ y} = 2 Σ_{a odd ≤ s} ⌊(⌊y/a⌋ + 1)/2⌋ − ⌊(s+1)/2⌋²,   s = ⌊√y⌋.

T_odd is computed modulo 2^8 (M is kept mod 2^8), which is more than enough for T mod 4; with `--m32` M is kept mod
2^32 and T_odd is exact mod 2^32, which lets runs with different parameters be compared on 32 bits.
`src/core/odd_wheel.hpp` holds these formulas and the CPU versions of the building blocks.

## 3. The program

`src/pipeline/pipeline.hpp` gives the overview; the parts are:

**Zones of d.** The direct part d ≤ z (d odd, μ(d) ≠ 0) is split by the size of y = x/d²:

| range of d | y | computed by |
|---|---|---|
| d < d_large_end | y > ymax_walk (default 2^93) | GPU, 64-bit kernels |
| zone A: d < d\* | | CPU walk `D_odd_walk`, one d per thread |
| zone B: d\* ≤ d < d0 | y ≥ 2^60 | GPU, 64-bit kernels |
| zone C: d0 ≤ d ≤ z | y < 2^60 | GPU, 32-bit kernels |

The cut d\* is dynamic: the CPU walks take d upwards, the GPU takes zone B downwards, and they stop where they meet.
`--dstar D` fixes it; then every partial sum is the same on every machine. The CPU walk sums the rows below
max(y^(1/3), y/2^62) with one division each (to keep its coordinates in 64 bits); above y = 2^93 the second bound is
the larger one, and such d go to the GPU (`--ymax-walk`).

**GPU blocks.** For a d on the GPU the columns a (odd, a ≤ s) are split as follows:
- a ≥ a_min, where a_min is the smallest odd a with a³ ≥ 8y: the **division-free recurrence** below, kernels `k32`
  (y < 2^60, 32-bit state) and `k64` (64-bit state);
- a_s ≤ a < a_min, a_s ≈ y^(1/3)/64: the **small-quotient** kernels `pdiv32` and `pdiv64`, where q = ⌊f/a⌋ < 2^22
  is estimated in single-precision floating point and corrected with exact integer steps;
- a < a_s, and the term −⌊(s+1)/2⌋²: on the CPU ("CPU parts", `cpu_part`).

The columns go out in blocks of `block_length` consecutive odd a (one CUDA thread per block), in batches of `batch`
blocks per launch, alternating between two buffers so that the CPU prepares one batch while the GPU runs the other
(`src/pipeline/gpu_feeder.cpp`, kernels in `src/gpu/gpu_kernels.cu`).

**The division-free recurrence** (Sladkey, arXiv:1206.3369, §5, Algorithm 3, here with step 2 over odd a). For a
going down by 2, with β(a) = ⌊y/a⌋ and ε(a) = y mod a, the state before the step for a holds ε = ε(a+2),
β = β(a+2), δ1 = β(a+2) − β(a+4) and γ = 2β(a+2) − a·δ1. Then

  f = ε + γ + a = y − (β(a+2) + δ1 − 1)·a,
  δ2 = ⌊f/a⌋ − 1 = [f ≥ 2a] + [f ≥ 3a] − [f < a]   (valid for 0 ≤ f < 4a, which holds for a ≥ a_min),
  ε ← f − (δ2+1)·a,  δ1 ← δ1 + δ2,  γ ← γ + 4δ1 − δ2·a,  β ← β + δ1,  acc ← acc + β + (β & 1).

The block returns acc = Σ 2⌊(β+1)/2⌋ (mod 2^32) and the final β and ε.

**Mertens sweep and tail** (`src/core/mertens_sweep.hpp`). One segmented sieve of μ over [1, L2], L2 = c·x^(2/5),
runs on the CPU while the GPU works. It produces M and M' on the fly and, from them: the values M(⌊t_n/k⌋) ≤ L2
needed by the recursion for the large t_n ("requests", collected as the sweep passes their argument), single values
("point requests", among them M'(z)), and the whole tail Σ_{u odd ≤ U} τ(u) M'(t_u), with τ from a second
segmented sieve. At the end the large values M(t_n), t_n > L2, follow from the recursion ("phase B").

**Final assembly** (`pipeline.cpp`). T_odd = walk + GPU + CPU parts + tail − D_odd(U)·M'(z) (mod 2^8 or 2^32);
T mod 4 = T_odd + 2⌊log₂ x⌋; Π(x) mod 2 = bit 1 of T mod 4; the parities of π(⌊x^(1/k)⌋), k ≥ 2, come from the CPU
algorithm, and their sum gives the parity of π(x).

## 4. Checks inside every run

- **End of block**: every GPU block must end with β = ⌊y/a_lo⌋ (mod 2^32) and ε = y mod a_lo, checked on the CPU with
  one division. A block that fails is recomputed on the CPU and counted (`block_errors`, exit status 7).
- **Recheck**: a fraction of the GPU blocks (default 0.1%), chosen from a seed written to the run file, is
  recomputed with one division per term (`recheck_differences`, exit status 10).
- **M(10^j)**: the sweep computes M(10^j) for every 10^j ≤ L2 and compares it mod 256 with OEIS A084237 (exit status 9).
- **T odd**: T(x) must be odd (exit status 6).
- **Limits**: the word-size conditions below are asserted for every d and every block, also in release builds
  (exit status 8).

## 5. Word-size limits

x is limited to 2^107 ≈ 1.6·10^32. Up to there:

| quantity | bound | type |
|---|---|---|
| f in `k32` | 0 ≤ f < 4a ≤ 2^32 − 4 (a odd, a < 2^30; checked for every block) | 32-bit |
| f in `k64` | f < 4a ≤ 4√y ≤ 2^55.5 | 64-bit |
| f in `pdiv64` | f ≤ 8y/a_s² + 2a_min ≤ 2^50.7 (checked for every d) | 64-bit |
| f in `pdiv32` | 8y/a_lo² + 1 + 5a_hi < 2^32 (checked for every block; otherwise `pdiv64`) | 32-bit |
| q = ⌊f/a⌋ in the small-quotient kernels | < 2^22 (a ≥ y^(1/3)/64), so the float32 estimate is within a few units | |
| a_min³ in `recurrence_threshold` | ≈ 8y < 2^111 | 128-bit |
| coordinates of the CPU walk | 2i+1 < 2^63, thanks to the direct rows below y/2^62 | 64-bit |
| k in the sweep requests | ≤ 2^26.75 | 32-bit |
| U, L2, request counts, n ≤ N0s | < 2^64 | 64-bit |
| products in the walk's slope test | (2i+1)²·dy and y·dx | 192-bit (`product_at_least`) |

All sums are taken mod 2^64 and are meaningful mod 2^8 (or 2^32 with `--m32`).

## 6. Abbreviations used in the code and in the run files

| name | meaning |
|---|---|
| z, zk | end of the direct part, z = ⌊zk·x^(2/7)⌋ |
| U | ⌊x/(z+1)²⌋, end of the tail |
| L2, c | end of the Mertens sweep, L2 = ⌊c·x^(2/5)⌋ |
| N0s | ⌊x/(L2+1)²⌋: the n with t_n > L2 |
| d0 | smallest d with x/d² < 2^60 |
| d\*, dstar | cut between CPU walk (d < d\*) and GPU (d ≥ d\*) in zone B |
| d_large_end | smallest d with x/d² ≤ ymax_walk |
| a_min, a_s | thresholds of the division-free and of the small-quotient kernels |
| k32, k64 | division-free kernels with 32-bit and 64-bit state |
| pdiv32, pdiv64 | small-quotient ("partial division") kernels |
| M' (M_odd) | Mertens function over odd numbers |
| CPU parts | columns a < a_s and the term −⌊(s+1)/2⌋² of each d on the GPU |
