// CPU algorithm for T(x) and the parity of π(x) ("grouped-S"). Used by the GPU program for the roots ⌊x^(1/k)⌋,
// k >= 2 (all <= sqrt(x) < 2^54), and by the tests. See docs/METHOD.md for the identities.
//
//   T(x) = Σ_{n ≤ x} 2^ω(n) = Σ_{d ≤ sqrt x} μ(d) D(x/d²)                      (ω(n) = number of distinct primes of n)
//   T(x) ≡ 1 + 2 Π(x)  (mod 4),        Π(x) = number of prime powers p^k <= x, k >= 1
//   π(x) ≡ Π(x) - Σ_{k ≥ 2} π(⌊x^(1/k)⌋)  (mod 2)
//
// Grouping: for a parameter z, the terms with d > z are regrouped by u = ⌊x/d²⌋ (Dirichlet hyperbola in (d, u)):
//   T(x) = Σ_{d ≤ z} μ(d) D(x/d²) + Σ_{u ≤ U} τ(u) M(⌊sqrt(x/u)⌋) - D(U) M(z),       U = ⌊x/(z+1)²⌋.
// The values M(t) are needed only at the points t_n = ⌊sqrt(x/n)⌋. Since ⌊t_n/k⌋ = t_{nk²}, the set
// S = {t_n} is closed under t -> ⌊t/k⌋, and M on S follows from the recursion
//   M(t) = 1 - Σ_{k ≥ 2} M(⌊t/k⌋)
// with a sieved table of M only up to L ~ x^(2/5).
#pragma once
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "divisor_sum.hpp"
#include "int_math.hpp"
#include "sieve.hpp"

namespace pp {

template <class A>
inline void add_atomically(A& total, const A& v) {
#pragma omp critical(pp_accumulate)
  total += v;
}

// T(x) = Σ_{d ≤ sqrt x} μ(d) D(x/d²), one D per square-free d, D by the hyperbola method.
// The plain formula, used for x < 64 and as a reference in the tests (x up to ~1e14).
template <class A>
A T_direct(u128 x) {
  if (x == 0) return 0;
  const u64 r = isqrt(x);
  constexpr u64 MAX_ROOT = 1ULL << 32;  // the sieve of μ up to sqrt(x) is held in memory
  if (r > MAX_ROOT) throw std::invalid_argument("T_direct: x too large for the plain formula");
  const auto primes = primes_up_to(isqrt(r) + 1);
  std::vector<signed char> mu(r + 1);
  {
    std::vector<u64> product(r + 1);
    mobius_segment(1, r + 1, primes, mu.data() + 1, product.data());
  }
  A total = 0;
#pragma omp parallel
  {
    A sum = 0;
#pragma omp for schedule(dynamic, 64) nowait
    for (u64 d = 1; d <= r; ++d) {
      if (!mu[d]) continue;
      const A v = D_hyperbola<A>(x / ((u128)d * d));
      sum += mu[d] > 0 ? v : (A)0 - v;
    }
    add_atomically(total, sum);
  }
  return total;
}

// big_M[n] = M(t_n), t_n = ⌊sqrt(x/n)⌋, for 1 <= n <= N0 = ⌊x/(L+1)²⌋ (that is, for t_n > L), by the recursion
//   M(t) = 1 - Σ_{k=2..K} M(⌊t/k⌋) - Σ_{q ≤ s} M(q) (⌊t/q⌋ - ⌊t/(q+1)⌋),   s = ⌊sqrt t⌋,  K = ⌊t/(s+1)⌋,
// where ⌊t_n/k⌋ = t_{nk²} is read from big_M when it is > L and from the table small_M otherwise. Values are
// computed by levels (N0/4, N0], (N0/16, N0/4], ...: the entries of a level depend only on indices >= 4n.
template <class MT>
void mertens_on_points(u128 x, u64 L, const std::vector<MT>& small_M, std::vector<MT>& big_M, u64 N0) {
  u64 level_hi = N0;
  while (level_hi >= 1) {
    const u64 level_lo = level_hi / 4;
#pragma omp parallel for schedule(dynamic, 1)
    for (u64 n = level_lo + 1; n <= level_hi; ++n) {
      const u64 t = isqrt(div_u128_u64(x, n));
      const u64 s = isqrt(t);
      const u64 K = t / (s + 1);
      u64 m = 1;
      for (u64 k = 2; k <= K; ++k) {
        const u64 q = t / k;
        m -= q > L ? mertens_value(big_M[n * k * k]) : mertens_value(small_M[q]);
      }
      for (u64 q = 1; q <= s; ++q) m -= mertens_value(small_M[q]) * (t / q - t / (q + 1));
      big_M[n] = (MT)(i64)m;
    }
    level_hi = level_lo;
  }
}

// T(x) by the grouped formula. A = accumulator (u64: T mod 2^64; u128: exact), MT = type of the M tables (u8 is
// enough for T mod 4). z and L are chosen for speed only: the value of T does not depend on them (the tests pass
// random z_choice and L_choice to check this; 0 = automatic).
template <class A, class MT>
A T_grouped(u128 x, u64 z_choice = 0, u64 L_choice = 0) {
  if (x < 64) return T_direct<A>(x);
  const u64 r = isqrt(x);
  const long double lx = (long double)x;
  // default z: an empirical choice; any z in [1, sqrt x] gives the same T
  u64 z = z_choice ? z_choice : (u64)std::max(1.0L, 0.0375L * powl(lx, 2.0L / 7) * powl(logl(lx), 0.7728L));
  z = std::min(z, r);
  u64 L = L_choice ? L_choice : (u64)powl(lx, 0.4L);
  // memory of the table of M: 1 byte (mod 2^8) or 4 bytes (exact) per value
  if (!L_choice) L = std::min<u64>(L, sizeof(MT) == 1 ? 8000000000ULL : 1500000000ULL);
  L = std::max({L, z, iroot(x, 4) + 2, (u64)1000});
  L = std::min(L, r);
  const u64 U = (u64)(x / ((u128)(z + 1) * (z + 1)));
  const u64 N0 = (u64)(x / ((u128)(L + 1) * (L + 1)));

  const std::vector<MT> small_M = mertens_table<MT>(L);
  std::vector<MT> big_M(N0 + 1);
  mertens_on_points(x, L, small_M, big_M, N0);

  // direct part: d <= z (μ(d) = M(d) - M(d-1))
  A direct = 0;
#pragma omp parallel
  {
    A sum = 0;
#pragma omp for schedule(dynamic, 1) nowait
    for (u64 d = 1; d <= z; ++d) {
      const int mu = (int)(signed char)(u8)(mertens_value(small_M[d]) - mertens_value(small_M[d - 1]));
      if (!mu) continue;
      const A v = D_walk<A>(div_u128_u64(x, d * d));  // d <= z < 2^32
      sum += mu > 0 ? v : (A)0 - v;
    }
    add_atomically(direct, sum);
  }

  // tail: Σ_{u ≤ U} τ(u) M(t_u); for u > N0 the values t_u <= L come in runs of equal t
  A tail = 0;
  const u64 SEGMENT = std::max<u64>(1, std::min<u64>(1 << 16, U));
  const u64 num_segments = U ? (U - 1) / SEGMENT + 1 : 0;
#pragma omp parallel
  {
    A sum = 0;
    std::vector<u32> tau(SEGMENT);
#pragma omp for schedule(dynamic, 1) nowait
    for (u64 s = 0; s < num_segments; ++s) {
      const u64 lo = 1 + s * SEGMENT, hi = std::min(U + 1, lo + SEGMENT);
      divisor_count_segment(lo, hi, tau.data());
      u64 u = lo;
      for (; u < hi && u <= N0; ++u) sum += (A)tau[u - lo] * (A)(i128)(i64)mertens_value(big_M[u]);
      while (u < hi) {
        const u64 t = isqrt(div_u128_u64(x, u));
        const u128 last_u = x / ((u128)t * t);  // last u with t_u = t
        const u64 end = (u64)std::min<u128>(last_u, hi - 1);
        u64 tau_sum = 0;
        for (u64 v = u; v <= end; ++v) tau_sum += tau[v - lo];
        sum += (A)tau_sum * (A)(i128)(i64)mertens_value(small_M[t]);
        u = end + 1;
      }
    }
    add_atomically(tail, sum);
  }
  const A DU = D_walk<A>(U);
  const A Mz = (A)(i128)(i64)mertens_value(small_M[z]);
  return direct + tail - DU * Mz;
}

inline u64 T_mod4(u128 x) { return T_grouped<u64, u8>(x) & 3; }
inline i128 T_exact(u128 x) { return (i128)T_grouped<u128, std::int32_t>(x); }

// Parity of π(x): from T(x) mod 4 and, recursively, the parities of π(⌊x^(1/k)⌋), k >= 2, all with the same
// formula (no table of primes).
inline int pi_parity(u128 x) {
  if (x < 2) return 0;
  const u64 t4 = T_mod4(x);
  if (!(t4 & 1)) throw std::logic_error("T(x) is even: the identity T = 1 + 2 Pi (mod 4) is violated");
  int parity = (int)((t4 >> 1) & 1);
  for (int k = 2;; ++k) {
    const u64 root = iroot(x, k);
    if (root < 2) break;
    parity ^= pi_parity(root);
  }
  return parity;
}

}  // namespace pp
