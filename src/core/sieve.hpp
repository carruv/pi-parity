// Sieves: small primes, the Möbius function μ and the divisor function τ on a segment, a table of the Mertens
// function M(t) = Σ_{n ≤ t} μ(n). No primality test is used anywhere: only sieves.
#pragma once
#include <omp.h>

#include <algorithm>
#include <vector>

#include "int_math.hpp"

namespace pp {

// All primes p <= n (sieve of Eratosthenes).
inline std::vector<u32> primes_up_to(u64 n) {
  std::vector<u32> primes;
  if (n < 2) return primes;
  std::vector<u8> composite(n + 1, 0);
  for (u64 i = 2; i <= n; ++i) {
    if (composite[i]) continue;
    primes.push_back((u32)i);
    for (u64 j = i * i; j <= n; j += i) composite[j] = 1;
  }
  return primes;
}

// μ(n) for n in [lo, hi), written to mu[n - lo]. `primes` must contain every prime <= sqrt(hi - 1).
// `product` is a work buffer of length >= hi - lo: it accumulates the product of the distinct primes p <= sqrt(n)
// dividing n; if that product is not n, n has exactly one more prime factor (> sqrt(n)), which flips the sign.
// Types: n < 2^64; the product of distinct prime divisors of n divides n, so it never exceeds n.
inline void mobius_segment(u64 lo, u64 hi, const std::vector<u32>& primes, signed char* mu, u64* product) {
  const u64 len = hi - lo;
  for (u64 i = 0; i < len; ++i) {
    mu[i] = 1;
    product[i] = 1;
  }
  for (u32 p32 : primes) {
    const u64 p = p32, p2 = p * p;
    if (p2 > hi - 1) break;
    for (u64 m = (lo + p - 1) / p * p; m < hi; m += p) {
      mu[m - lo] = -mu[m - lo];
      product[m - lo] *= p;
    }
    for (u64 m = (lo + p2 - 1) / p2 * p2; m < hi; m += p2) mu[m - lo] = 0;
  }
  for (u64 i = 0; i < len; ++i) {
    const u64 n = lo + i;
    if (n == 0) {
      mu[i] = 0;
      continue;
    }
    if (mu[i] && product[i] != n) mu[i] = -mu[i];  // one prime factor > sqrt(n) is left
  }
}

// τ(n) (number of divisors) for n in [lo, hi), lo >= 1, written to count[n - lo]:
// τ(n) = 2 #{i <= sqrt(n) : i | n} - [n is a square]. τ(n) < 2^32 for every n < 2^64.
inline void divisor_count_segment(u64 lo, u64 hi, u32* count) {
  const u64 len = hi - lo;
  std::fill(count, count + len, 0u);
  const u64 r = isqrt(hi - 1);
  for (u64 i = 1; i <= r; ++i) {
    const u64 start = std::max(lo, i * i);
    for (u64 m = (start + i - 1) / i * i; m < hi; m += i) count[m - lo] += 2;
    const u64 square = i * i;
    if (square >= lo && square < hi) count[square - lo] -= 1;
  }
}

// Value of an entry of a Mertens table as an unsigned 64-bit number (two's complement). The table type MT is
// either uint8_t (M mod 2^8: enough for T mod 4, which needs only the low bits) or int32_t (exact; |M(t)| < 2^31 for
// every t in range). Sums of such values taken mod 2^64 are exact modulo 2^8 or 2^32 respectively.
template <class MT>
inline u64 mertens_value(MT v) {
  return (u64)(i64)v;
}

// M(t) for t = 0..L (segmented sieve of μ, in parallel; the segments are added up in a second pass).
template <class MT>
std::vector<MT> mertens_table(u64 L) {
  std::vector<MT> M(L + 1);
  M[0] = 0;
  if (L == 0) return M;
  const auto primes = primes_up_to(isqrt(L) + 1);
  const u64 SEGMENT = std::min<u64>(1 << 16, L);
  const u64 num_segments = (L + SEGMENT - 1) / SEGMENT;  // segments of [1, L]
  std::vector<i64> segment_sum(num_segments, 0);
#pragma omp parallel
  {
    std::vector<signed char> mu(SEGMENT);
    std::vector<u64> product(SEGMENT);
#pragma omp for schedule(dynamic, 4)
    for (u64 s = 0; s < num_segments; ++s) {
      const u64 lo = 1 + s * SEGMENT, hi = std::min(L + 1, lo + SEGMENT);
      mobius_segment(lo, hi, primes, mu.data(), product.data());
      i64 sum = 0;
      for (u64 n = lo; n < hi; ++n) {
        sum += mu[n - lo];
        M[n] = (MT)sum;
      }
      segment_sum[s] = sum;
    }
  }
  std::vector<i64> offset(num_segments, 0);
  for (u64 s = 1; s < num_segments; ++s) offset[s] = offset[s - 1] + segment_sum[s - 1];
#pragma omp parallel for schedule(static)
  for (u64 s = 1; s < num_segments; ++s) {
    const u64 lo = 1 + s * SEGMENT, hi = std::min(L + 1, lo + SEGMENT);
    for (u64 n = lo; n < hi; ++n) M[n] = (MT)((i64)M[n] + offset[s]);
  }
  return M;
}

}  // namespace pp
