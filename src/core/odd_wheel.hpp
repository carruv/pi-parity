// The odd-only form of the formula (the "wheel" on 2) and the CPU versions of its building blocks.
//
//   T(x) ≡ T_odd(x) + 2⌊log2 x⌋  (mod 4),    T_odd(x) = Σ_{m odd ≤ x} 2^ω(m)
//   T_odd(x) = Σ_{d odd ≤ z} μ(d) D_odd(x/d²) + Σ_{u odd ≤ U} τ(u) M'(⌊sqrt(x/u)⌋) - D_odd(U) M'(z),
//   U = ⌊x/(z+1)²⌋,   M'(t) = Σ_{d odd ≤ t} μ(d) = Σ_{k ≥ 0} M(⌊t/2^k⌋)
//   D_odd(y) = #{(a, b) odd : ab <= y} = 2 Σ_{a odd ≤ s} ⌊(⌊y/a⌋ + 1)/2⌋ - ⌊(s+1)/2⌋²,   s = ⌊sqrt y⌋
//
// D_odd(y) is computed three ways:
//   - D_odd_by_division: the column sum above, one division per column (reference, small y);
//   - D_odd_walk: Sladkey's walk along the hyperbola (2i+1)(2j+1) = y (CPU, small d);
//   - the division-free recurrence of block_recurrence32/64 below, run on the GPU (large d).
#pragma once
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "int_math.hpp"

namespace pp {

// #{b odd : ab <= y} = ⌊(⌊y/a⌋ + 1)/2⌋, the contribution of column a.
inline u128 odd_column_count(u128 y, u64 a) { return (div_u128_u64(y, a) + 1) >> 1; }

// D_odd(y) mod 2^64 by the column sum: one division per column.
inline u64 D_odd_by_division(u128 y) {
  if (y == 0) return 0;
  const u64 s = isqrt(y), h = (s + 1) / 2;
  u64 sum = 0;
  for (u64 a = 1; a <= s; a += 2) sum += (u64)odd_column_count(y, a);
  return 2 * sum - h * h;
}

// D_odd(y) mod 2^64 by Sladkey's walk on the odd hyperbola (2i+1)(2j+1) <= y, coordinates (i, j) >= 0.
// Same structure as D_walk (divisor_sum.hpp) with outside(i, j) = (2i+1)(2j+1) > y and the slope of the curve
// j(i) = (y/(2i+1) - 1)/2 equal to -y/(2i+1)²: cut(i, dx, dy) = (2i+1)² dy >= y dx. The sum is taken by rows j:
// row j holds max_i(j) + 1 points.
// The walk stops at row w = max(y^(1/3), y / 2^shift); the rows below w are summed with one division each. The
// bound y / 2^shift keeps 2i+1 < 2^63 inside the walk (i <= y / (2w+1)), so that every coordinate fits in 64 bits.
// For y > 2^93 the bound y / 2^62 is the larger one and the direct rows are most of the work: the pipeline sends
// such d to the GPU (--ymax-walk). `shift` < 62 is used only by the tests, to exercise the direct rows on small y.
inline u64 D_odd_walk(u128 y, u64* steps = nullptr, int shift = 62) {
  constexpr u128 SMALL = 1u << 16;  // below this the column sum is faster
  if (y < SMALL) return D_odd_by_division(y);
  const u64 s = isqrt(y), h = (s + 1) / 2;  // rows j = 0..h-1 (b = 2j+1 <= s)
  u64 w = iroot(y, 3);
  const u128 direct_rows = y >> shift;
  if (direct_rows > w) w = (u64)direct_rows;
  auto row_max = [y](u64 j) -> u128 { return (div_u128_u64(y, 2 * j + 1) - 1) >> 1; };  // max_i(j), needs 2j+1 <= y
  auto outside = [y](u64 i, u64 j) { return (u128)(2 * i + 1) * (2 * j + 1) > y; };
  auto cut = [y](u64 i, u64 dx, u64 dy) {
    const u128 X = 2 * (u128)i + 1;
    return product_at_least(X * X, dy, y, dx);
  };
  // start: column i0 = max_i(h-1), j = first row outside the region in that column (>= h)
  u64 i = (u64)row_max(h - 1);
  u64 j = (u64)(((div_u128_u64(y, 2 * i + 1) - 1) >> 1) + 1);
  u128 sum = 0;  // Σ_{w ≤ row < j} max_i(row)   (rows done by the walk)
  std::vector<std::pair<u64, u64>> stack;
  stack.reserve(256);
  stack.emplace_back(1, 0);
  stack.emplace_back(1, 1);
  u64 iterations = 0;
  const u64 j_start = j;
  while (true) {
    auto [dx, dy] = stack.back();
    stack.pop_back();
    while (outside(i + dx, j - dy)) {
      ++iterations;
      sum += (u128)i * dy + (u128)(dy + 1) * (dx - 1) / 2;
      i += dx;
      j -= dy;
    }
    if (j <= w) break;
    u64 mx = dx, my = dy;
    while (true) {
      ++iterations;
      std::tie(dx, dy) = stack.back();
      if (outside(i + dx, j - dy)) break;
      mx = dx;
      my = dy;
      stack.pop_back();
    }
    while (true) {
      ++iterations;
      const u64 nx = dx + mx, ny = dy + my;
      if (outside(i + nx, j - ny)) {
        stack.emplace_back(dx = nx, dy = ny);
      } else {
        if (cut(i + nx, dx, dy)) break;
        mx = nx;
        my = ny;
      }
    }
  }
  for (u64 row = 0; row < j; ++row) sum += row_max(row);  // rows 0..j-1, directly
  // sum = Σ_{row < j_start} max_i(row); wanted: Σ_{row < h} (max_i(row) + 1): remove rows h..j_start-1
  for (u64 row = h; row < j_start; ++row) sum -= row_max(row);
  sum += h;
  if (steps) *steps = iterations;
  return (u64)(2 * sum) - h * h;
}

// ---------------------------------------------------------------------------------------------------------------
// Division-free recurrence over a block of consecutive odd a (the GPU kernels run the same loop).
//
// For fixed y and odd a going DOWN in steps of 2 (a = a_hi, a_hi - 2, ..., a_lo), let β(a) = ⌊y/a⌋ and
// ε(a) = y mod a. Before the step for a the state holds ε = ε(a+2), β = β(a+2), δ1 = β(a+2) - β(a+4) and
// γ = 2β(a+2) - a·δ1. One step is
//   f  = ε + γ + a  = y - (β(a+2) + δ1 - 1)·a   (y minus a times the linear prediction of β(a), minus one)
//   δ2 = ⌊f / a⌋ - 1                             (= β(a) - β(a+2) - δ1, the second difference of β)
//   ε <- f - (δ2 + 1)·a = ε(a),  δ1 <- δ1 + δ2,  γ <- γ + 4δ1 - δ2·a,  β <- β + δ1
// For a >= a_min (a³ >= 8y) the second difference satisfies -1 <= δ2 <= 2, that is 0 <= f < 4a, so
// δ2 = [f >= 2a] + [f >= 3a] - [f < a] needs three comparisons and no division.
// and the column contribution 2⌊(β+1)/2⌋ = β + (β & 1) is added to `acc`. δ2 is found by three comparisons,
// with no division. The state is kept modulo 2^32 (y < 2^60) or with 64-bit ε, γ, δ1, a (larger y); every value
// that is compared (f, a, 2a, 3a) is a true non-negative integer below the word size (see the limits in
// docs/METHOD.md), so the wrap-around of β and acc mod 2^32 does not affect the comparisons.
// At the end of a block β = ⌊y/a_lo⌋ and ε = y mod a_lo: the pipeline checks both on every GPU block.

struct BlockResult {
  u32 acc;   // Σ over the block of β + (β & 1), mod 2^32
  u32 beta;  // final β = ⌊y / a_lo⌋ mod 2^32
  u64 eps;   // final ε = y mod a_lo
};

// Block with y < 2^60 and a_hi < 2^30 (32-bit state; f < 4a < 2^32).
inline BlockResult block_recurrence32(u64 y, u32 a_hi, u32 a_lo) {
  const u64 a2 = a_hi + 2ULL, a4 = a_hi + 4ULL, b2 = y / a2, b4 = y / a4;
  u32 eps = (u32)(y - b2 * a2), d1 = (u32)(b2 - b4), beta = (u32)b2, gam = 2u * beta - a_hi * d1, acc = 0;
  for (u32 a = a_hi;; a -= 2) {
    const u32 f = eps + gam + a;
    const u32 d2 = (u32)(f >= 2 * a) + (u32)(f >= 3 * a) - (u32)(f < a);
    const u32 t = d2 * a;
    eps = f - a - t;
    d1 += d2;
    gam += 4u * d1 - t;
    beta += d1;
    acc += beta + (beta & 1u);
    if (a == a_lo) break;
  }
  return {acc, beta, eps};
}

// Starting state for a 64-bit block (computed on the host and passed to the GPU): the values at a_hi + 2, a_hi + 4.
struct BlockStart64 {
  u64 eps, gam, d1;
  u32 beta;
};
inline BlockStart64 block_start64(u128 y, u64 a_hi) {
  const u128 a2 = a_hi + 2, a4 = a_hi + 4, b2 = y / a2, b4 = y / a4;
  BlockStart64 s;
  s.eps = (u64)(y - b2 * a2);
  s.d1 = (u64)(b2 - b4);
  s.gam = 2 * (u64)b2 - a_hi * s.d1;  // mod 2^64; only γ + ε + a (= f) must be exact, and it is < 2^63
  s.beta = (u32)(u64)b2;
  return s;
}

// Block with y >= 2^60 and a_hi < 2^61 (64-bit ε, γ, δ1, a; f < 4a < 2^63).
inline BlockResult block_recurrence64(u128 y, u64 a_hi, u64 a_lo) {
  const BlockStart64 s = block_start64(y, a_hi);
  u64 eps = s.eps, d1 = s.d1, gam = s.gam;
  u32 beta = s.beta, acc = 0;
  for (u64 a = a_hi;; a -= 2) {
    const u64 f = eps + gam + a;
    const u64 d2 = (u64)(f >= 2 * a) + (u64)(f >= 3 * a) - (u64)(f < a);
    const u64 t = d2 * a;
    eps = f - a - t;
    d1 += d2;
    gam += 4 * d1 - t;
    beta += (u32)d1;
    acc += beta + (beta & 1u);
    if (a == a_lo) break;
  }
  return {acc, beta, eps};
}

// a_min(y): the smallest odd a with a³ >= 8y. For a >= a_min the second difference δ2 lies in {-1, 0, 1, 2} and the
// division-free recurrence applies. Types: for y <= 2^107, 8y <= 2^110 and a_min < 2^37, so a³ < 2^111 in the loop.
inline u64 recurrence_threshold(u128 y) {
  const long double guess = 2.0L * cbrtl((long double)y);
  u64 a = (u64)guess;
  a = a > 64 ? (a - 64) | 1 : 1;  // start below the true value, then step up
  const u128 rhs = y * 8;
  while ((u128)a * a * a < rhs) a += 2;
  return a;
}

}  // namespace pp
