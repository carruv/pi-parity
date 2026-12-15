// Divisor summatory function D(y) = Σ_{n ≤ y} τ(n) = #{(a, b) : a, b >= 1, ab <= y}.
//
//   D_hyperbola(y)  Dirichlet hyperbola method, one division per column:  D(y) = 2 Σ_{i ≤ s} floor(y / i) - s^2,
//                   s = floor(sqrt y).
//   D_walk(y)       walk along the hyperbola ab = y with Stern–Brocot slopes (R. Sladkey,
//                   "A successive approximation algorithm for computing the divisor summatory function", 2012):
//                   the lattice points under the hyperbola are counted by convex polygons instead of one column at
//                   a time.
//
// These are used by the CPU algorithm (grouped_s.hpp), which computes T(x) mod 4 for the roots ⌊x^(1/k)⌋ and for
// the tests. The GPU program works with the odd-only variant D_odd (odd_wheel.hpp).
//
// A is the accumulator type: u64 (result mod 2^64, enough for T mod 4) or u128 (exact while D(y) < 2^127).
#pragma once
#include <utility>
#include <vector>

#include "int_math.hpp"

namespace pp {

template <class A>
A D_hyperbola(u128 y) {
  if (y == 0) return 0;
  const u64 s = isqrt(y);
  A sum = 0;
  if (y <= U64_MAX) {
    const u64 y64 = (u64)y;
    for (u64 i = 1; i <= s; ++i) sum += (A)(y64 / i);
  } else {
    // for i > (y >> 64) the quotient y / i fits in 64 bits: one hardware division
    const u64 i0 = std::min<u64>(s, (u64)(y >> 64));
    for (u64 i = 1; i <= i0; ++i) sum += (A)(y / i);
    for (u64 i = i0 + 1; i <= s; ++i) sum += (A)div_128_64(y, i);
  }
  return 2 * sum - (A)((u128)s * s);
}

// Counts the lattice points (a, b), a, b >= 1, with ab <= n by walking along the boundary of the hyperbola.
// State: the point (x, y) just OUTSIDE the region, and a stack of slope vectors (dx, dy) of the Stern–Brocot tree.
// The walk covers the columns x in [n/v, n^(1/3)] region by region; the remaining rows y < n^(1/3) are summed
// directly. Requires n^(2/3) < 2^64 (n < ~6e28), so that x*x fits in 128 bits in `cut` and every coordinate in 64.
template <class A>
A D_walk(u128 n) {
  constexpr u128 SMALL = 4096;  // below this the hyperbola method is faster
  if (n < SMALL) return D_hyperbola<A>(n);
  const u64 v = isqrt(n);
  const u64 w = iroot(n, 3);
  auto outside = [n](u64 x, u64 y) { return (u128)x * y > n; };
  // the slope of the hyperbola at x is -n/x^2: refinement stops when dy/dx <= n/x^2, i.e. x^2 dy >= n dx
  auto cut = [n](u64 x, u64 dx, u64 dy) { return product_at_least((u128)x * x, dy, n, dx); };
  u128 count = 0;
  u64 x = div_128_64(n, v);  // n/v ~ sqrt(n) < 2^64
  u64 y = div_128_64(n, x) + 1;
  std::vector<std::pair<u64, u64>> stack;
  stack.reserve(256);
  stack.emplace_back(1, 0);
  stack.emplace_back(1, 1);
  while (true) {
    auto [dx, dy] = stack.back();
    stack.pop_back();
    while (outside(x + dx, y - dy)) {  // advance along the current slope; add the points of the trapezoid
      count += (u128)x * dy + (u128)(dy + 1) * (dx - 1) / 2;
      x += dx;
      y -= dy;
    }
    if (y <= w) break;
    u64 mx = dx, my = dy;
    while (true) {  // pop slopes that are now inside
      std::tie(dx, dy) = stack.back();
      if (outside(x + dx, y - dy)) break;
      mx = dx;
      my = dy;
      stack.pop_back();
    }
    while (true) {  // refine with mediants until the slope matches the hyperbola
      const u64 nx = dx + mx, ny = dy + my;
      if (outside(x + nx, y - ny)) {
        stack.emplace_back(dx = nx, dy = ny);
      } else {
        if (cut(x + nx, dx, dy)) break;
        mx = nx;
        my = ny;
      }
    }
  }
  // rows 1..y-1, summed directly
  if (n <= U64_MAX) {
    const u64 n64 = (u64)n;
    for (--y; y > 0; --y) count += n64 / y;
  } else {
    const u64 y0 = (u64)(n >> 64);  // for y > y0 the quotient n / y fits in 64 bits
    for (--y; y > y0; --y) count += div_128_64(n, y);
    for (; y > 0; --y) count += n / y;
  }
  return (A)(count * 2 - (u128)v * v);
}

}  // namespace pp
