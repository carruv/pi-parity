// Tests of the CPU building blocks (src/core), against brute force and known values. No GPU needed.
//   core_tests <section>      sections: basics, divisor, exact, parity, wheel, roots (short, registered in CTest);
//                             wheel-quick (the wheel checks up to 1e6, used by tools/validate.sh --quick);
//                             random1e9, known, wheel1e7 (long, CTest label "long")
// Exit status 0 if every check passes.
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "core/grouped_s.hpp"
#include "core/odd_wheel.hpp"

using namespace pp;

static std::atomic<std::int64_t> failures{0}, checks{0};
#define CHECK(cond, ...)                                   \
  do {                                                     \
    ++checks;                                              \
    if (!(cond)) {                                         \
      if (++failures <= 20) {                              \
        std::printf("FAILED %s:%d: ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);                          \
        std::printf("\n");                                 \
      }                                                    \
    }                                                      \
  } while (0)

static std::mt19937_64 rng(12345);
static u64 random_in(u64 lo, u64 hi) { return std::uniform_int_distribution<u64>(lo, hi)(rng); }

// Parity of π(x) for every x <= N, by the sieve of Eratosthenes.
static std::vector<u8> parity_table(u64 N) {
  std::vector<u8> composite(N + 1, 0), parity(N + 1, 0);
  u8 p = 0;
  for (u64 n = 2; n <= N; ++n) {
    if (!composite[n]) {
      p ^= 1;
      if (n <= N / n)
        for (u64 j = n * n; j <= N; j += n) composite[j] = 1;
    }
    parity[n] = p;
  }
  return parity;
}

// T(x) = Σ_{n ≤ x} 2^ω(n) for every x <= N, by brute force.
static std::vector<u128> brute_T(u64 N) {
  std::vector<u8> omega(N + 1, 0);
  for (u64 p = 2; p <= N; ++p)
    if (!omega[p])
      for (u64 j = p; j <= N; j += p) omega[j]++;
  std::vector<u128> T(N + 1, 0);
  for (u64 n = 1; n <= N; ++n) T[n] = T[n - 1] + ((u128)1 << omega[n]);
  return T;
}

static void test_basics() {
  for (int i = 0; i < 100000; ++i) {
    const u128 n = ((u128)random_in(0, U64_MAX) << random_in(0, 60)) ^ random_in(0, U64_MAX);
    const u64 r = isqrt(n);
    CHECK((u128)r * r <= n && (u128)(r + 1) * (r + 1) > n, "isqrt");
    for (int k = 3; k <= 6; ++k) {
      const u64 q = iroot(n, k);
      CHECK(power_at_most(q, k, n) && !power_at_most(q + 1, k, n), "iroot k=%d", k);
    }
  }
  for (u64 n = 0; n < 100000; ++n)
    CHECK(isqrt(n) == (u64)std::sqrt((double)n), "small isqrt %llu", (unsigned long long)n);
  CHECK(parse_u128("1e20") == (u128)100000000000ULL * 1000000000ULL, "parse 1e20");
  CHECK(parse_u128("2^64") == (u128)1 << 64, "parse 2^64");
  CHECK(parse_u128("1e12+64") == (u128)1000000000064ULL, "parse 1e12+64");
  CHECK(parse_u128("10^30-34484") == (u128)1000000000000000ULL * 1000000000000000ULL - 34484, "parse 10^30-34484");
  for (int i = 0; i < 100000; ++i) {
    const u128 a = (u128)random_in(0, U64_MAX) << 30, c = (u128)random_in(0, U64_MAX) << 30;
    const u64 b = random_in(0, 1u << 30), d = random_in(0, 1u << 30);
    const long double l = (long double)a * b, r = (long double)c * d;
    if (l > r * 1.0001L) CHECK(product_at_least(a, b, c, d), "product_at_least");
    if (r > l * 1.0001L) CHECK(!product_at_least(a, b, c, d), "product_at_least (2)");
  }
  for (int i = 0; i < 100000; ++i) {
    const u128 n = ((u128)random_in(0, U64_MAX) << 64) | random_in(0, U64_MAX);
    const u64 d = random_in(1, U64_MAX);
    CHECK(div_u128_u64(n, d) == n / d, "div_u128_u64");
  }
}

static void test_divisor() {
  const u64 N = 2000000;
  std::vector<u32> tau(N + 1, 0);
  for (u64 i = 1; i <= N; ++i)
    for (u64 j = i; j <= N; j += i) tau[j]++;
  u128 D = 0;
  for (u64 y = 0; y <= N; ++y) {
    if (y) D += tau[y];
    CHECK(D_hyperbola<u128>(y) == D, "D_hyperbola(%llu)", (unsigned long long)y);
    if (y <= 300000 || y % 97 == 0) CHECK(D_walk<u128>(y) == D, "D_walk(%llu)", (unsigned long long)y);
  }
  // walk against hyperbola on larger y, also beyond 2^64
  std::vector<u128> ys;
  for (int i = 0; i < 300; ++i) ys.push_back(random_in(2000000, 10000000000000ULL));
  for (u64 s = 1000; s < 4000000; s = s * 3 + 1) {
    ys.push_back(s * s);
    ys.push_back(s * s - 1);
    ys.push_back((u128)s * s * s);
  }
  for (const char* big : {"1e17", "1e18+7", "2^64-1", "2^64", "2^64+12345"}) ys.push_back(parse_u128(big));
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t i = 0; i < ys.size(); ++i)
    CHECK(D_walk<u128>(ys[i]) == D_hyperbola<u128>(ys[i]), "D_walk != D_hyperbola for y=%s", to_string(ys[i]).c_str());
}

static void test_exact() {
  const u64 N = 2000000;
  const auto T = brute_T(N);
  std::vector<u64> xs;
  for (u64 x = 0; x <= 30000; ++x) xs.push_back(x);
  for (int i = 0; i < 3000; ++i) xs.push_back(random_in(30000, N));
#pragma omp parallel for schedule(dynamic, 64)
  for (size_t i = 0; i < xs.size(); ++i) {
    const u64 x = xs[i];
    CHECK((u128)T_exact(x) == T[x], "T_exact x=%llu", (unsigned long long)x);
    CHECK(T_direct<u128>(x) == T[x], "T_direct x=%llu", (unsigned long long)x);
  }
  // random z and L: the identity must hold for every choice
  std::vector<std::array<u64, 3>> cases;
  for (int i = 0; i < 4000; ++i) {
    const u64 x = random_in(1000, N);
    cases.push_back({x, random_in(1, isqrt(x)), random_in(1, isqrt(x))});
  }
#pragma omp parallel for schedule(dynamic, 16)
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto [x, z, L] = cases[i];
    const u128 grouped = T_grouped<u128, std::int32_t>(x, z, L);
    CHECK(grouped == T[x], "T_grouped x=%llu z=%llu L=%llu", (unsigned long long)x, (unsigned long long)z,
          (unsigned long long)L);
  }
  // T mod 4 (M mod 2^8) against the exact T on larger x
  for (int i = 0; i < 60; ++i) {
    const u64 x = random_in(1000, i < 40 ? 10000000000000ULL : 1000000000000000ULL);
    CHECK((u64)(T_exact(x) & 3) == T_mod4(x), "T mod 4 vs exact x=%llu", (unsigned long long)x);
  }
}

static void test_parity(u64 N) {
  const auto truth = parity_table(N);
  Timer timer;
  std::int64_t bad = 0;
#pragma omp parallel for schedule(dynamic, 1024) reduction(+ : bad)
  for (u64 x = 2; x <= N; ++x)
    if (pi_parity(x) != truth[x]) ++bad;
  CHECK(bad == 0, "%" PRId64 " wrong parities for x <= %llu", bad, (unsigned long long)N);
  std::printf("  pi_parity, every x <= %llu: wrong %" PRId64 ", %.1f s\n", (unsigned long long)N, bad, timer.seconds());
}

static void test_random1e9() {
  const u64 N = 1000000000;
  std::vector<u64> xs;
  for (int i = 0; i < 3000; ++i) xs.push_back(random_in(2, N));
  xs.push_back(N);
  std::sort(xs.begin(), xs.end());
  std::vector<u8> composite(N / 2 + 1, 0);  // composite[i] <-> 2i+1
  for (u64 i = 1; (2 * i + 1) * (2 * i + 1) <= N; ++i)
    if (!composite[i])
      for (u64 j = (2 * i + 1) * (2 * i + 1) / 2; j <= N / 2; j += 2 * i + 1) composite[j] = 1;
  std::vector<u8> truth(xs.size());
  u64 count = 1, n = 3;  // the prime 2
  for (size_t k = 0; k < xs.size(); ++k) {
    for (; n <= xs[k]; n += 2)
      if (!composite[n / 2]) ++count;
    truth[k] = xs[k] >= 2 ? (count & 1) : 0;
  }
  CHECK(count == 50847534, "pi(1e9) from the sieve = %llu", (unsigned long long)count);
  std::int64_t bad = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
  for (size_t k = 0; k < xs.size(); ++k)
    if (pi_parity(xs[k]) != truth[k]) ++bad;
  CHECK(bad == 0, "random x <= 1e9: %" PRId64 " wrong", bad);
  std::printf("  %zu random x <= 1e9: wrong %" PRId64 "\n", xs.size(), bad);
}

// π(10^k), OEIS A006880
static const char* const PI_POWERS_OF_10[] = {"0",
                                              "4",
                                              "25",
                                              "168",
                                              "1229",
                                              "9592",
                                              "78498",
                                              "664579",
                                              "5761455",
                                              "50847534",
                                              "455052511",
                                              "4118054813",
                                              "37607912018",
                                              "346065536839",
                                              "3204941750802",
                                              "29844570422669",
                                              "279238341033925",
                                              "2623557157654233",
                                              "24739954287740860",
                                              "234057667276344607",
                                              "2220819602560918840"};

static void test_known() {
  for (int k = 1; k <= 20; ++k) {
    const u128 x = parse_u128("1e" + std::to_string(k));
    Timer timer;
    const int p = pi_parity(x), expected = (int)(parse_u128(PI_POWERS_OF_10[k]) & 1);
    CHECK(p == expected, "pi(1e%d): parity %d, expected %d", k, p, expected);
    if (k >= 12) std::printf("  1e%d: %s (%.2f s)\n", k, p == expected ? "ok" : "WRONG", timer.seconds());
  }
}

// Reference for floor_scaled_root: binary search on z with the exact test z^q 2^(30q) <= m^q x^p.
static u64 reference_scaled_root(u128 x, int p, int q, u64 m /* scale = m / 2^30 */) {
  using namespace bignum;
  const Digits rhs = multiply(power(from(m), q), power(from(x), p));
  auto at_most = [&](u64 z) { return compare(power(multiply(from(z), from((u128)1 << 30)), q), rhs) <= 0; };
  u64 lo = 0, hi = 1;
  while (at_most(hi)) hi *= 2;
  while (hi - lo > 1) {
    const u64 mid = lo + (hi - lo) / 2;
    (at_most(mid) ? lo : hi) = mid;
  }
  return lo;
}

static void test_roots() {
  using namespace bignum;
  struct Power {
    u64 base;
    int exponent;
  };
  const Power powers[] = {{2, 64}, {3, 40}, {5, 27},  {2, 92},  {2, 96},  {2, 97},  {3, 60}, {3, 61},
                          {5, 40}, {5, 41}, {10, 30}, {10, 31}, {10, 32}, {2, 107}, {7, 36}, {11, 30}};
  std::int64_t n = 0;
  // iroot(x, k), k = 2..12, around large exact powers (x - 1, x, x + 1): r^k <= x < (r+1)^k in multi-word integers
  for (auto [b, e] : powers) {
    u128 x = 1;
    for (int i = 0; i < e; ++i) x *= b;
    for (int dx = -1; dx <= 1; ++dx) {
      const u128 y = x + (u128)(i128)dx;
      for (int k = 2; k <= 12; ++k) {
        const u64 r = iroot(y, k);
        CHECK(compare(power(from(r), k), from(y)) <= 0 && compare(power(from((u128)r + 1), k), from(y)) > 0,
              "iroot(%s, %d) = %llu", to_string(y).c_str(), k, (unsigned long long)r);
        ++n;
      }
    }
  }
  for (int i = 0; i < 2000; ++i) {  // exact powers r^k and r^k - 1 with random r
    const int k = (int)random_in(2, 9);
    const u64 r = random_in(2, (u64)powl(2.0L, 120.0L / k));
    u128 y = 1;
    for (int j = 0; j < k; ++j) y *= r;
    CHECK(iroot(y, k) == r && iroot(y - 1, k) == r - 1, "iroot of exact power r=%llu k=%d", (unsigned long long)r, k);
    ++n;
  }
  // floor_scaled_root for the parameters of the pipeline: z = zk x^(2/7), L2 = c x^(2/5)
  struct Parameter {
    int p, q;
    long double scale;
  };
  const Parameter parameters[] = {{2, 7, 3}, {2, 7, 4}, {2, 7, 6}, {2, 7, 8}, {2, 7, 16}, {2, 5, 1}, {2, 5, 2}};
  std::vector<u128> xs;
  for (auto [b, e] : powers) {
    u128 x = 1;
    for (int i = 0; i < e; ++i) x *= b;
    xs.push_back(x);
    xs.push_back(x - 1);
  }
  for (int i = 0; i < 200; ++i)
    xs.push_back((u128)powl(10.0L, 6.0L + 12.0L * (long double)random_in(0, 1000000) / 1e6L) + random_in(0, 999));
  for (u128 x : xs)
    for (auto [p, q, scale] : parameters) {
      const u64 m = (u64)llroundl(scale * 1073741824.0L);
      const u64 a = floor_scaled_root(x, p, q, scale), b = reference_scaled_root(x, p, q, m);
      CHECK(a == b, "floor_scaled_root(%s, %d/%d, %g) = %llu, reference %llu", to_string(x).c_str(), p, q,
            (double)scale, (unsigned long long)a, (unsigned long long)b);
      ++n;
    }
  std::printf("  roots: %lld checks\n", (long long)n);
}

// The odd-only identities (src/core/odd_wheel.hpp), against sieves up to N1:
//  (a) T(x) ≡ T_odd(x) + 2⌊log2 x⌋ (mod 4) for every x <= N1
//  (b) D_odd by columns and by the walk against prefix sums of τ on odd numbers; walk against columns for random
//      y < 1e14; walk against D(y) - 2D(y/2) + D(y/4) for y < 1e25
//  (c) M'(t) = Σ_k M(⌊t/2^k⌋) against a sieve of μ on odd numbers, every t <= N1
//  (d) the whole odd formula (direct part + tail) against Σ_{m odd} 2^ω(m), x <= 2e6, random z
//  (e) the division-free recurrence (block_recurrence32/64) against direct divisions
static void test_wheel(u64 N1) {
  const u64 N2 = std::min<u64>(2000000, N1);
  std::vector<uint8_t> omega(N1 + 1, 0);
  std::vector<int8_t> mu(N1 + 1, 1);
  std::vector<uint32_t> tau(N1 + 1, 0);
  for (u64 p = 2; p <= N1; ++p)
    if (omega[p] == 0) {
      for (u64 m = p; m <= N1; m += p) {
        ++omega[m];
        mu[m] = -mu[m];
      }
      if (p <= N1 / p)
        for (u64 m = p * p; m <= N1; m += p * p) mu[m] = 0;
    }
  for (u64 a = 1; a <= N1; ++a)
    for (u64 m = a; m <= N1; m += a) ++tau[m];
  mu[0] = 0;
  {  // (a)
    u64 T = 0, T_odd = 0;
    for (u64 x = 1; x <= N1; ++x) {
      const u64 w = 1ULL << omega[x];
      T += w;
      if (x & 1) T_odd += w;
      const int log2_x = 63 - __builtin_clzll(x);
      CHECK(((T - T_odd - 2 * (u64)log2_x) & 3) == 0, "(a) x=%llu", (unsigned long long)x);
    }
  }
  {  // (b)
    std::vector<u64> D_odd(N1 + 1, 0);
    for (u64 y = 1; y <= N1; ++y) D_odd[y] = D_odd[y - 1] + ((y & 1) ? tau[y] : 0);
    for (u64 y = 0; y <= N2; ++y) CHECK(D_odd_by_division(y) == D_odd[y], "(b) columns y=%llu", (unsigned long long)y);
    std::mt19937_64 g(1);
    for (u64 y = 1; y <= N1; y += 1 + g() % 97)
      CHECK(D_odd_walk(y) == D_odd[y], "(b) walk y=%llu", (unsigned long long)y);
    for (u64 k = 300; (k + 1) * (k + 1) <= N1; ++k)
      for (u64 y : {k * k - 1, k * k, k * k + 1})
        CHECK(D_odd_walk(y) == D_odd[y], "(b) walk near square y=%llu", (unsigned long long)y);
    for (int e = 8; e <= 13; ++e)
      for (int t = 0; t < (e <= 11 ? 300 : 40); ++t) {
        u64 b = 1;
        for (int q = 0; q < e; ++q) b *= 10;
        const u64 y = b + g() % (9 * b);
        CHECK(D_odd_walk(y) == D_odd_by_division(y), "(b) walk vs columns y=%llu", (unsigned long long)y);
      }
    for (int e = 13; e <= 24; ++e)
      for (int t = 0; t < (e <= 18 ? 20 : e <= 21 ? 4 : 1); ++t) {
        u128 b = 1;
        for (int q = 0; q < e; ++q) b *= 10;
        const u128 y = b + (((u128)g() << 64 | g()) % (9 * b));
        const u64 expected = D_walk<u64>(y) - 2 * D_walk<u64>(y / 2) + D_walk<u64>(y / 4);
        CHECK(D_odd_walk(y) == expected, "(b) walk vs D - 2D + D e=%d", e);
      }
  }
  {  // (c)
    std::vector<int64_t> M(N1 + 1, 0), M_odd(N1 + 1, 0);
    for (u64 t = 1; t <= N1; ++t) {
      M[t] = M[t - 1] + mu[t];
      M_odd[t] = M_odd[t - 1] + ((t & 1) ? mu[t] : 0);
    }
    for (u64 t = 1; t <= N1; ++t) {
      int64_t s = 0;
      for (u64 q = t; q; q >>= 1) s += M[q];
      CHECK(s == M_odd[t], "(c) t=%llu", (unsigned long long)t);
    }
  }
  {  // (d)
    const u64 X = std::min<u64>(2000000, N1);
    std::vector<u64> T_odd(X + 1, 0), D_odd(X + 1, 0);
    std::vector<int64_t> M_odd(X + 1, 0);
    for (u64 m = 1; m <= X; ++m) {
      T_odd[m] = T_odd[m - 1] + ((m & 1) ? (1ULL << omega[m]) : 0);
      D_odd[m] = D_odd[m - 1] + ((m & 1) ? tau[m] : 0);
      M_odd[m] = M_odd[m - 1] + ((m & 1) ? mu[m] : 0);
    }
    std::mt19937_64 g(2);
    for (int t = 0; t < 4000; ++t) {
      u64 x = t < 200 ? (u64)t + 1 : 1 + g() % X;
      if (t % 10 == 0) x = X - g() % 1000;
      const u64 r = isqrt(x), z = r ? g() % (r + 1) : 0;  // random z in [0, sqrt x]
      const u64 U = x / ((z + 1) * (z + 1));
      u64 s = 0;
      for (u64 d = 1; d <= z; d += 2)
        if (mu[d]) s += (u64)(int64_t)mu[d] * D_odd[x / (d * d)];
      for (u64 u = 1; u <= U; u += 2) s += (u64)tau[u] * (u64)M_odd[isqrt(x / u)];
      s -= D_odd[U] * (u64)M_odd[z];
      CHECK(s == T_odd[x], "(d) x=%llu z=%llu", (unsigned long long)x, (unsigned long long)z);
    }
  }
  {  // (e)
    std::mt19937_64 g(3);
    auto by_division = [](u128 y, u64 a_hi, u64 a_lo) {
      u32 acc = 0;
      for (u64 a = a_lo; a <= a_hi; a += 2) {
        const u32 beta = (u32)(u64)(y / a);
        acc += beta + (beta & 1u);
      }
      return acc;
    };
    for (int t = 0; t < 300; ++t) {
      const bool wide = t & 1;
      const u128 y = wide ? (u128)powl(10.0L, 18.0L + 7.0L * (long double)(g() % 1000) / 1000.0L) + g() % 1000
                          : (u128)(100000000000ULL + g() % 900000000000000ULL);
      const u64 s = isqrt(y), s_odd = (s & 1) ? s : s - 1, a_min = recurrence_threshold(y);
      if (s_odd < a_min + 4000) continue;
      const u64 a_hi = s_odd - 2 * (g() % ((s_odd - a_min) / 2 - 1000)), a_lo = a_hi - 2 * 999;
      const BlockResult r = wide ? block_recurrence64(y, a_hi, a_lo) : block_recurrence32((u64)y, (u32)a_hi, (u32)a_lo);
      CHECK(r.acc == by_division(y, a_hi, a_lo) && r.beta == (u32)(u64)(y / a_lo) && r.eps == (u64)(y % a_lo),
            "(e) recurrence y=%s a in [%llu, %llu]", to_string(y).c_str(), (unsigned long long)a_lo,
            (unsigned long long)a_hi);
    }
  }
}

int main(int argc, char** argv) {
  const std::string section = argc > 1 ? argv[1] : "basics";
  Timer timer;
  if (section == "basics")
    test_basics();
  else if (section == "divisor")
    test_divisor();
  else if (section == "exact")
    test_exact();
  else if (section == "parity")
    test_parity(1000000);
  else if (section == "wheel")
    test_wheel(2000000);
  else if (section == "wheel-quick")
    test_wheel(1000000);
  else if (section == "roots")
    test_roots();
  else if (section == "random1e9")
    test_random1e9();
  else if (section == "known")
    test_known();
  else if (section == "wheel1e7")
    test_wheel(10000000);
  else {
    std::printf("unknown section %s\n", section.c_str());
    return 2;
  }
  std::printf("[%s] checks %" PRId64 ", failed %" PRId64 ", %.1f s\n", section.c_str(), checks.load(), failures.load(),
              timer.seconds());
  return failures ? 1 : 0;
}
