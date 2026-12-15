// Reference implementation: the parity of π(x) from the plain formula, for x up to about 1e14.
// One file, one thread, no GPU, no dependency on the rest of the repository. It is slow on purpose (about
// sqrt(x) log x operations): every step is the formula as written below. It is used to check the main program.
//
//   T(x) = Σ_{n ≤ x} 2^ω(n)                                   ω(n) = number of distinct prime factors of n
//        = Σ_{d ≤ sqrt x} μ(d) D(⌊x/d²⌋)                      μ = Möbius function
//   D(y) = Σ_{n ≤ y} τ(n) = 2 Σ_{i ≤ sqrt y} ⌊y/i⌋ - ⌊sqrt y⌋²  τ = number of divisors (Dirichlet hyperbola)
//   T(x) ≡ 1 + 2 Π(x)  (mod 4)                                 Π(x) = number of prime powers p^k <= x, k >= 1
//   π(x) ≡ Π(x) - Σ_{k ≥ 2} π(⌊x^(1/k)⌋)  (mod 2)              (the prime powers p^k <= x are the primes <= x^(1/k))
//
// Why T(x) ≡ 1 + 2Π(x) (mod 4): 2^ω(n) is 1 for n = 1, 2 for a prime power, and a multiple of 4 otherwise.
//
// Usage:
//   reference <x> [<x> ...]       prints "<x> <parity of pi(x)>" for each x (x as a decimal integer, 1e12, 10^12)
//   reference --T <x>             prints T(x) (exact while T(x) < 2^64, that is x < about 4e17)
//   reference --self-check <N>    compares the parity with a sieve of Eratosthenes for every x <= 10^4 and for
//                                 2000 random x <= N; exit status 1 on any difference
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

typedef uint64_t u64;

// floor(sqrt(n)): floating-point guess, corrected with integer comparisons.
static u64 isqrt(u64 n) {
  u64 r = (u64)std::sqrt((long double)n);
  while (r > 0 && r > n / r) --r;      // r*r > n
  while ((r + 1) <= n / (r + 1)) ++r;  // (r+1)*(r+1) <= n
  return r;
}

// r^k <= n, without overflow.
static bool power_at_most(u64 r, int k, u64 n) {
  u64 p = 1;
  for (int i = 0; i < k; ++i) {
    if (r != 0 && p > n / r) return false;
    p *= r;
  }
  return p <= n;
}

// floor(n^(1/k)) for k >= 2.
static u64 iroot(u64 n, int k) {
  u64 r = (u64)std::pow((long double)n, 1.0L / k);
  while (r > 0 && !power_at_most(r, k, n)) --r;
  while (power_at_most(r + 1, k, n)) ++r;
  return r;
}

// μ(d) for d <= n, by a sieve.
static std::vector<int8_t> mobius_up_to(u64 n) {
  std::vector<int8_t> mu(n + 1, 1);
  std::vector<bool> composite(n + 1, false);
  for (u64 p = 2; p <= n; ++p) {
    if (composite[p]) continue;
    for (u64 m = p; m <= n; m += p) {
      if (m > p) composite[m] = true;
      mu[m] = (int8_t)-mu[m];
    }
    if (p <= n / p)
      for (u64 m = p * p; m <= n; m += p * p) mu[m] = 0;
  }
  mu[0] = 0;
  return mu;
}

// D(y) = 2 Σ_{i ≤ sqrt y} ⌊y/i⌋ - ⌊sqrt y⌋²  (mod 2^64)
static u64 divisor_sum(u64 y) {
  const u64 s = isqrt(y);
  u64 sum = 0;
  for (u64 i = 1; i <= s; ++i) sum += y / i;
  return 2 * sum - s * s;
}

// T(x) = Σ_{d ≤ sqrt x} μ(d) D(⌊x/d²⌋)  (mod 2^64)
static u64 T(u64 x) {
  const u64 r = isqrt(x);
  const std::vector<int8_t> mu = mobius_up_to(r);
  u64 total = 0;
  for (u64 d = 1; d <= r; ++d) {
    if (mu[d] == 0) continue;
    const u64 v = divisor_sum(x / (d * d));
    total += mu[d] > 0 ? v : (u64)0 - v;
  }
  return total;
}

// Parity of π(x): Π(x) mod 2 from T(x) mod 4, minus the parities of π(⌊x^(1/k)⌋), k >= 2, by the same formula.
static int pi_parity(u64 x) {
  if (x < 2) return 0;
  const u64 t = T(x) & 3;
  if ((t & 1) == 0) {
    fprintf(stderr, "T(%llu) is even: impossible\n", (unsigned long long)x);
    exit(1);
  }
  int parity = (int)((t >> 1) & 1);  // Π(x) mod 2
  for (int k = 2;; ++k) {
    const u64 root = iroot(x, k);
    if (root < 2) break;
    parity ^= pi_parity(root);
  }
  return parity;
}

static u64 parse(const std::string& s) {
  const size_t e = s.find_first_of("eE^");
  if (e == std::string::npos) return std::stoull(s);
  const u64 base = s[e] == '^' ? std::stoull(s.substr(0, e)) : 10;
  const u64 mantissa = s[e] == '^' ? 1 : std::stoull(s.substr(0, e));
  u64 v = mantissa;
  for (int i = 0, n = std::stoi(s.substr(e + 1)); i < n; ++i) v *= base;
  return v;
}

static int self_check(u64 N) {
  std::vector<bool> composite(N + 1, false);
  std::vector<uint8_t> parity(N + 1, 0);
  uint8_t p = 0;
  for (u64 n = 2; n <= N; ++n) {
    if (!composite[n]) {
      p ^= 1;
      if (n <= N / n)
        for (u64 m = n * n; m <= N; m += n) composite[m] = true;
    }
    parity[n] = p;
  }
  std::vector<u64> xs;
  for (u64 x = 0; x <= 10000 && x <= N; ++x) xs.push_back(x);
  std::mt19937_64 g(1);
  for (int i = 0; i < 2000; ++i) xs.push_back(g() % (N + 1));
  int bad = 0;
  for (u64 x : xs)
    if (pi_parity(x) != parity[x]) {
      if (++bad <= 10) printf("DIFFERENT x=%llu\n", (unsigned long long)x);
    }
  printf("reference vs sieve: %zu values of x <= %llu, differences %d\n", xs.size(), (unsigned long long)N, bad);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: reference <x>... | --T <x> | --self-check <N>\n");
    return 2;
  }
  const std::string first = argv[1];
  if (first == "--self-check" && argc == 3) return self_check(parse(argv[2]));
  if (first == "--T" && argc == 3) {
    printf("%llu\n", (unsigned long long)T(parse(argv[2])));
    return 0;
  }
  for (int i = 1; i < argc; ++i) {
    const u64 x = parse(argv[i]);
    printf("%llu %d\n", (unsigned long long)x, pi_parity(x));
  }
  return 0;
}
