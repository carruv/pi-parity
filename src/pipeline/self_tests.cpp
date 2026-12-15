// Self-tests of the GPU program: each compares one part of the pipeline with an independent computation.
//   test dodd                 D_odd(y) on the GPU against the column sum (y < 1e17) and against the CPU walk (y < 1e25)
//   test walk [n] [log10 max] the CPU walk against the GPU 64-bit kernels; the walk's direct rows forced on small y
//   test small-quotient [n32] [n64]   small-quotient kernels against direct divisions
//   test blocks [n] [e_lo] [e_hi] [seed]  random blocks with y in [2^e_lo, 2^e_hi] against direct divisions,
//                             including the initial state recomputed in 128-bit signed arithmetic
//   test sweep <x> [c] [segment bits]  the Mertens sweep against the recursion of grouped_s.hpp and a full sieve
//   test cpu-fallback <N>     the whole pipeline without GPU against grouped-S, for every x <= N
// Exit status 0 if everything agrees, 1 otherwise.
#include "self_tests.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../core/grouped_s.hpp"
#include "../core/mertens_sweep.hpp"
#include "pipeline.hpp"
#include "platform.hpp"

namespace pipeline {

using platform::now_seconds;

namespace {

struct Job {
  u128 y;
  u64 a_hi, a_lo;
  int kind;
};
struct JobResult {
  u32 acc, beta;
  u64 eps;
  bool end_ok;  // end-of-block check passed
};

// Small-quotient blocks covering [a_s, a_top) for y (32-bit kernel where it fits and zone C is allowed).
void small_quotient_jobs(u128 y, u64 a_s, u64 a_top, u32 block_length, bool allow_32, std::vector<Job>& out) {
  if (a_top <= a_s) return;
  u64 hi = a_top - 2;
  if (!(hi & 1)) --hi;
  while (hi >= a_s) {
    const u64 len = std::min<u64>(block_length, (hi - a_s) / 2 + 1), lo = hi - 2 * (len - 1);
    const bool use32 = allow_32 && y < Y_64BIT && pdiv32_fits(y, lo, hi);
    out.push_back({y, hi, lo, use32 ? KERNEL_PDIV32 : KERNEL_PDIV64});
    if (lo < a_s + 2) break;
    hi = lo - 2;
  }
}

// Runs the jobs on the GPU (synchronously) and applies the end-of-block check.
void run_jobs(const std::vector<Job>& jobs, std::vector<JobResult>& results) {
  results.assign(jobs.size(), {});
  const int CAPACITY = 32768;
  GpuBuffers* b = gpu_buffers(0, CAPACITY);
  if (!b) {
    fprintf(stderr, "GPU: %s\n", gpu_last_error());
    exit(EXIT_GPU_ERROR);
  }
  for (int kind = 0; kind < KERNEL_KINDS; ++kind) {
    std::vector<size_t> index;
    for (size_t i = 0; i < jobs.size(); ++i)
      if (jobs[i].kind == kind) index.push_back(i);
    for (size_t offset = 0; offset < index.size(); offset += CAPACITY) {
      const int n = (int)std::min<size_t>(CAPACITY, index.size() - offset);
      for (int i = 0; i < n; ++i) {
        const Job& job = jobs[index[offset + i]];
        b->len[i] = (u32)((job.a_hi - job.a_lo) / 2 + 1);
        if (kind == KERNEL_K32 || kind == KERNEL_PDIV32) {
          b->y[i] = (u64)job.y;
          b->a_hi32[i] = (u32)job.a_hi;
        } else {
          const BlockStart64 st = block_start64(job.y, job.a_hi);
          b->eps0[i] = st.eps;
          b->gam0[i] = st.gam;
          b->d1_0[i] = st.d1;
          b->beta0[i] = st.beta;
          b->a_hi64[i] = job.a_hi;
        }
      }
      if (gpu_launch(0, n, kind) || gpu_wait(0)) {
        fprintf(stderr, "GPU: %s\n", gpu_last_error());
        exit(EXIT_GPU_ERROR);
      }
      for (int i = 0; i < n; ++i) {
        const Job& job = jobs[index[offset + i]];
        const u128 q = div_u128_u64(job.y, job.a_lo);
        results[index[offset + i]] = {b->acc[i], b->beta[i], b->eps[i],
                                      b->beta[i] == (u32)(u64)q && b->eps[i] == (u64)(job.y - q * job.a_lo)};
      }
    }
  }
}

u128 power_of_10(int e) {
  u128 v = 1;
  for (int i = 0; i < e; ++i) v *= 10;
  return v;
}

int test_dodd() {
  std::mt19937_64 g(2026);
  i64 n = 0, bad = 0;
  u64 errors = 0;
  for (int e = 6; e <= 16; ++e)
    for (int t = 0; t < (e <= 12 ? 40 : e <= 14 ? 10 : 3); ++t) {
      const u64 base = (u64)power_of_10(e);
      const u64 y = base + g() % (9 * base);
      const u64 on_gpu = D_odd_on_gpu(y, 16384, &errors), by_division = (u32)D_odd_by_division(y);
      ++n;
      if (on_gpu != by_division) {
        ++bad;
        printf("  DIFFERENT y=%llu\n", (unsigned long long)y);
      }
    }
  printf("D_odd on the GPU vs column sum, y in [1e6, 1e17): %lld values, differences %lld, block errors %llu\n",
         (long long)n, (long long)bad, (unsigned long long)errors);
  i64 n2 = 0, bad2 = 0;
  for (int e = 12; e <= 24; ++e)
    for (int t = 0; t < (e <= 18 ? 10 : e <= 21 ? 3 : 1); ++t) {
      const u128 base = power_of_10(e);
      const u128 y = base + (((u128)g() << 64 | g()) % (9 * base));
      const u64 on_gpu = D_odd_on_gpu(y, 16384, &errors), walked = (u32)D_odd_walk(y);
      ++n2;
      if (on_gpu != walked) {
        ++bad2;
        printf("  DIFFERENT y=%s\n", to_string(y).c_str());
      }
    }
  printf("D_odd on the GPU vs CPU walk, y in [1e12, 1e25): %lld values, differences %lld, total block errors %llu\n",
         (long long)n2, (long long)bad2, (unsigned long long)errors);
  return (bad || bad2 || errors) ? 1 : 0;
}

int test_walk(const std::vector<std::string>& args) {
  std::mt19937_64 g(7);
  const int count = args.size() > 0 ? std::stoi(args[0]) : 1000;
  const double log10_max = args.size() > 1 ? std::stod(args[1]) : 21.0;
  i64 bad = 0;
  u64 errors = 0;
  const double start = now_seconds();
  const double log10_2_60 = 60 * log10(2.0);
  for (int i = 0; i < count; ++i) {
    const double l = log10_2_60 + (log10_max - log10_2_60) * std::uniform_real_distribution<double>(0, 1)(g);
    const u128 y = (u128)powl(10.0L, (long double)l) + g() % 1000;
    const u64 on_gpu = D_odd_on_gpu(y, 16384, &errors), walked = (u32)D_odd_walk(y);
    if (on_gpu != walked) {
      ++bad;
      printf("  DIFFERENT y=%s\n", to_string(y).c_str());
    }
  }
  printf("CPU walk vs GPU 64 bit: %d log-uniform y in [2^60, 1e%.0f], differences %lld, block errors %llu (%.1f s)\n",
         count, log10_max, (long long)bad, (unsigned long long)errors, now_seconds() - start);
  // the direct rows of the walk (used for y > 2^93) forced with a low threshold, against the column sum
  i64 bad2 = 0, n2 = 0;
  for (int shift : {20, 24, 28, 32})
    for (int t = 0; t < 30; ++t) {
      const u128 y = (u128)powl(10.0L, 9.0L + 5.0L * std::uniform_real_distribution<double>(0, 1)(g));
      ++n2;
      if (D_odd_walk(y, nullptr, shift) != D_odd_by_division(y)) {
        ++bad2;
        printf("  DIFFERENT (direct rows) y=%s shift=%d\n", to_string(y).c_str(), shift);
      }
    }
  printf(
      "CPU walk with direct rows forced (threshold 2^20..2^32) vs column sum: %lld y in [1e9, 1e14], differences "
      "%lld\n",
      (long long)n2, (long long)bad2);
  return bad || bad2 || errors ? 1 : 0;
}

int test_small_quotient(const std::vector<std::string>& args) {
  const int n32 = args.size() > 0 ? std::stoi(args[0]) : 10000, n64 = args.size() > 1 ? std::stoi(args[1]) : 10000;
  std::mt19937_64 g(77);
  for (int set = 0; set < 2; ++set) {
    const int count = set ? n64 : n32;
    const double lo = set ? 60 * log10(2.0) : 12, hi = set ? 27 : 18;
    std::vector<Job> jobs;
    for (int i = 0; i < count; ++i) {
      const u128 y =
          (u128)powl(10.0L, (long double)(lo + (hi - lo) * std::uniform_real_distribution<double>(0, 1)(g))) +
          g() % 997;
      small_quotient_jobs(y, small_quotient_start(y), recurrence_threshold(y), 16384, set == 0, jobs);
    }
    double terms = 0;
    i64 k2 = 0, k3 = 0;
    for (auto& job : jobs) {
      terms += (double)((job.a_hi - job.a_lo) / 2 + 1);
      (job.kind == KERNEL_PDIV32 ? k2 : k3)++;
    }
    std::vector<JobResult> results;
    const double start = now_seconds();
    run_jobs(jobs, results);
    const double gpu_seconds = now_seconds() - start;
    i64 bad_end = 0, bad_acc = 0, checked = 0;
    for (auto& r : results) bad_end += !r.end_ok;
    // full comparison with divisions: every block (32-bit set) or one random block per y (64-bit set)
    std::vector<size_t> chosen;
    if (set == 0)
      for (size_t i = 0; i < jobs.size(); ++i) chosen.push_back(i);
    else
      for (size_t i = 0; i < jobs.size(); i += std::max<size_t>(1, jobs.size() / (size_t)count))
        chosen.push_back(i + g() % std::max<size_t>(1, std::min<size_t>(jobs.size() - i, jobs.size() / count)));
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad_acc, checked)
    for (size_t q = 0; q < chosen.size(); ++q) {
      const size_t i = chosen[q];
      if (i >= jobs.size()) continue;
      ++checked;
      bad_acc += block_acc_by_division(jobs[i].y, jobs[i].a_hi, jobs[i].a_lo) != results[i].acc;
    }
    printf(
        "small-quotient kernels, %s set: %d y in [1e%.1f, 1e%.0f], %llu blocks (32 bit %lld, 64 bit %lld), %.3e terms, "
        "GPU %.2f s; end-of-block check failed %lld; acc vs divisions: %lld blocks checked, differences %lld\n",
        set ? "64-bit" : "32-bit", count, lo, hi, (unsigned long long)jobs.size(), (long long)k2, (long long)k3, terms,
        gpu_seconds, (long long)bad_end, (long long)checked, (long long)bad_acc);
    if (bad_end || bad_acc) return 1;
  }
  return 0;
}

int test_blocks(const std::vector<std::string>& args) {
  const int n = args.size() > 0 ? std::stoi(args[0]) : 200;
  const int e_lo = args.size() > 1 ? std::stoi(args[1]) : 97, e_hi = args.size() > 2 ? std::stoi(args[2]) : 107;
  const u64 seed = args.size() > 3 ? (u64)parse_u128(args[3]) : 20261124ULL;
  const u64 LEN = 4096;
  std::mt19937_64 g(seed);
  std::vector<Job> jobs;
  i64 bad_start = 0, bad_f = 0;
  for (int i = 0; i < n; ++i) {
    const int bits = e_lo + (int)(g() % (u64)(e_hi - e_lo + 1));
    u128 y = (((u128)g() << 64) | g()) >> (128 - bits);
    y |= (u128)1 << (bits - 1);
    const u64 s = isqrt(y), s_odd = (s & 1) ? s : s - 1, a_min = recurrence_threshold(y), a_s = small_quotient_start(y);
    auto random_odd = [&](u64 lo, u64 hi) { return (lo + 2 * (g() % ((hi - lo) / 2 + 1))) | 1; };
    switch (i % 3) {  // division-free zone, small-quotient zone, both sides of a_min
      case 0: {
        const u64 lo = random_odd(a_min, s_odd - 2 * (LEN - 1));
        jobs.push_back({y, lo + 2 * (LEN - 1), lo, KERNEL_K64});
        break;
      }
      case 1: {
        const u64 lo = random_odd(a_s, a_min - 2 * LEN - 2);
        jobs.push_back({y, lo + 2 * (LEN - 1), lo, KERNEL_PDIV64});
        break;
      }
      default:
        jobs.push_back({y, a_min + 2 * (LEN - 1), a_min, KERNEL_K64});
        jobs.push_back({y, a_min - 2, a_min - 2 * LEN, KERNEL_PDIV64});
    }
  }
  // initial state: block_start64 (compiler's 128-bit division) against div_u128_u64 (two hardware divisions) in
  // signed 128-bit arithmetic; the first f must lie in the range the kernel assumes
  for (const Job& job : jobs) {
    const BlockStart64 st = block_start64(job.y, job.a_hi);
    const i128 b2 = (i128)div_u128_u64(job.y, job.a_hi + 2), b4 = (i128)div_u128_u64(job.y, job.a_hi + 4);
    const i128 eps = (i128)job.y - b2 * (i128)(job.a_hi + 2), d1 = b2 - b4, gam = 2 * b2 - (i128)job.a_hi * d1;
    if ((u64)eps != st.eps || (u64)d1 != st.d1 || (u64)gam != st.gam || (u32)(u64)b2 != st.beta) ++bad_start;
    const i128 f = eps + gam + (i128)job.a_hi;
    const bool f_ok = job.kind == KERNEL_K64 ? (f >= 0 && f < 4 * (i128)job.a_hi)
                                             : (f >= 0 && f < ((i128)1 << 63) && f / (i128)job.a_hi < ((i128)1 << 22));
    if (!f_ok) ++bad_f;
  }
  std::vector<JobResult> results;
  run_jobs(jobs, results);
  i64 bad = 0, bad_end = 0;
  for (size_t i = 0; i < jobs.size(); ++i) {
    if (results[i].acc != block_acc_by_division(jobs[i].y, jobs[i].a_hi, jobs[i].a_lo)) ++bad;
    if (!results[i].end_ok) ++bad_end;
  }
  const bool fail = bad || bad_end || bad_start || bad_f;
  printf(
      "blocks: %zu blocks (%d y in [2^%d, 2^%d], seed %llu): acc different from divisions %lld, end-of-block check "
      "failed %lld, initial state different %lld, first f out of range %lld -> %s\n",
      jobs.size(), n, e_lo, e_hi, (unsigned long long)seed, (long long)bad, (long long)bad_end, (long long)bad_start,
      (long long)bad_f, fail ? "DIFFERENCES" : "ok");
  return fail ? 1 : 0;
}

// M'(t) = Σ_k M(⌊t/2^k⌋) in place, on a table of M up to L and on the big values M(t_n), n <= N0.
template <class MT>
void to_odd_mertens(u128 x, std::vector<MT>& small_M, std::vector<MT>& big_M, u64 N0) {
  const u64 L = small_M.size() - 1;
  // small_M'[t] = small_M[t] + small_M'[t/2]: levels [2^k, 2^(k+1)) are independent inside
  for (u64 lo = 1; lo <= L; lo *= 2) {
    const u64 hi = std::min(L + 1, 2 * lo);
#pragma omp parallel for schedule(static)
    for (u64 t = lo; t < hi; ++t) small_M[t] = (MT)(small_M[t] + small_M[t >> 1]);
  }
  // big_M'[n] = big_M[n] + (4n <= N0 ? big_M'[4n] : small_M'[t_n/2]), n going down by levels (N0/4, N0]
  u64 level_hi = N0;
  while (level_hi >= 1) {
    const u64 level_lo = level_hi / 4;
#pragma omp parallel for schedule(static)
    for (u64 n = level_lo + 1; n <= level_hi; ++n) {
      const MT add = 4 * n <= N0 ? big_M[4 * n] : small_M[isqrt(x / n) >> 1];
      big_M[n] = (MT)(big_M[n] + add);
    }
    level_hi = level_lo;
  }
}

int test_sweep(const std::vector<std::string>& args, const RunParams& P) {
  if (args.empty()) {
    fprintf(stderr, "test sweep <x> [c] [segment bits]\n");
    return EXIT_BAD_ARGUMENTS;
  }
  const u128 x = parse_u128(args[0]);
  const double c = args.size() > 1 ? std::stod(args[1]) : 1.0;
  const int segment_bits = args.size() > 2 ? std::stoi(args[2]) : 16;
  const u64 z = std::min<u64>(isqrt(x), std::max<u64>(1, floor_scaled_root(x, 2, 7, (long double)P.zk)));
  const u64 U = (u64)(x / ((u128)(z + 1) * (z + 1)));
  const u64 L2 = floor_scaled_root(x, 2, 5, (long double)c);
  auto o = mertens_sweep<std::int32_t>(x, L2, z, U, segment_bits);
  printf("sweep x=%s z=%llu U=%llu L2=%llu N0s=%llu: %.2f s, requests %llu, point requests %llu, memory ~%.0f MB\n",
         to_string(x).c_str(), (unsigned long long)z, (unsigned long long)U, (unsigned long long)o.L2,
         (unsigned long long)o.N0s, o.seconds_total, (unsigned long long)o.requests,
         (unsigned long long)o.point_requests, o.memory_bytes / 1048576);
  // the same values from a sieved table up to L2 and the recursion of grouped_s.hpp
  Timer timer;
  std::vector<std::int32_t> small_M = mertens_table<std::int32_t>(o.L2), big_M(o.N0s + 1);
  mertens_on_points(x, o.L2, small_M, big_M, o.N0s);
  i64 bad_M = 0;
  for (u64 n = 1; n <= o.N0s; ++n) bad_M += big_M[n] != o.big_M[n];
  i64 bad_sieve = -1;  // and directly from a full sieve (x <= 1e12)
  if (x <= (u128)1000000000000ULL) {
    bad_sieve = 0;
    const std::vector<std::int32_t> full = mertens_table<std::int32_t>(isqrt(x));
    for (u64 n = 1; n <= o.N0s; ++n) bad_sieve += full[isqrt(x / n)] != o.big_M[n];
  }
  // the tail Σ_{u odd ≤ U} τ(u) M'(t_u) from those tables
  to_odd_mertens(x, small_M, big_M, o.N0s);
  u64 tail = 0;
  {
    const u64 SEGMENT = std::max<u64>(2, std::min<u64>(1 << 16, U));
    const u64 segments = U ? (U - 1) / SEGMENT + 1 : 0;
#pragma omp parallel reduction(+ : tail)
    {
      std::vector<u32> tau(SEGMENT);
#pragma omp for schedule(dynamic, 1)
      for (u64 s = 0; s < segments; ++s) {
        const u64 lo = 1 + s * SEGMENT, hi = std::min(U + 1, lo + SEGMENT);
        divisor_count_segment(lo, hi, tau.data());
        u64 u = lo | 1;
        for (; u < hi && u <= o.N0s; u += 2) tail += (u64)tau[u - lo] * mertens_value(big_M[u]);
        while (u < hi) {
          const u64 t = isqrt(x / u);
          const u64 last = (u64)std::min<u128>(x / ((u128)t * t), hi - 1);
          u64 tau_sum = 0;
          for (u64 v = u; v <= last; v += 2) tau_sum += tau[v - lo];
          tail += tau_sum * mertens_value(small_M[t]);
          u = last + 1;
          if (!(u & 1)) ++u;
        }
      }
    }
  }
  const u64 M_odd_z = mertens_value(small_M[z]);
  const bool ok = bad_M == 0 && bad_sieve <= 0 && (u32)tail == (u32)o.tail && (u32)M_odd_z == (u32)o.M_odd_z;
  printf(
      "  comparison (%.2f s): M(t_n) different %lld of %llu; against the full sieve %lld; tail mod 2^32 %u vs %u; "
      "M'(z) %u vs %u -> %s\n",
      timer.seconds(), (long long)bad_M, (unsigned long long)o.N0s, (long long)bad_sieve, (u32)tail, (u32)o.tail,
      (u32)M_odd_z, (u32)o.M_odd_z, ok ? "ok" : "DIFFERENT");
  return ok ? 0 : 1;
}

int test_cpu_fallback(const std::vector<std::string>& args) {
  if (args.empty()) {
    fprintf(stderr, "test cpu-fallback <N>\n");
    return EXIT_BAD_ARGUMENTS;
  }
  const u64 N = (u64)parse_u128(args[0]);
  RunParams Q;
  Q.cpu_only = true;
  i64 bad = 0;
  const double start = now_seconds();
  omp_set_max_active_levels(1);  // inner parallel regions run serially: parallel over x
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad)
  for (u64 x = 1; x <= N; ++x) {
    RunParams Qx = Q;
    Qx.x = x;
    const Result R = compute(Qx, true);
    const u64 expected = T_mod4(x);
    if (R.T_mod4 != expected) {
      if (++bad <= 10)
        printf("  DIFFERENT x=%llu: %llu vs %llu\n", (unsigned long long)x, (unsigned long long)R.T_mod4,
               (unsigned long long)expected);
    }
  }
  printf("pipeline without GPU vs grouped-S, every x <= %llu: differences %lld (%.1f s)\n", (unsigned long long)N,
         (long long)bad, now_seconds() - start);
  return bad ? 1 : 0;
}

}  // namespace

bool test_needs_gpu(const std::string& name) { return !(name == "sweep" || name == "cpu-fallback"); }

int run_self_test(const std::string& name, const std::vector<std::string>& args, const RunParams& P) {
  if (name == "dodd") return test_dodd();
  if (name == "walk") return test_walk(args);
  if (name == "small-quotient") return test_small_quotient(args);
  if (name == "blocks") return test_blocks(args);
  if (name == "sweep") return test_sweep(args, P);
  if (name == "cpu-fallback") return test_cpu_fallback(args);
  fprintf(stderr, "unknown test: %s (dodd, walk, small-quotient, blocks, sweep, cpu-fallback)\n", name.c_str());
  return EXIT_BAD_ARGUMENTS;
}

}  // namespace pipeline
