// Machine benchmark (`pi_parity bench`): sustained speed of the four GPU kernels, the Mertens sweep at 1, 2, 4, ...
// threads, the CPU walk and the CPU parts. A few minutes; the JSON output helps choosing threads and parameters for
// a new machine. Timings only: nothing here affects any result.
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

#include "../core/mertens_sweep.hpp"
#include "json_writer.hpp"
#include "run_file.hpp"
#include "self_tests.hpp"

namespace pipeline {

using platform::now_seconds;

namespace {

struct KernelSpeed {
  double terms_per_second = -1, terms_per_clock_per_sm = 0;
  u64 clock_mhz = 0, temperature_c = 0;
};

// N blocks of L terms per launch for `seconds` seconds; wall-clock speed including the copies.
KernelSpeed kernel_speed(int kind, double seconds, const GpuInfo& gpu) {
  KernelSpeed out;
  const int N = 57344;
  const u32 L = 16384;
  const bool wide = kind == KERNEL_K64 || kind == KERNEL_PDIV64;
  GpuBuffers* b = gpu_buffers(0, N);
  if (!b) {
    fprintf(stderr, "%s\n", gpu_last_error());
    return out;
  }
  std::mt19937_64 g(5);
  auto random_y = [&]() {
    return wide ? (u128)powl(10.0L, 24.0L + (long double)(g() % 1000) / 1000.0L)
                : (u128)(100000000000000ULL + g() % 900000000000000ULL);  // y in [1e24, 1e25) or [1e14, 1e15)
  };
  for (int i = 0; i < N; ++i) {
    u128 y;
    u64 hi;
    if (kind == KERNEL_K32 || kind == KERNEL_K64) {
      y = random_y();
      const u64 s = isqrt(y), s_odd = (s & 1) ? s : s - 1, a_min = recurrence_threshold(y);
      hi = s_odd - 2 * (g() % ((s_odd - a_min) / 2 + 1 - L));
    } else {  // blocks of L terms inside [a_s, a_min)
      while (true) {
        y = random_y();
        const u64 a_s = small_quotient_start(y), a_min = recurrence_threshold(y);
        if (a_min < a_s + 2 * L + 4) continue;
        const u64 lo = (a_s + 2 * (g() % ((a_min - a_s) / 2 - L - 1))) | 1;
        hi = lo + 2 * (L - 1);
        if (hi >= a_min) continue;
        if (!wide && !pdiv32_fits(y, lo, hi)) continue;
        break;
      }
    }
    b->len[i] = L;
    if (wide) {
      const BlockStart64 st = block_start64(y, hi);
      b->eps0[i] = st.eps;
      b->gam0[i] = st.gam;
      b->d1_0[i] = st.d1;
      b->beta0[i] = st.beta;
      b->a_hi64[i] = hi;
    } else {
      b->y[i] = (u64)y;
      b->a_hi32[i] = (u32)hi;
    }
  }
  const double start = now_seconds();
  double terms = 0;
  unsigned clock = 0, temperature = 0;
  while (now_seconds() - start < seconds) {
    if (gpu_launch(0, N, kind) || gpu_wait(0)) {
      fprintf(stderr, "%s\n", gpu_last_error());
      return out;
    }
    terms += (double)N * L;
  }
  gpu_telemetry(&clock, &temperature);
  out.terms_per_second = terms / (now_seconds() - start);
  out.clock_mhz = clock;
  out.temperature_c = temperature;
  out.terms_per_clock_per_sm = clock ? out.terms_per_second / (clock * 1e6 * gpu.sm_count) : 0.0;
  return out;
}

}  // namespace

int run_benchmark(double seconds_per_kernel, u128 sweep_x, const std::string& json_path, const GpuInfo& gpu,
                  const platform::CpuQuota& quota) {
  JsonWriter j;
  j.string("format", "pi-parity-bench-1");
  write_system(j, &gpu, quota);
  const double start = now_seconds();
  j.object("kernels");
  for (int kind = 0; kind < KERNEL_KINDS; ++kind) {
    const KernelSpeed r = kernel_speed(kind, seconds_per_kernel, gpu);
    if (r.terms_per_second < 0) return EXIT_GPU_ERROR;
    j.object(KERNEL_NAMES[kind]).number("terms_per_second", r.terms_per_second);
    j.number("terms_per_clock_per_sm", r.terms_per_clock_per_sm).integer("clock_mhz", r.clock_mhz);
    j.integer("temperature_c", r.temperature_c).number("seconds", seconds_per_kernel).end();
    fprintf(stderr, "[bench] kernel %s: %.4e terms/s (%.0f s)\n", KERNEL_NAMES[kind], r.terms_per_second,
            now_seconds() - start);
  }
  j.end();
  // Mertens sweep at x = sweep_x with 1, 2, 4, ..., all threads: nanoseconds per value of μ
  const int max_threads = omp_get_max_threads();
  std::vector<int> thread_counts;
  for (int t = 1; t <= 64 && t <= max_threads; t *= 2) thread_counts.push_back(t);
  if (thread_counts.back() != max_threads && max_threads <= 64) thread_counts.push_back(max_threads);
  {
    const u128 x = sweep_x;
    const u64 z = std::min<u64>(isqrt(x), std::max<u64>(1, floor_scaled_root(x, 2, 7, 4.0L)));
    const u64 U = (u64)(x / ((u128)(z + 1) * (z + 1)));
    const u64 L2 = std::max<u64>(1, floor_scaled_root(x, 2, 5, 1.0L));
    j.object("sweep").string("x", to_string(x)).integer("z", z).integer("L2", L2);
    j.object("by_threads");
    for (int t : thread_counts) {
      omp_set_num_threads(t);
      const auto o = mertens_sweep<u8>(x, L2, z, U, 16);
      const double ns = 1e9 / (double)o.L2;
      j.object(std::to_string(t).c_str())
          .number("seconds", o.seconds_total)
          .number("ns_per_value", o.seconds_total * ns);
      j.number("ns_mu_sieve", o.seconds_mu_sieve * ns).number("ns_requests", o.seconds_requests * ns);
      j.number("ns_phase_B", o.seconds_phase_B * ns).number("ns_tail", o.seconds_tail * ns).end();
      fprintf(stderr, "[bench] sweep at %d threads: %.2f s (%.2f ns/value) (%.0f s)\n", t, o.seconds_total,
              o.seconds_total * ns, now_seconds() - start);
    }
    omp_set_num_threads(max_threads);
    j.end().end();
  }
  // CPU walk (ns per y^(1/3)) at 1 thread and at all threads, and CPU parts (ns per division)
  {
    const u128 y0 = (u128)100000000000ULL * 1000000000000ULL;  // 1e23
    auto ys = [&](int n) {
      std::vector<u128> v;
      for (int i = 0; i < n; ++i) v.push_back(y0 + y0 / (u128)n * (u128)i + (u128)(2 * i + 1));
      return v;
    };
    auto walk = [&](const std::vector<u128>& v, int threads) {
      double units = 0;
      u64 steps = 0, sink = 0;
      for (u128 y : v) units += (double)cbrtl((long double)y);
      const double t0 = now_seconds();
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(+ : steps, sink)
      for (size_t i = 0; i < v.size(); ++i) {
        u64 st = 0;
        sink += D_odd_walk(v[i], &st);
        steps += st;
      }
      return std::make_tuple(now_seconds() - t0, units, steps, sink);
    };
    j.object("cpu_walk");
    auto [s1, u1, st1, k1] = walk(ys(4), 1);
    j.object("one_thread").integer("y", 4).number("seconds", s1).number("ns_per_cbrt_y", 1e9 * s1 / u1);
    j.number("steps_per_cbrt_y", (double)st1 / u1).end();
    auto [sN, uN, stN, kN] = walk(ys(2 * max_threads), max_threads);
    j.object("all_threads").integer("threads", (u64)max_threads).integer("y", (u64)(2 * max_threads));
    j.number("seconds", sN).number("wall_ns_per_cbrt_y", 1e9 * sN / uN);
    j.number("thread_ns_per_cbrt_y", 1e9 * sN * max_threads / uN).end();
    j.integer("checksum", (k1 + kN) & 1).end();
    fprintf(stderr, "[bench] CPU walk: %.2f ns per y^(1/3) at 1 thread (%.0f s)\n", 1e9 * s1 / u1,
            now_seconds() - start);
    const std::vector<u128> v = ys(64);
    double divisions = 0;
    u64 sink = 0;
    const double t0 = now_seconds();
    for (u128 y : v) {
      const u64 s = isqrt(y), s_odd = (s & 1) ? s : s - 1, top = std::min(small_quotient_start(y), s_odd + 2);
      divisions += (double)(top / 2);
      sink += cpu_columns(y, top);
    }
    const double seconds = now_seconds() - t0;
    j.object("cpu_parts").integer("y", 64).number("divisions", divisions);
    j.number("ns_per_division", 1e9 * seconds / divisions).integer("checksum", sink & 1).end();
  }
  j.number("bench_seconds", now_seconds() - start);
  const std::string out = j.finish();
  fputs(out.c_str(), stdout);
  if (!json_path.empty() && !platform::write_file_atomic(json_path, out)) {
    fprintf(stderr, "writing %s failed\n", json_path.c_str());
    return EXIT_FAILED_TEST;
  }
  return EXIT_OK;
}

}  // namespace pipeline
