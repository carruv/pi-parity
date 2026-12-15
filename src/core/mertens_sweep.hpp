// The Mertens sweep: one segmented sieve of μ over [1, L2] that produces every value of M the formula needs and,
// on the way, the whole tail Σ_{u odd ≤ U} τ(u) M'(t_u) of T_odd.
//
// All values of M that are needed lie on S = {t_n = ⌊sqrt(x/n)⌋} (⌊t_n/k⌋ = t_{nk²}).
//  - For n <= N0s (t_n > L2) the recursion of grouped_s.hpp gives
//      M(t_n) = 1 - Σ_{k=2..K} M(⌊t_n/k⌋) - Σ_{q ≤ s} M(q) (⌊t/q⌋ - ⌊t/(q+1)⌋),  s = ⌊sqrt t⌋,  K = ⌊t/(s+1)⌋.
//    The terms with nk² <= N0s are "big" values M(t_{nk²}), computed for decreasing n at the end ("phase B").
//    The terms with nk² > N0s have argument v = ⌊t_n/k⌋ <= L2: they are collected ON THE FLY while the sweep passes
//    v ("requests"): for each n a pointer k goes down from K, so that v = ⌊t_n/k⌋ goes up; n waits in the bucket of
//    the round that contains its next v.
//  - The sweep of v in [1, L2] (μ by segments, then M and M' = Σ_{d odd ≤ v} μ(d)) also feeds the tail: for
//    t in [z+1, L2] the u with t_u = t, u in (x/(t+1)², x/t²] ∩ (N0s, U], u odd, contribute τ(u)·M'(t) (τ by a
//    second segmented sieve).
//  - The tail for u <= N0s uses M'(t_u) = Σ_j M(t_{u·4^j}), with big values or single "point" requests collected in
//    the sweep. M'(z) is a point request too.
// Rounds: `threads` contiguous segments of 2^segment_bits values are sieved in parallel (values relative to the
// segment start), then turned into absolute values by prefix sums; then the requests, the point requests and the
// tail of the round are served in parallel from the absolute values. M mod 2^8 (MT = uint8_t) is enough for T mod 4;
// MT = int32_t gives M mod 2^32 for the 32-bit checks.
// Types: n <= N0s < 2^32 (N0s ~ x^(1/5)); k <= K <= 2^26.75 for x <= 2^107 (stored in u32); U, L2 and all counts
// in u64; the tail is accumulated mod 2^64.
#pragma once
#include <omp.h>

#include <algorithm>
#include <functional>
#include <vector>

#include "int_math.hpp"
#include "sieve.hpp"

namespace pp {

template <class MT>
struct SweepResult {
  u64 N0s = 0, L2 = 0;
  std::vector<MT> big_M;  // M(t_n), 1 <= n <= N0s
  u64 tail = 0;           // Σ_{u odd ≤ U} τ(u) M'(t_u)   (mod 2^64)
  u64 M_odd_z = 0;        // M'(z)
  // counters (deterministic) and wall-clock seconds by part
  u64 requests = 0, point_requests = 0, tau_values = 0;
  double seconds_mu_sieve = 0, seconds_requests = 0, seconds_tail = 0, seconds_phase_B = 0, seconds_setup = 0;
  double seconds_total = 0;
  double memory_bytes = 0;
  // check values M(v) mod 2^bits(MT) for the requested v <= L2, in the order given; v > L2 are not computed
  std::vector<u64> check_values;
  std::vector<u8> check_done;
};

template <class MT>
SweepResult<MT> mertens_sweep(u128 x, u64 L2, u64 z, u64 U, int segment_bits,
                              const std::function<void(double)>& progress = nullptr,
                              const std::vector<u64>& check_points = {}) {
  SweepResult<MT> o;
  Timer total_timer;
  const u64 r = isqrt(x);
  L2 = std::max<u64>(std::min(L2, r), std::min<u64>(r, std::max<u64>(z, 2)));
  o.L2 = L2;
  const u64 N0s = (u64)(x / ((u128)(L2 + 1) * (L2 + 1)));
  o.N0s = N0s;
  std::vector<u64> t(N0s + 1, 0);  // t[n] = ⌊sqrt(x/n)⌋
#pragma omp parallel for schedule(static)
  for (u64 n = 1; n <= N0s; ++n) t[n] = isqrt(x / n);
  const u64 small_table_size = (N0s ? isqrt(t[1]) : 0) + 2;  // M(q) for q <= s = ⌊sqrt t_n⌋
  const std::vector<MT> small_M = mertens_table<MT>(std::max<u64>(small_table_size, 16));

  // ---- requests of the big n: M(⌊t_n/k⌋) for k_low(n) <= k <= K(n), where k_low(n) = smallest k with nk² > N0s
  // (inside a parallel region, as in the cpu-fallback test, the inner team has one thread)
  const int threads = omp_in_parallel() ? 1 : omp_get_max_threads();
  u64 segment = 1ULL << segment_bits;
  constexpr u64 MIN_SEGMENT = 4096;
  while (segment > MIN_SEGMENT && (segment >> 1) * (u64)threads >= L2) segment >>= 1;  // small x: no huge segments
  const u64 round_size = segment * (u64)threads;
  const u64 rounds = (L2 + round_size - 1) / round_size;
  auto round_of = [&](u64 v) { return (v - 1) / round_size; };
  std::vector<u32> k_next(N0s + 1, 0), k_low(N0s + 1, 0);
  std::vector<u64> v_next(N0s + 1, 0), request_sum(N0s + 1, 0);
  std::vector<std::vector<u32>> bucket(rounds);
  for (u64 n = 1; n <= N0s; ++n) {
    const u64 tn = t[n], s = isqrt(tn), K = tn / (s + 1);
    u64 k = std::max<u64>(2, isqrt(N0s / n));
    while (k > 2 && (u128)n * (k - 1) * (k - 1) > N0s) --k;
    while ((u128)n * k * k <= N0s) ++k;
    if (k <= K) {
      k_next[n] = (u32)K;
      k_low[n] = (u32)k;
      v_next[n] = tn / K;
      bucket[round_of(v_next[n])].push_back((u32)n);
    }
  }

  // ---- point requests: M(⌊t_u/2^j⌋) for odd u <= min(U, N0s) with u·4^j > N0s; then M'(z); then the check points
  struct Point {
    u64 v;
    u32 id;
    bool odd;  // true: M'(v) instead of M(v)
  };
  std::vector<Point> points;
  const u64 u_limit = std::min<u64>(U, N0s);
  for (u64 u = 1; u <= u_limit; u += 2)
    for (u64 j = 0;; ++j) {
      const u64 tv = t[u] >> j;
      if (tv == 0) break;
      const u128 m = (u128)u << (2 * j);
      if (m <= N0s) continue;
      points.push_back({tv, (u32)points.size(), false});
    }
  const u32 id_z = (u32)points.size();
  if (z >= 1) points.push_back({z, id_z, true});
  std::vector<u32> id_check(check_points.size(), 0);
  o.check_values.assign(check_points.size(), 0);
  o.check_done.assign(check_points.size(), 0);
  for (size_t i = 0; i < check_points.size(); ++i)
    if (check_points[i] >= 1 && check_points[i] <= L2) {
      id_check[i] = (u32)points.size();
      o.check_done[i] = 1;
      points.push_back({check_points[i], id_check[i], false});
    }
  std::vector<u64> point_value(points.size(), 0);
  std::vector<Point> sorted_points = points;
  std::sort(sorted_points.begin(), sorted_points.end(), [](const Point& a, const Point& b) { return a.v < b.v; });
  o.point_requests = points.size();

  // ---- sweep
  const auto primes = primes_up_to(isqrt(L2) + 1);
  std::vector<MT> M(round_size), M_odd(round_size);  // values of the current round, index v - round_start
  std::vector<std::vector<signed char>> mu(threads, std::vector<signed char>(segment));
  std::vector<std::vector<u64>> product(threads, std::vector<u64>(segment));
  std::vector<i64> segment_sum(threads), segment_sum_odd(threads);
  std::vector<std::vector<std::pair<u64, u32>>> moved(threads);  // (round, n) of requests that continue later
  MT base_M = 0, base_M_odd = 0;
  u64 tail = 0, requests = 0;
  size_t next_point = 0;
  o.seconds_setup = total_timer.seconds();
  o.memory_bytes = (double)(N0s + 1) * (8 * 3 + 4 * 2 + sizeof(MT)) + 2.0 * round_size * sizeof(MT) +
                   threads * segment * 9.0 + points.size() * 24.0;
  for (u64 round = 0; round < rounds; ++round) {
    const u64 R0 = 1 + round * round_size, R1 = std::min(L2 + 1, R0 + round_size);  // values v in [R0, R1)
    Timer sieve_timer;
#pragma omp parallel num_threads(threads)
    {
      const int id = omp_get_thread_num();
      const u64 A = R0 + (u64)id * segment, B = std::min(R1, A + segment);
      i64 m = 0, m_odd = 0;
      if (A < B) {
        mobius_segment(A, B, primes, mu[id].data(), product[id].data());
        for (u64 v = A; v < B; ++v) {
          const int mv = mu[id][v - A];
          m += mv;
          if (v & 1) m_odd += mv;
          M[v - R0] = (MT)m;
          M_odd[v - R0] = (MT)m_odd;
        }
      }
      segment_sum[id] = m;
      segment_sum_odd[id] = m_odd;
#pragma omp barrier
      i64 offset = (i64)mertens_value(base_M), offset_odd = (i64)mertens_value(base_M_odd);
      for (int j = 0; j < id; ++j) {
        offset += segment_sum[j];
        offset_odd += segment_sum_odd[j];
      }
      for (u64 v = A; v < B; ++v) {
        M[v - R0] = (MT)(M[v - R0] + (MT)offset);
        M_odd[v - R0] = (MT)(M_odd[v - R0] + (MT)offset_odd);
      }
    }
    o.seconds_mu_sieve += sieve_timer.seconds();

    // requests of the big n waiting in this round
    Timer request_timer;
    auto& waiting = bucket[round];
    u64 served = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : served)
    for (size_t i = 0; i < waiting.size(); ++i) {
      const u32 n = waiting[i];
      const int id = omp_get_thread_num();
      u64 v = v_next[n], sum = 0;
      u32 k = k_next[n];
      bool done = false;
      while (v < R1) {
        sum += mertens_value(M[v - R0]);
        ++served;
        if (--k < k_low[n]) {
          done = true;
          break;
        }
        v = t[n] / k;
      }
      request_sum[n] += sum;
      k_next[n] = k;
      v_next[n] = v;
      if (!done) moved[id].emplace_back(round_of(v), n);
    }
    requests += served;
    for (int j = 0; j < threads; ++j) {
      for (auto& e : moved[j]) bucket[e.first].push_back(e.second);
      moved[j].clear();
    }
    std::vector<u32>().swap(waiting);
    while (next_point < sorted_points.size() && sorted_points[next_point].v < R1) {
      const Point& p = sorted_points[next_point];
      point_value[p.id] = p.odd ? mertens_value(M_odd[p.v - R0]) : mertens_value(M[p.v - R0]);
      ++next_point;
    }
    o.seconds_requests += request_timer.seconds();

    // tail: t in [max(R0, z+1), R1), u in (x/(t+1)², x/t²] ∩ (N0s, U], u odd
    Timer tail_timer;
    const u64 tA = std::max(R0, z + 1), tB = R1;
    if (tA < tB) {
      constexpr u64 T_PER_TASK = 2048;
      const u64 tasks = (tB - tA + T_PER_TASK - 1) / T_PER_TASK;
      u64 round_tail = 0, tau_values = 0;
#pragma omp parallel reduction(+ : round_tail, tau_values)
      {
        std::vector<u32> tau;
#pragma omp for schedule(dynamic, 1)
        for (u64 task = 0; task < tasks; ++task) {
          const u64 t_start = tA + task * T_PER_TASK,
                    t_end = std::min(tB, t_start + T_PER_TASK);  // t in [t_start, t_end)
          u64 u_lo = (u64)(x / ((u128)t_end * t_end)) + 1;
          const u64 u_hi = (u64)std::min<u128>(x / ((u128)t_start * t_start), U);
          u_lo = std::max(u_lo, N0s + 1);
          if (u_lo > u_hi) continue;
          constexpr u64 TAU_SEGMENT = 1 << 16;  // fits in cache (with 2^22 the tail was limited by memory bandwidth)
          for (u64 c0 = u_lo; c0 <= u_hi; c0 += TAU_SEGMENT) {
            const u64 c1 = std::min(u_hi + 1, c0 + TAU_SEGMENT);
            tau.resize(c1 - c0);
            divisor_count_segment(c0, c1, tau.data());
            tau_values += c1 - c0;
            u64 u = c0 | 1;
            while (u < c1) {
              const u64 tv = isqrt(x / u);
              const u64 last = (u64)std::min<u128>(x / ((u128)tv * tv), c1 - 1);  // last u with t_u = tv
              u64 tau_sum = 0;
              for (u64 w = u; w <= last; w += 2) tau_sum += tau[w - c0];
              round_tail += tau_sum * mertens_value(M_odd[tv - R0]);
              u = last + 1;
              if (!(u & 1)) ++u;
            }
          }
        }
      }
      tail += round_tail;
      o.tau_values += tau_values;
    }
    o.seconds_tail += tail_timer.seconds();
    if (progress) progress((double)(R1 - 1) / (double)L2);
    base_M = M[R1 - 1 - R0];
    base_M_odd = M_odd[R1 - 1 - R0];
  }
  o.requests = requests;

  // ---- phase B: M(t_n) for decreasing n, by levels (N0s/4, N0s]
  Timer phase_B_timer;
  o.big_M.assign(N0s + 1, 0);
  u64 level_hi = N0s;
  while (level_hi >= 1) {
    const u64 level_lo = level_hi / 4;
#pragma omp parallel for schedule(dynamic, 16)
    for (u64 n = level_lo + 1; n <= level_hi; ++n) {
      const u64 tn = t[n], s = isqrt(tn), K = tn / (s + 1);
      u64 m = 1;
      for (u64 k = 2; k <= K; ++k) {
        const u128 nk2 = (u128)n * k * k;
        if (nk2 > N0s) break;
        m -= mertens_value(o.big_M[(u64)nk2]);
      }
      m -= request_sum[n];
      for (u64 q = 1; q <= s; ++q) m -= mertens_value(small_M[q]) * (tn / q - tn / (q + 1));
      o.big_M[n] = (MT)m;
    }
    level_hi = level_lo;
  }
  o.seconds_phase_B = phase_B_timer.seconds();

  // ---- tail for u <= min(U, N0s): M'(t_u) = Σ_j M(t_{u·4^j})
  Timer small_tail_timer;
  if (u_limit >= 1) {
    std::vector<u32> tau(u_limit + 1);
    divisor_count_segment(1, u_limit + 1, tau.data() + 1);
    o.tau_values += u_limit;
    u64 small_tail = 0, point = 0;
    for (u64 u = 1; u <= u_limit; u += 2) {
      u64 m = 0;
      for (u64 j = 0;; ++j) {
        const u64 tv = t[u] >> j;
        if (tv == 0) break;
        const u128 index = (u128)u << (2 * j);
        m += index <= N0s ? mertens_value(o.big_M[(u64)index]) : point_value[point++];
      }
      small_tail += (u64)tau[u] * m;
    }
    tail += small_tail;
  }
  o.seconds_tail += small_tail_timer.seconds();
  o.tail = tail;
  o.M_odd_z = z >= 1 ? point_value[id_z] : 0;
  for (size_t i = 0; i < check_points.size(); ++i)
    if (o.check_done[i]) o.check_values[i] = point_value[id_check[i]];
  o.seconds_total = total_timer.seconds();
  return o;
}

}  // namespace pp
