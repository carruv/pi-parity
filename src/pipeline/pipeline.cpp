// The pipeline: parameters and zones, the CPU workers, checkpoints, the Mertens sweep, and the final assembly of
// T_odd(x) and of the parity of π(x). The GPU side is in gpu_feeder.cpp; the overview is in pipeline.hpp.
#include "pipeline.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <random>
#include <thread>
#include <vector>

#include "../core/grouped_s.hpp"
#include "../core/mertens_sweep.hpp"
#include "checkpoint.hpp"
#include "json_writer.hpp"
#include "pipeline_state.hpp"
#include "platform.hpp"

namespace pipeline {

using platform::log_printf;
using platform::now_seconds;

// M(10^j) mod 256 for j = 0..23, from the b-file of OEIS A084237 (data/oeis/b084237.txt). The sweep computes
// M(10^j) for every 10^j <= L2 and compares: a cheap check of the sieve of μ inside every run.
static const u8 MERTENS_POWERS_OF_10_MOD_256[24] = {1,   255, 1,   2,  233, 208, 212, 13,  136, 34, 70,  208,
                                                    158, 30,  201, 11, 211, 146, 172, 171, 18,  19, 152, 41};

// μ(d) for odd d <= z, at index (d - 1)/2 (segmented sieve, in parallel).
static std::vector<int8_t> mobius_of_odd(u64 z) {
  std::vector<int8_t> mu((z + 1) / 2 + 1, 0);
  const auto primes = primes_up_to(isqrt(z) + 1);
  const u64 SEGMENT = 1 << 20;
  const u64 segments = z / SEGMENT + 1;
#pragma omp parallel
  {
    std::vector<signed char> m(SEGMENT);
    std::vector<u64> product(SEGMENT);
#pragma omp for schedule(dynamic, 1)
    for (u64 s = 0; s < segments; ++s) {
      const u64 lo = 1 + s * SEGMENT, hi = std::min(z + 1, lo + SEGMENT);
      if (lo >= hi) continue;
      mobius_segment(lo, hi, primes, m.data(), product.data());
      for (u64 d = lo | 1; d < hi; d += 2) mu[(d - 1) / 2] = m[d - lo];
    }
  }
  return mu;
}

namespace {

class Run {
 public:
  Run(const RunParams& P, bool quiet) : P_(P), quiet_(quiet) {}
  Result execute();

 private:
  void setup();
  void resume_from_checkpoint();
  void write_progress(const char* phase, double fraction, bool force);
  // CPU work
  bool take_cpu_part();
  u64 claim_walk();
  void walk(u64 d);
  bool take_recheck();
  int cpu_step(bool walk_first);
  void checkpoint(bool final_stop);
  void run_sweep();
  void finish(Result& R);

  const RunParams& P_;
  const bool quiet_;
  PipelineState s_;
  Result R_{};
  u64 recheck_ppm_ = 0;  // recheck fraction in parts per million (saved in the checkpoint)
  bool sweep_done_ = false;
  u64 sweep_tail_ = 0, sweep_M_odd_z_ = 0;
  SweepStats sweep_stats_;
  u64 mertens_checked_ = 0, mertens_different_ = 0;
  int all_threads_ = 1, early_threads_ = 0;
  // progress file
  std::mutex progress_mutex_;
  double last_progress_ = -1e9, last_checkpoint_done_ = -1;
};

void Run::setup() {
  const u128 x = P_.x;
  s_.params = &P_;
  s_.quiet = quiet_;
  s_.x = x;
  s_.start_time = now_seconds();
  const u64 r = isqrt(x);
  u64 z = std::max<u64>(1, floor_scaled_root(x, 2, 7, (long double)P_.zk));
  z = std::min(z, r);
  s_.z = z;
  s_.U = (u64)(x / ((u128)(z + 1) * (z + 1)));
  // d0: smallest d with x/d² < 2^60
  u64 d0 = isqrt(x >> 60);
  while (d0 && x / ((u128)d0 * d0) < Y_64BIT) --d0;
  while (d0 == 0 || x / ((u128)d0 * d0) >= Y_64BIT) ++d0;
  s_.d0 = d0;
  // large d: y = x/d² > ymax_walk; d_large_end = smallest d with y <= ymax_walk (1 = no large d)
  if (P_.ymax_walk < Y_64BIT) {
    log_printf("ERROR: --ymax-walk below 2^60 (the large d must use the 64-bit kernels)\n");
    exit(EXIT_BAD_ARGUMENTS);
  }
  u64 d_large_end = 1;
  if (!P_.cpu_only && x > P_.ymax_walk) {
    d_large_end = std::max<u64>(1, isqrt(x / P_.ymax_walk));
    while (d_large_end > 1 && x / ((u128)(d_large_end - 1) * (d_large_end - 1)) <= P_.ymax_walk) --d_large_end;
    while (x / ((u128)d_large_end * d_large_end) > P_.ymax_walk) ++d_large_end;
  }
  s_.d_large_end = d_large_end;
  if (!quiet_) {
    log_printf(
        "[parameters] x=%s z=%llu (zk=%.3g) U=%llu d0=%llu block_length=%u batch=%d cpu_only=%d M=%s checkpoint=%s "
        "c=%g\n",
        to_string(x).c_str(), (unsigned long long)z, P_.zk, (unsigned long long)s_.U, (unsigned long long)d0,
        P_.block_length, P_.batch, (int)P_.cpu_only, P_.m32 ? "mod 2^32" : "mod 2^8",
        P_.checkpoint_file.empty() ? "-" : P_.checkpoint_file.c_str(), P_.c);
    log_printf("[parameters] ymax_walk=%s: d < %llu on the GPU (large d); recheck of %.4g%% of the GPU blocks\n",
               to_string(P_.ymax_walk).c_str(), (unsigned long long)d_large_end, 100 * P_.recheck_fraction);
  }
  s_.mu_odd = mobius_of_odd(z);
  s_.z_odd = (z & 1) ? z : z - 1;
  s_.cpu_next = d_large_end | 1;  // the walks start at the first odd d with y <= ymax_walk
  s_.feeder.zone_c_next = s_.z_odd;
  {  // zone B: odd d < d0
    u64 b = d0 > 1 ? d0 - 1 : 0;
    if (b && !(b & 1)) --b;
    s_.gpu_next = std::min<u64>(b, s_.z_odd);
  }
  if (s_.z_odd < d0) s_.feeder.zone_c_next = 0;  // no zone C
  s_.use_gpu = !P_.cpu_only;
  // fixed cut: CPU for d < dstar, GPU for d >= dstar, only inside zone B (gpu_next = largest odd d of zone B)
  if (s_.use_gpu && P_.dstar) s_.dstar_fixed = s_.gpu_next ? std::min<u64>(P_.dstar, s_.gpu_next + 2) : 1;
  s_.recheck_seed = P_.recheck_seed;
  if (!s_.recheck_seed) {
    std::random_device rd;
    s_.recheck_seed = ((u64)rd() << 32) ^ (u64)rd() ^ (u64)time(nullptr);
  }
  recheck_ppm_ = (u64)llround(P_.recheck_fraction * 1e6);
  s_.recheck_threshold = P_.recheck_fraction <= 0   ? 0
                         : P_.recheck_fraction >= 1 ? ~0ULL
                                                    : (u64)(P_.recheck_fraction * 18446744073709551615.0);
  all_threads_ = omp_get_max_threads();
  s_.feed_threads = P_.feed_threads >= 0 ? P_.feed_threads : std::max(1, all_threads_ / 8);
  early_threads_ = P_.early_walk_threads >= 0 ? P_.early_walk_threads : std::max(1, all_threads_ / 8);
  if (early_threads_ >= all_threads_) early_threads_ = all_threads_ - 1;
  if (omp_in_parallel()) early_threads_ = 0;  // cpu-fallback test: one pipeline per thread
}

void Run::resume_from_checkpoint() {
  Checkpoint c;
  const u128 x = P_.x;
  if (!load_checkpoint(P_.checkpoint_file, c) || c.x_lo != (u64)x || c.x_hi != (u64)(x >> 64) || c.z != s_.z ||
      c.block_length != P_.block_length || c.dstar_fixed != s_.dstar_fixed || c.m_bits != (P_.m32 ? 32u : 8u) ||
      c.ymax_lo != (u64)P_.ymax_walk || c.ymax_hi != (u64)(P_.ymax_walk >> 64) || c.recheck_ppm != recheck_ppm_) {
    log_printf("[checkpoint] file %s missing, corrupt or taken with other parameters: stopping\n",
               P_.checkpoint_file.c_str());
    exit(EXIT_BAD_CHECKPOINT);
  }
  s_.cpu_next = c.cpu_next;
  s_.gpu_next = c.gpu_next;
  s_.feeder = c.feeder;
  s_.sums = c.sums;
  for (u64 i = 0; i < c.open_walks && i < (u64)Checkpoint::MAX_OPEN_WALKS; ++i)
    s_.walks_to_redo.push_back(c.open_walk_d[i]);
  sweep_done_ = c.sweep_done;
  sweep_tail_ = c.sweep_tail;
  sweep_M_odd_z_ = c.sweep_M_odd_z;
  sweep_stats_ = c.sweep;
  s_.recheck_seed = c.recheck_seed;
  mertens_checked_ = c.mertens_checked;
  mertens_different_ = c.mertens_different;
  log_printf("[checkpoint] resumed: cpu_next=%llu gpu_next=%llu zone_c_next=%llu current_d=%llu, walks to redo %llu\n",
             (unsigned long long)c.cpu_next, (unsigned long long)c.gpu_next, (unsigned long long)c.feeder.zone_c_next,
             (unsigned long long)c.feeder.current_d, (unsigned long long)c.open_walks);
}

// Progress file (JSON), rewritten atomically at most every 2 s (always with force).
void Run::write_progress(const char* phase, double fraction, bool force) {
  if (P_.progress_file.empty()) return;
  std::lock_guard<std::mutex> lock(progress_mutex_);
  const double t = now_seconds();
  if (!force && t - last_progress_ < 2) return;
  last_progress_ = t;
  JsonWriter j;
  j.string("x", to_string(s_.x)).string("phase", phase).number("phase_fraction", fraction);
  j.number("seconds", t - s_.start_time).number("last_checkpoint_seconds", last_checkpoint_done_);
  j.integer("z", s_.z).integer("d0", s_.d0).integer("cpu_next", s_.cpu_next).integer("gpu_next", s_.gpu_next);
  j.integer("zone_c_next", s_.feeder.zone_c_next).integer("dstar_fixed", s_.dstar_fixed);
  j.number("gpu_terms", s_.sums.terms[0] + s_.sums.terms[1] + s_.sums.terms[2] + s_.sums.terms[3]);
  j.integer("walked_d", s_.sums.walked_d).integer("block_errors", s_.sums.block_errors);
  j.integer("unix_time", (u64)time(nullptr));
  platform::write_file_atomic(P_.progress_file, j.finish());
}

// ---- CPU work. Each step takes one item: a CPU part of a GPU d, a walk, or a recheck of a GPU block.

bool Run::take_cpu_part() {
  u64 item = 0;
  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    if (!s_.cpu_part_queue.empty()) {
      item = s_.cpu_part_queue.front();
      s_.cpu_part_queue.pop_front();
    }
  }
  if (!item) return false;
  const double t = now_seconds();
  const u64 d = item & ~WHOLE_D_ODD_FLAG;
  const u128 y = s_.x / ((u128)d * d);
  const u64 v = (item & WHOLE_D_ODD_FLAG) ? D_odd_walk(y) : cpu_part(y);
  std::lock_guard<std::mutex> lock(s_.sums_mutex);
  s_.sums.cpu_parts += s_.mu(d) > 0 ? v : (u64)0 - v;
  ++s_.sums.cpu_part_d;
  s_.sums.cpu_part_seconds += now_seconds() - t;
  return true;
}

// Takes the next d of zone A (going up: the most expensive first). The d enters open_walks while the worker is
// still "busy"; the walk itself then runs as "not busy", so a checkpoint does not wait for it: it saves the open
// walks, which are redone after a resume. Adding the result and leaving open_walks happen under sums_mutex, the
// lock under which the checkpoint copies the sums: no walk is lost or counted twice.
u64 Run::claim_walk() {
  u64 d = 0;
  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    if (!s_.walks_to_redo.empty()) {
      d = s_.walks_to_redo.front();
      s_.walks_to_redo.pop_front();
    } else {
      const u64 limit = s_.use_gpu ? (s_.dstar_fixed ? s_.dstar_fixed - 1 : s_.gpu_next) : s_.z_odd;
      while (s_.cpu_next <= limit) {
        const u64 c = s_.cpu_next;
        s_.cpu_next += 2;
        if (s_.mu(c) != 0) {
          d = c;
          break;
        }
      }
    }
  }
  if (d) {
    std::lock_guard<std::mutex> lock(s_.sums_mutex);
    s_.open_walks.insert(d);
  }
  return d;
}

void Run::walk(u64 d) {
  const double t = now_seconds();
  const u128 y = s_.x / ((u128)d * d);
  u64 steps = 0;
  const u64 v = D_odd_walk(y, &steps);
  std::lock_guard<std::mutex> lock(s_.sums_mutex);
  s_.sums.walk += s_.mu(d) > 0 ? v : (u64)0 - v;
  ++s_.sums.walked_d;
  s_.sums.walk_steps += steps;
  s_.sums.walk_seconds += now_seconds() - t;
  s_.open_walks.erase(d);
}

bool Run::take_recheck() {
  RecheckJob job;
  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    if (s_.recheck_queue.empty()) return false;
    job = s_.recheck_queue.front();
    s_.recheck_queue.pop_front();
  }
  const u32 expected = block_acc_by_division(job.y, job.a_hi, job.a_lo);
  std::lock_guard<std::mutex> lock(s_.sums_mutex);
  ++s_.sums.rechecked_blocks;
  s_.sums.rechecked_terms += (job.a_hi - job.a_lo) / 2 + 1;
  if (expected != job.gpu_acc) {
    ++s_.sums.recheck_differences;
    log_printf("[recheck] DIFFERENCE: y=%s a in [%llu, %llu]: GPU %u, divisions %u\n", to_string(job.y).c_str(),
               (unsigned long long)job.a_lo, (unsigned long long)job.a_hi, job.gpu_acc, expected);
  }
  return true;
}

// One step of CPU work: 0 = did something, 1 = nothing to do for now, 2 = all CPU work is done.
int Run::cpu_step(bool walk_first) {
  s_.busy++;
  if (s_.pause) {
    s_.busy--;
    return 1;
  }
  u64 d_walk = 0;
  bool did;
  if (walk_first)
    did = (d_walk = claim_walk()) != 0 || take_cpu_part() || take_recheck();
  else
    did = take_recheck() || take_cpu_part() || (d_walk = claim_walk()) != 0;
  s_.busy--;
  if (d_walk) walk(d_walk);
  if (did) return 0;
  std::lock_guard<std::mutex> lock(s_.mutex);
  return (s_.feeder_done && s_.cpu_part_queue.empty() && s_.recheck_queue.empty() && s_.walks_to_redo.empty()) ? 2 : 1;
}

// Checkpoint at rest: pause everything, finish the queued CPU parts and rechecks (in parallel: after the sweep the
// queue can hold tens of millions of d), copy the sums and the open walks, save. final_stop: stay stopped.
void Run::checkpoint(bool final_stop) {
  s_.pause = true;
  if (final_stop) s_.stop = true;
  while (s_.busy.load() > 0 || (s_.use_gpu && !s_.feeder_done && !s_.feeder_paused))
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  std::vector<u64> parts;
  std::vector<RecheckJob> rechecks;
  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    parts.assign(s_.cpu_part_queue.begin(), s_.cpu_part_queue.end());
    s_.cpu_part_queue.clear();
    rechecks.assign(s_.recheck_queue.begin(), s_.recheck_queue.end());
    s_.recheck_queue.clear();
  }
  u64 part_sum = 0, recheck_terms = 0, recheck_bad = 0;
  {
    const int n = std::max(1, all_threads_);
    std::vector<u64> sums(n, 0), terms(n, 0), bad(n, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < n; ++t)
      threads.emplace_back([&, t]() {
        for (size_t i = t; i < parts.size(); i += n) {
          const u64 item = parts[i], d = item & ~WHOLE_D_ODD_FLAG;
          const u128 y = s_.x / ((u128)d * d);
          const u64 v = (item & WHOLE_D_ODD_FLAG) ? D_odd_walk(y) : cpu_part(y);
          sums[t] += s_.mu(d) > 0 ? v : (u64)0 - v;
        }
        for (size_t i = t; i < rechecks.size(); i += n) {
          const RecheckJob& job = rechecks[i];
          terms[t] += (job.a_hi - job.a_lo) / 2 + 1;
          if (block_acc_by_division(job.y, job.a_hi, job.a_lo) != job.gpu_acc) ++bad[t];
        }
      });
    for (auto& th : threads) th.join();
    for (int t = 0; t < n; ++t) {
      part_sum += sums[t];
      recheck_terms += terms[t];
      recheck_bad += bad[t];
    }
  }
  Checkpoint c;
  {
    std::lock_guard<std::mutex> lock(s_.sums_mutex);  // walks still running: sums and open walks are copied together
    s_.sums.cpu_parts += part_sum;
    s_.sums.cpu_part_d += parts.size();
    s_.sums.rechecked_blocks += rechecks.size();
    s_.sums.rechecked_terms += recheck_terms;
    s_.sums.recheck_differences += recheck_bad;
    c.sums = s_.sums;
    std::vector<u64> open(s_.open_walks.begin(), s_.open_walks.end());
    {
      std::lock_guard<std::mutex> lock2(s_.mutex);
      open.insert(open.end(), s_.walks_to_redo.begin(), s_.walks_to_redo.end());
    }
    if (open.size() > (size_t)Checkpoint::MAX_OPEN_WALKS) {
      log_printf("[checkpoint] too many open walks (%llu): stopping\n", (unsigned long long)open.size());
      exit(EXIT_BAD_CHECKPOINT);
    }
    c.open_walks = open.size();
    for (size_t i = 0; i < open.size(); ++i) c.open_walk_d[i] = open[i];
  }
  const u128 x = P_.x;
  c.x_lo = (u64)x;
  c.x_hi = (u64)(x >> 64);
  c.z = s_.z;
  c.d0 = s_.d0;
  c.block_length = P_.block_length;
  c.dstar_fixed = s_.dstar_fixed;
  c.m_bits = P_.m32 ? 32 : 8;
  c.sweep = sweep_stats_;
  c.cpu_next = s_.cpu_next;
  c.gpu_next = s_.gpu_next;
  c.feeder = s_.feeder;
  c.sweep_done = sweep_done_;
  c.sweep_tail = sweep_tail_;
  c.sweep_M_odd_z = sweep_M_odd_z_;
  c.ymax_lo = (u64)P_.ymax_walk;
  c.ymax_hi = (u64)(P_.ymax_walk >> 64);
  c.recheck_seed = s_.recheck_seed;
  c.recheck_ppm = recheck_ppm_;
  c.mertens_checked = mertens_checked_;
  c.mertens_different = mertens_different_;
  const bool ok = save_checkpoint(P_.checkpoint_file, c);
  log_printf(
      "[checkpoint] %.1f s: saved %s (cpu_next=%llu gpu_next=%llu zone_c_next=%llu current_d=%llu open walks %llu)\n",
      now_seconds() - s_.start_time, ok ? "ok" : "FAILED", (unsigned long long)c.cpu_next,
      (unsigned long long)c.gpu_next, (unsigned long long)s_.feeder.zone_c_next,
      (unsigned long long)s_.feeder.current_d, (unsigned long long)c.open_walks);
  last_checkpoint_done_ = now_seconds() - s_.start_time;
  write_progress(final_stop ? "stopped" : "direct part", 0, true);
  if (!final_stop) s_.pause = false;
}

template <class MT>
static SweepResult<MT> sweep_with(const RunParams& P, u128 x, u64 L2, u64 z, u64 U, const std::vector<u64>& checks,
                                  const std::function<void(double)>& progress) {
  return mertens_sweep<MT>(x, L2, z, U, P.sweep_segment_bits, progress, checks);
}

void Run::run_sweep() {
  const u128 x = P_.x;
  const u64 L2 = std::max<u64>(1, floor_scaled_root(x, 2, 5, (long double)P_.c));
  std::vector<u64> powers_of_10;
  for (u64 v = 1, j = 0; j < 24 && v <= L2; ++j, v = v <= ~0ULL / 10 ? v * 10 : ~0ULL) powers_of_10.push_back(v);
  auto progress = [&](double f) { write_progress("sweep", f, false); };
  // the result is copied out of the typed sweep (M mod 2^8 or mod 2^32)
  u64 tail, M_odd_z, requests, point_requests, tau_values, sweep_L2, N0s;
  std::vector<u64> check_values;
  std::vector<u8> check_done;
  double t_mu, t_req, t_B, t_tail, t_setup, t_total, memory;
  auto take = [&](auto&& sw) {
    tail = sw.tail;
    M_odd_z = sw.M_odd_z;
    requests = sw.requests;
    point_requests = sw.point_requests;
    tau_values = sw.tau_values;
    sweep_L2 = sw.L2;
    N0s = sw.N0s;
    check_values = sw.check_values;
    check_done = sw.check_done;
    t_mu = sw.seconds_mu_sieve;
    t_req = sw.seconds_requests;
    t_B = sw.seconds_phase_B;
    t_tail = sw.seconds_tail;
    t_setup = sw.seconds_setup;
    t_total = sw.seconds_total;
    memory = sw.memory_bytes;
  };
  if (P_.m32)
    take(sweep_with<std::int32_t>(P_, x, L2, s_.z, s_.U, powers_of_10, progress));
  else
    take(sweep_with<u8>(P_, x, L2, s_.z, s_.U, powers_of_10, progress));
  // M(10^j) mod 256 against OEIS A084237
  mertens_checked_ = 0;
  mertens_different_ = 0;
  R_.mertens_checks.clear();
  R_.mertens_checks_ok.clear();
  for (size_t j = 0; j < powers_of_10.size(); ++j) {
    if (!check_done[j]) continue;
    const u64 v = check_values[j] & 0xff;
    R_.mertens_checks.push_back(v);
    R_.mertens_checks_ok.push_back(v == MERTENS_POWERS_OF_10_MOD_256[j]);
    ++mertens_checked_;
    if (v != MERTENS_POWERS_OF_10_MOD_256[j]) {
      ++mertens_different_;
      log_printf("[check] M(10^%llu) mod 256 = %llu, A084237: %u: DIFFERENT\n", (unsigned long long)j,
                 (unsigned long long)v, (unsigned)MERTENS_POWERS_OF_10_MOD_256[j]);
    }
  }
  if (!quiet_)
    log_printf("[check] M(10^j) mod 256, j = 0..%llu: %llu/%llu equal to A084237\n",
               (unsigned long long)(mertens_checked_ ? mertens_checked_ - 1 : 0),
               (unsigned long long)(mertens_checked_ - mertens_different_), (unsigned long long)mertens_checked_);
  if (mertens_different_) {
    log_printf("ERROR: the check of M(10^j) failed: stopping\n");
    exit(EXIT_MERTENS_CHECK_FAILED);
  }
  sweep_tail_ = tail;
  sweep_M_odd_z_ = M_odd_z;
  sweep_done_ = true;
  sweep_stats_.L2 = sweep_L2;
  sweep_stats_.N0s = N0s;
  sweep_stats_.requests = requests;
  sweep_stats_.point_requests = point_requests;
  sweep_stats_.tau_values = tau_values;
  sweep_stats_.seconds_mu_sieve = t_mu;
  sweep_stats_.seconds_requests = t_req;
  sweep_stats_.seconds_phase_B = t_B;
  sweep_stats_.seconds_tail = t_tail;
  sweep_stats_.seconds_setup = t_setup;
  sweep_stats_.seconds_total = t_total;
  sweep_stats_.memory_mb = memory / 1048576;
  if (!quiet_)
    log_printf(
        "[sweep] L2=%llu N0s=%llu: %.2f s (sieve of mu %.2f, requests %.2f, phase B %.2f, tail %.2f, setup %.2f), "
        "requests %llu, values of tau %llu, memory ~%.0f MB\n",
        (unsigned long long)sweep_L2, (unsigned long long)N0s, t_total, t_mu, t_req, t_B, t_tail, t_setup,
        (unsigned long long)requests, (unsigned long long)tau_values, memory / 1048576);
}

Result Run::execute() {
  setup();
  if (P_.resume && !P_.checkpoint_file.empty()) resume_from_checkpoint();
  write_progress("start", 0, true);

  // ---- the GPU feeder starts at once (it needs only μ)
  std::thread feeder;
  if (s_.use_gpu)
    feeder = std::thread([this]() { run_gpu_feeder(s_); });
  else
    s_.feeder_done = true;

  // ---- early walkers: start at t = 0 with the walks (from the most expensive d); the sweep, and after it the
  // OpenMP workers, use the other all_threads_ - early_threads_ threads
  std::vector<std::thread> early;
  for (int i = 0; i < early_threads_; ++i)
    early.emplace_back([this]() {
      while (!s_.stop) {
        if (s_.pause) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          continue;
        }
        const int r = cpu_step(true);
        if (r == 2) break;
        if (r == 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
  omp_set_num_threads(std::max(1, all_threads_ - early_threads_));

  // ---- periodic checkpoints during the sweep: a separate thread saves GPU, walks and CPU parts; the sweep itself
  // is not saved (sweep_done = 0) and is repeated after a resume
  double last_checkpoint = now_seconds() - P_.checkpoint_every;  // first checkpoint right after the sweep
  bool stopped = false;
  std::atomic<bool> sweep_running{true};
  std::thread sweep_checkpoints;
  if (!P_.checkpoint_file.empty() && !sweep_done_)
    sweep_checkpoints = std::thread([&]() {
      double last = now_seconds();
      while (sweep_running) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (sweep_running && now_seconds() - last >= P_.checkpoint_every) {
          checkpoint(false);
          last = now_seconds();
        }
      }
    });

  // ---- the Mertens sweep and the tail, in parallel with the GPU and the first walks
  const double sweep_start = now_seconds();
  if (!sweep_done_) run_sweep();
  sweep_running = false;
  if (sweep_checkpoints.joinable()) sweep_checkpoints.join();
  R_.sweep_wall_seconds = now_seconds() - sweep_start;
  s_.sums.tail = sweep_tail_;

  // ---- CPU workers after the sweep (all OpenMP threads)
#pragma omp parallel
  {
    const bool master = omp_get_thread_num() == 0;
    while (true) {
      if (master && !P_.checkpoint_file.empty()) {
        const double t = now_seconds();
        if (P_.stop_after > 0 && t - s_.start_time >= P_.stop_after && !stopped) {
          checkpoint(true);
          stopped = true;
        } else if (t - last_checkpoint >= P_.checkpoint_every && !s_.stop) {
          checkpoint(false);
          last_checkpoint = now_seconds();
        }
      }
      if (master) write_progress("direct part", 0, false);
      if (s_.stop) break;
      if (s_.pause) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        continue;
      }
      const int r = cpu_step(false);
      if (r == 2) break;
      if (r == 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  for (auto& t : early) t.join();
  omp_set_num_threads(all_threads_);
  if (feeder.joinable()) {
    if (stopped) s_.pause = false;
    feeder.join();
  }
  R_.dstar_fixed = s_.dstar_fixed;
  R_.sweep = sweep_stats_;
  R_.recheck_seed = s_.recheck_seed;
  R_.feed_threads = s_.feed_threads;
  R_.early_walk_threads = early_threads_;
  R_.z = s_.z;
  R_.d0 = s_.d0;
  R_.U = s_.U;
  R_.d_large_end = s_.d_large_end;
  if (stopped) {
    log_printf("[checkpoint] stopped on request after %.1f s\n", now_seconds() - s_.start_time);
    R_.complete = false;
    R_.sums = s_.sums;
    R_.threads = omp_get_max_threads();
    R_.seconds = now_seconds() - s_.start_time;
    return R_;
  }
  R_.cpu_end_seconds = now_seconds() - s_.start_time;
  finish(R_);
  return R_;
}

// T_odd = walk + GPU + CPU parts + tail - D_odd(U) M'(z), then T mod 4 and the parity of π(x).
void Run::finish(Result& R) {
  const u128 x = P_.x;
  const Sums& a = s_.sums;
  R.D_odd_U = D_odd_walk(s_.U);
  R.M_odd_z = sweep_M_odd_z_;
  R.dstar = s_.dstar_fixed ? s_.dstar_fixed : s_.cpu_next;  // CPU d < d*, GPU d >= d* (zone B)
  R.gpu_end_seconds = s_.gpu_end_seconds;
  R.threads = omp_get_max_threads();
  R.T_odd = a.walk + a.gpu + a.cpu_parts + a.tail - R.D_odd_U * R.M_odd_z;
  int log2_x = 0;
  for (u128 t = x; t > 1; t >>= 1) ++log2_x;
  R.T_mod4 = (R.T_odd + 2 * (u64)log2_x) & 3;
  if (!(R.T_mod4 & 1)) {
    log_printf("ERROR: T(x) is even\n");
    exit(EXIT_T_EVEN);
  }
  int parity = (int)((R.T_mod4 >> 1) & 1);
  R.roots.clear();
  for (int k = 2;; ++k) {
    const u64 root = iroot(x, k);
    if (root < 2) break;
    const int p = pi_parity(root);
    R.roots.push_back({k, root, p});
    parity ^= p;
  }
  R.mertens_checked = mertens_checked_;
  R.mertens_different = mertens_different_;
  R.parity = parity;
  R.sums = a;
  R.seconds = now_seconds() - s_.start_time;
  R.complete = true;
  write_progress("finished", 1, true);
  if (!quiet_) {
    log_printf(
        "[times] total %.2f s | sweep %.2f s | CPU: walk %.2f s (%llu d, d* = %llu), CPU parts %.2f s (%llu) | "
        "GPU: 32-bit blocks %llu (%.3e terms), 64-bit %llu (%.3e terms), small-quotient %llu (%.3e terms), "
        "block errors %llu\n",
        R.seconds, R.sweep_wall_seconds, a.walk_seconds, (unsigned long long)a.walked_d, (unsigned long long)R.dstar,
        a.cpu_part_seconds, (unsigned long long)a.cpu_part_d, (unsigned long long)a.blocks[0], a.terms[0],
        (unsigned long long)a.blocks[1], a.terms[1], (unsigned long long)(a.blocks[2] + a.blocks[3]),
        a.terms[2] + a.terms[3], (unsigned long long)a.block_errors);
    log_printf("[end] GPU %.2f s, CPU %.2f s (thread-seconds: walk %.1f, CPU parts %.1f)\n", R.gpu_end_seconds,
               R.cpu_end_seconds, a.walk_seconds, a.cpu_part_seconds);
  }
}

}  // namespace

Result compute(const RunParams& P, bool quiet) { return Run(P, quiet).execute(); }

}  // namespace pipeline
