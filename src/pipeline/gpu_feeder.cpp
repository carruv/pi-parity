// The GPU feeder: turns the d assigned to the GPU into blocks, launches them, checks and adds up the results.
//
// Order of the d (the "candidates"): first the large-d range (d = 1, 3, ... < d_large_end, going up), then zone C
// (from z_odd down to d0), then zone B (from d0 - 1 down to the cut d*). Preparing a d (y = x/d², sqrt(y), a_min,
// a_s, choice GPU/CPU: about 2 µs) is done by `feed_threads` helper threads in LOTS of consecutive candidates; the
// feeder consumes the lots in sequence order, so the blocks, their order and the sums do not depend on the number
// of helper threads. In zone B each d is claimed under the shared mutex when it is consumed: when the GPU going down
// meets the CPU walks going up, zone B is over.
//
// For each d: the CPU part (columns a < a_s, -⌊(s+1)/2⌋²) is queued for the CPU threads; the columns a >= a_min go
// out in blocks of block_length terms to K32 (y < 2^60) or K64; then the columns a_s <= a < a_min to PDIV32 (when
// pdiv32_fits) or PDIV64. Blocks of one kind are collected in a batch; a full batch is copied to the free slot and
// launched; the other slot is waited for and accumulated meanwhile.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <thread>
#include <vector>

#include "pipeline_state.hpp"
#include "platform.hpp"

namespace pipeline {

using platform::log_printf;
using platform::now_seconds;

[[noreturn]] void limit_violated(const char* what, u128 a, u128 b) {
  log_printf("[limit] VIOLATED: %s (%s, %s): stopping\n", what, to_string(a).c_str(), to_string(b).c_str());
  exit(EXIT_LIMIT_VIOLATED);
}

// SplitMix64 (Steele, Lea, Flood 2014): the hash that picks the GPU blocks to recheck from (seed, block index).
static inline u64 splitmix64(u64 z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static u64 largest_odd_at_most(u64 s) { return (s & 1) ? s : s - 1; }

namespace {

// Everything the feeder needs to know about one d.
struct DInfo {
  u64 d;
  u128 y;       // ⌊x/d²⌋
  u64 s;        // ⌊sqrt y⌋
  u64 a_min;    // recurrence_threshold(y)
  u64 a_s;      // small_quotient_start(y)
  int8_t mu;    // μ(d)
  bool to_gpu;  // worth_gpu(y): otherwise D_odd(y) goes to the CPU
  bool wide;    // y >= 2^60: 64-bit kernels
};

// A lot of candidates: segment 0 = zone C and 1 = zone B (first, first - 2, ..., n candidates);
// segment 2 = large-d range (first, first + 2, ...).
enum Segment { ZONE_C = 0, ZONE_B = 1, LARGE_D = 2 };
struct Lot {
  int segment;
  u64 first, n;
};

class GpuFeeder {
 public:
  explicit GpuFeeder(PipelineState& s) : s_(s), P_(*s.params) {}
  void run();

 private:
  // ---- blocks
  struct BlockMeta {
    int8_t mu;
    u128 y;
    u64 a_lo;
    int kind;
  };
  struct Batch {  // blocks of one kind waiting for a launch
    std::vector<u32> len, a_hi32, beta0;
    std::vector<u64> y, eps0, gam0, d1_0, a_hi64;
    std::vector<BlockMeta> meta;
    void clear() {
      len.clear();
      a_hi32.clear();
      beta0.clear();
      y.clear();
      eps0.clear();
      gam0.clear();
      d1_0.clear();
      a_hi64.clear();
      meta.clear();
    }
  };
  void collect(int slot);
  void launch(int kind);
  void add_block(int kind, u128 y, u64 a_hi, u64 a_lo, u64 len, int8_t mu);
  void drain();

  // ---- candidates
  DInfo describe(u64 d) const;
  bool next_lot(Lot& lot);
  std::vector<DInfo> prepare(const Lot& lot) const;
  bool next_d(DInfo& info);
  void stop_helpers();

  PipelineState& s_;
  const RunParams& P_;
  Batch batch_[KERNEL_KINDS];
  std::vector<BlockMeta> slot_meta_[2];
  int slot_count_[2] = {0, 0};
  bool in_flight_[2] = {false, false};
  int slot_kind_[2] = {0, 0};
  GpuBuffers* buffers_[2] = {nullptr, nullptr};
  int current_slot_ = 0;

  static const u64 LOT_SIZE = 512;
  std::mutex lot_mutex_;
  std::condition_variable lot_ready_;
  std::map<u64, std::pair<Lot, std::vector<DInfo>>> ready_;  // prepared lots by sequence number
  u64 lots_made_ = 0, lots_used_ = 0;
  bool lots_end_ = false, lots_stop_ = false;
  u64 next_c_ = 0, next_b_ = 0, next_large_ = 0, large_end_ = 0;  // generator positions
  std::vector<std::thread> helpers_;
  std::vector<DInfo> lot_;  // lot being consumed
  Lot lot_info_{0, 0, 0};
  size_t lot_pos_ = 0;
  bool have_lot_ = false;
};

// Waits for slot `slot`, checks every block and adds the results.
void GpuFeeder::collect(int slot) {
  if (!in_flight_[slot]) return;
  const double wait_start = now_seconds();
  if (gpu_wait(slot)) {
    log_printf("[gpu] %s\n", gpu_last_error());
    exit(EXIT_GPU_ERROR);
  }
  s_.sums.gpu_wait_seconds += now_seconds() - wait_start;
  GpuBuffers* b = buffers_[slot];
  u64 sum = 0, errors = 0;
  for (int i = 0; i < slot_count_[slot]; ++i) {
    const BlockMeta& m = slot_meta_[slot][i];
    // end-of-block check: β = ⌊y/a_lo⌋ mod 2^32 and ε = y mod a_lo
    const u128 q = div_u128_u64(m.y, m.a_lo);
    const u64 remainder = (u64)(m.y - q * m.a_lo);
    u32 acc = b->acc[i];
    if (b->beta[i] != (u32)(u64)q || b->eps[i] != remainder) {
      ++errors;  // recompute the block on the CPU
      const u64 a_hi = m.a_lo + 2ULL * (b->len[i] - 1);
      acc = m.kind == KERNEL_K64   ? block_recurrence64(m.y, a_hi, m.a_lo).acc
            : m.kind == KERNEL_K32 ? block_recurrence32((u64)m.y, (u32)a_hi, (u32)m.a_lo).acc
                                   : block_acc_by_division(m.y, a_hi, m.a_lo);
    }
    sum += m.mu > 0 ? (u64)acc : (u64)0 - (u64)acc;
  }
  // blocks picked by the seed are recomputed with direct divisions by the CPU threads
  if (s_.recheck_threshold) {
    const u64 first_index = s_.sums.blocks[0] + s_.sums.blocks[1] + s_.sums.blocks[2] + s_.sums.blocks[3];
    for (int i = 0; i < slot_count_[slot]; ++i)
      if (splitmix64(s_.recheck_seed ^ (first_index + (u64)i)) < s_.recheck_threshold) {
        const BlockMeta& m = slot_meta_[slot][i];
        std::lock_guard<std::mutex> lock(s_.mutex);
        s_.recheck_queue.push_back({m.y, m.a_lo + 2ULL * (b->len[i] - 1), m.a_lo, b->acc[i]});
      }
  }
  const float kernel_ms = gpu_kernel_ms(slot);
  std::lock_guard<std::mutex> lock(s_.mutex);
  s_.sums.gpu += sum;
  s_.sums.gpu_by_kind[slot_kind_[slot]] += sum;
  s_.sums.block_errors += errors;
  s_.sums.blocks[slot_kind_[slot]] += (u64)slot_count_[slot];
  if (kernel_ms > 0) s_.sums.kernel_seconds[slot_kind_[slot]] += kernel_ms / 1000.0;
  in_flight_[slot] = false;
  slot_count_[slot] = 0;
}

// Copies the batch of kind `kind` into the current slot (after collecting what that slot held) and launches it.
void GpuFeeder::launch(int kind) {
  Batch& batch = batch_[kind];
  const int n = (int)batch.len.size();
  if (!n) return;
  collect(current_slot_);
  GpuBuffers* b = buffers_[current_slot_];
  memcpy(b->len, batch.len.data(), n * 4);
  if (kind == KERNEL_K32 || kind == KERNEL_PDIV32) {
    memcpy(b->y, batch.y.data(), n * 8);
    memcpy(b->a_hi32, batch.a_hi32.data(), n * 4);
  } else {
    memcpy(b->eps0, batch.eps0.data(), n * 8);
    memcpy(b->gam0, batch.gam0.data(), n * 8);
    memcpy(b->d1_0, batch.d1_0.data(), n * 8);
    memcpy(b->beta0, batch.beta0.data(), n * 4);
    memcpy(b->a_hi64, batch.a_hi64.data(), n * 8);
  }
  std::copy(batch.meta.begin(), batch.meta.end(), slot_meta_[current_slot_].begin());
  slot_count_[current_slot_] = n;
  slot_kind_[current_slot_] = kind;
  if (gpu_launch(current_slot_, n, kind)) {
    log_printf("[gpu] %s\n", gpu_last_error());
    exit(EXIT_GPU_ERROR);
  }
  in_flight_[current_slot_] = true;
  current_slot_ ^= 1;
  batch.clear();
}

void GpuFeeder::add_block(int kind, u128 y, u64 a_hi, u64 a_lo, u64 len, int8_t mu) {
  // 32-bit kernels: a < 2^30 so that f < 4a < 2^32. 64-bit kernels: a < 2^61 so that f < 4a < 2^63.
  if (kind & 1) {
    if (a_hi >> 61) limit_violated("a_hi < 2^61 (64-bit kernel)", a_hi, y);
  } else if (a_hi >> 30) {
    limit_violated("a_hi < 2^30 (32-bit kernel)", a_hi, y);
  }
  Batch& batch = batch_[kind];
  batch.len.push_back((u32)len);
  if (kind == KERNEL_K32 || kind == KERNEL_PDIV32) {
    batch.y.push_back((u64)y);
    batch.a_hi32.push_back((u32)a_hi);
  } else {
    const BlockStart64 st = block_start64(y, a_hi);
    batch.eps0.push_back(st.eps);
    batch.gam0.push_back(st.gam);
    batch.d1_0.push_back(st.d1);
    batch.beta0.push_back(st.beta);
    batch.a_hi64.push_back(a_hi);
  }
  batch.meta.push_back({mu, y, a_lo, kind});
  s_.sums.terms[kind] += (double)len;
  if ((int)batch.len.size() == P_.batch) launch(kind);
}

void GpuFeeder::drain() {
  for (int k = 0; k < KERNEL_KINDS; ++k) launch(k);
  collect(current_slot_);
  collect(current_slot_ ^ 1);
}

DInfo GpuFeeder::describe(u64 d) const {
  DInfo info;
  info.d = d;
  info.y = s_.x / ((u128)d * d);
  info.s = isqrt(info.y);
  info.mu = (int8_t)s_.mu(d);
  info.to_gpu = worth_gpu(info.y, P_.block_length);
  info.wide = info.y >= Y_64BIT;
  info.a_min = recurrence_threshold(info.y);
  info.a_s = small_quotient_start(info.y);
  return info;
}

// Next lot of candidates (called with lot_mutex_ held). false: no candidates left.
bool GpuFeeder::next_lot(Lot& lot) {
  if (next_large_ < large_end_) {
    const u64 n = std::min<u64>(LOT_SIZE, (large_end_ - 1 - next_large_) / 2 + 1);
    lot = {LARGE_D, next_large_, n};
    next_large_ += 2 * n;
    return true;
  }
  if (next_c_ >= s_.d0 && next_c_ >= 1) {
    const u64 n = std::min<u64>(LOT_SIZE, (next_c_ - s_.d0) / 2 + 1);
    lot = {ZONE_C, next_c_, n};
    next_c_ = next_c_ >= 2 * n ? next_c_ - 2 * n : 0;
    return true;
  }
  u64 low;  // zone B: no lots below the current lower limit (the CPU comes from below)
  {
    std::lock_guard<std::mutex> lock(s_.mutex);
    low = std::max<u64>({s_.dstar_fixed ? s_.dstar_fixed : s_.cpu_next, s_.d_large_end, (u64)1});
  }
  if (next_b_ >= low && next_b_ >= 1) {
    const u64 n = std::min<u64>(LOT_SIZE, (next_b_ - low) / 2 + 1);
    lot = {ZONE_B, next_b_, n};
    next_b_ = next_b_ >= 2 * n ? next_b_ - 2 * n : 0;
    return true;
  }
  return false;
}

std::vector<DInfo> GpuFeeder::prepare(const Lot& lot) const {
  std::vector<DInfo> v;
  v.reserve(lot.n);
  for (u64 i = 0; i < lot.n; ++i) {
    const u64 d = lot.segment == LARGE_D ? lot.first + 2 * i : lot.first - 2 * i;
    if (s_.mu(d) != 0) v.push_back(describe(d));
  }
  return v;
}

void GpuFeeder::stop_helpers() {
  {
    std::lock_guard<std::mutex> lock(lot_mutex_);
    lots_stop_ = true;
  }
  lot_ready_.notify_all();
  for (auto& t : helpers_) t.join();
  helpers_.clear();
}

// Next d for the GPU, in candidate order. false: no more GPU work (in zone B: the CPU walks were met).
bool GpuFeeder::next_d(DInfo& info) {
  while (true) {
    if (have_lot_ && lot_pos_ < lot_.size()) {
      const DInfo& c = lot_[lot_pos_++];
      if (lot_info_.segment == LARGE_D) {
        s_.feeder.large_next = c.d + 2;
        info = c;
        return true;
      }
      if (lot_info_.segment == ZONE_C) {
        s_.feeder.zone_c_next = c.d >= 2 ? c.d - 2 : 0;
        info = c;
        return true;
      }
      std::lock_guard<std::mutex> lock(s_.mutex);
      if (c.d >= std::max<u64>(s_.dstar_fixed ? s_.dstar_fixed : s_.cpu_next, s_.d_large_end) && c.d <= s_.gpu_next) {
        s_.gpu_next = c.d >= 2 ? c.d - 2 : 0;
        info = c;
        return true;
      }
      return false;  // met the CPU: zone B is done
    }
    if (have_lot_) {  // lot consumed: positions skip the candidates with μ = 0 too
      if (lot_info_.segment == LARGE_D) s_.feeder.large_next = lot_info_.first + 2 * lot_info_.n;
      const u64 last = lot_info_.first - 2 * (lot_info_.n - 1);
      if (lot_info_.segment == ZONE_C) s_.feeder.zone_c_next = last >= 2 ? last - 2 : 0;
      have_lot_ = false;
    }
    std::unique_lock<std::mutex> lock(lot_mutex_);
    if (s_.feed_threads == 0 && !ready_.count(lots_used_)) {  // no helper threads: prepare here, in order
      Lot lot;
      if (next_lot(lot))
        ready_[lots_made_++] = {lot, prepare(lot)};
      else
        lots_end_ = true;
    }
    lot_ready_.wait(lock, [&] { return ready_.count(lots_used_) || (lots_end_ && lots_used_ == lots_made_); });
    auto it = ready_.find(lots_used_);
    if (it == ready_.end()) return false;
    lot_info_ = it->second.first;
    lot_ = std::move(it->second.second);
    ready_.erase(it);
    ++lots_used_;
    lot_pos_ = 0;
    have_lot_ = true;
    lot_ready_.notify_all();
  }
}

void GpuFeeder::run() {
  buffers_[0] = gpu_buffers(0, P_.batch);
  buffers_[1] = gpu_buffers(1, P_.batch);
  if (!buffers_[0] || !buffers_[1]) {
    log_printf("[gpu] %s\n", gpu_last_error());
    exit(EXIT_GPU_ERROR);
  }
  slot_meta_[0].resize(P_.batch);
  slot_meta_[1].resize(P_.batch);

  FeederState& g = s_.feeder;
  next_c_ = g.zone_c_next >= s_.d0 ? g.zone_c_next : 0;
  next_b_ = s_.gpu_next;
  next_large_ = g.large_next;
  large_end_ = std::min<u64>(s_.d_large_end, s_.z_odd + 1);
  const u64 lots_ahead = 4 * (u64)std::max(1, s_.feed_threads) + 4;  // prepared lots waiting at most
  for (int t = 0; t < s_.feed_threads; ++t)
    helpers_.emplace_back([this, lots_ahead]() {
      while (true) {
        Lot lot;
        u64 sequence;
        {
          std::unique_lock<std::mutex> lock(lot_mutex_);
          lot_ready_.wait(lock, [&] { return lots_stop_ || lots_end_ || lots_made_ < lots_used_ + lots_ahead; });
          if (lots_stop_ || lots_end_) return;
          if (!next_lot(lot)) {
            lots_end_ = true;
            lot_ready_.notify_all();
            return;
          }
          sequence = lots_made_++;
        }
        auto prepared = prepare(lot);
        {
          std::lock_guard<std::mutex> lock(lot_mutex_);
          ready_[sequence] = {lot, std::move(prepared)};
        }
        lot_ready_.notify_all();
      }
    });

  DInfo d{};
  if (g.current_d) d = describe(g.current_d);  // resuming in the middle of a d
  while (true) {
    if (s_.pause) {  // checkpoint: drain the GPU and wait
      drain();
      s_.feeder_paused = true;
      while (s_.pause) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      s_.feeder_paused = false;
      if (s_.stop) break;
    }
    if (g.current_d == 0) {
      if (!next_d(d)) break;
      if (!d.to_gpu) {  // too few columns: the whole D_odd on the CPU
        std::lock_guard<std::mutex> lock(s_.mutex);
        s_.cpu_part_queue.push_back(d.d | WHOLE_D_ODD_FLAG);
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(s_.mutex);
        s_.cpu_part_queue.push_back(d.d);
      }
      // word-size limits for this d. 32-bit kernels: a <= sqrt(y) < 2^30. 64-bit kernels: a <= sqrt(y) < 2^61
      // (f < 4a < 2^63) and, for the small-quotient kernel, f <= 8y/a_s² + 2a_min < 2^63.
      if (d.wide) {
        if (d.s >> 61) limit_violated("sqrt(y) < 2^61", d.s, d.y);
        if ((8 * d.y) / ((u128)d.a_s * d.a_s) + 2 * (u128)d.a_min >= ((u128)1 << 63))
          limit_violated("small-quotient f < 2^63", d.y, d.a_s);
      } else if (d.s >> 30) {
        limit_violated("sqrt(y) < 2^30", d.s, d.y);
      }
      g.current_d = d.d;
      g.current_next_hi = largest_odd_at_most(d.s);
      g.phase = 0;
    }
    // phase 0: columns a >= a_min, division-free kernels (at most `batch` blocks per pass, so that a checkpoint
    // request is answered quickly even for a huge d)
    if (g.phase == 0) {
      for (int count = 0; count < P_.batch && g.current_next_hi >= d.a_min && g.current_next_hi > 0; ++count) {
        const u64 hi = g.current_next_hi, len = std::min<u64>(P_.block_length, (hi - d.a_min) / 2 + 1);
        const u64 lo = hi - 2 * (len - 1);
        add_block(d.wide ? KERNEL_K64 : KERNEL_K32, d.y, hi, lo, len, d.mu);
        g.current_next_hi = lo >= d.a_min + 2 ? lo - 2 : 0;
      }
      if (g.current_next_hi >= d.a_min && g.current_next_hi > 0) continue;
      g.phase = 1;
      const u64 top = std::min(d.a_min, largest_odd_at_most(d.s) + 2);  // phase 1 covers a < top
      g.small_next_hi = top >= 3 ? top - 2 : 0;
    }
    // phase 1: columns a_s <= a < min(a_min, s_odd + 2), small-quotient kernels
    while (g.small_next_hi >= d.a_s && g.small_next_hi > 0) {
      const u64 hi = g.small_next_hi, len = std::min<u64>(P_.block_length, (hi - d.a_s) / 2 + 1);
      const u64 lo = hi - 2 * (len - 1);
      add_block((!d.wide && pdiv32_fits(d.y, lo, hi)) ? KERNEL_PDIV32 : KERNEL_PDIV64, d.y, hi, lo, len, d.mu);
      g.small_next_hi = lo >= d.a_s + 2 ? lo - 2 : 0;
    }
    g.current_d = 0;
  }
  stop_helpers();
  drain();
  s_.gpu_end_seconds = now_seconds() - s_.start_time;
  std::lock_guard<std::mutex> lock(s_.mutex);
  s_.feeder_done = true;
}

}  // namespace

void run_gpu_feeder(PipelineState& s) { GpuFeeder(s).run(); }

}  // namespace pipeline
