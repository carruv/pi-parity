// State shared by the threads of one pipeline run (internal to pipeline.cpp and gpu_feeder.cpp).
#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "pipeline.hpp"

namespace pipeline {

// A GPU block chosen for recomputation with direct divisions.
struct RecheckJob {
  u128 y;
  u64 a_hi, a_lo;
  u32 gpu_acc;
};

// In the queue of CPU parts, bit 63 marks a d whose whole D_odd goes to the CPU (too few columns for the GPU).
constexpr u64 WHOLE_D_ODD_FLAG = 1ULL << 63;

struct PipelineState {
  // ---- constants of the run (set before any thread starts)
  const RunParams* params = nullptr;
  bool quiet = false;
  u128 x = 0;
  u64 z = 0;            // end of the direct part
  u64 z_odd = 0;        // largest odd d <= z
  u64 d0 = 0;           // smallest d with x/d² < 2^60: zone C is [d0, z]
  u64 U = 0;            // ⌊x/(z+1)²⌋
  u64 d_large_end = 1;  // smallest d with x/d² <= ymax_walk: d < d_large_end go to the GPU (1 = none)
  u64 dstar_fixed = 0;  // fixed cut, 0 = dynamic
  bool use_gpu = true;
  std::vector<int8_t> mu_odd;  // μ(d) for odd d <= z, at index (d - 1)/2
  u64 recheck_seed = 0;
  u64 recheck_threshold = 0;  // a block is rechecked when splitmix64(seed ^ index) < threshold
  int feed_threads = 0;
  double start_time = 0;

  int mu(u64 d) const { return mu_odd[(d - 1) / 2]; }

  // ---- work shared by the CPU threads and the GPU feeder, protected by `mutex`
  std::mutex mutex;
  u64 cpu_next = 1;                // next odd d for the CPU walk (going up)
  u64 gpu_next = 0;                // next odd d of zone B for the GPU (going down)
  std::deque<u64> cpu_part_queue;  // d on the GPU whose CPU part is still to do (see WHOLE_D_ODD_FLAG)
  std::deque<u64> walks_to_redo;   // walks that were open in the checkpoint this run resumed from
  std::deque<RecheckJob> recheck_queue;
  bool feeder_done = false;

  // ---- sums. CPU fields and open_walks under sums_mutex; GPU fields under `mutex` (written by the feeder).
  std::mutex sums_mutex;
  Sums sums;
  std::set<u64> open_walks;  // d taken by a walk and not yet added (redone after a resume)
  FeederState feeder;        // written by the feeder thread only

  // ---- rest points for checkpoints: `pause` asks every thread to stop taking work; `busy` counts the CPU threads
  // that are inside a step; the feeder drains the GPU and sets `feeder_paused`.
  std::atomic<bool> pause{false}, stop{false}, feeder_paused{false};
  std::atomic<int> busy{0};

  double gpu_end_seconds = 0;
};

// Runs the GPU feeder until all GPU work is done (or the run is stopped). gpu_feeder.cpp.
void run_gpu_feeder(PipelineState& s);

[[noreturn]] void limit_violated(const char* what, u128 a, u128 b);

}  // namespace pipeline
