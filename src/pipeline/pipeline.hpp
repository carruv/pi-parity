// The CPU + GPU pipeline that computes T_odd(x) mod 2^8 (or mod 2^32) and from it the parity of π(x).
//
//   T(x) ≡ T_odd(x) + 2⌊log2 x⌋  (mod 4)
//   T_odd(x) = Σ_{d odd ≤ z} μ(d) D_odd(x/d²) + Σ_{u odd ≤ U} τ(u) M'(t_u) - D_odd(U) M'(z)          (docs/METHOD.md)
//
// The direct part (d <= z) is split into zones of d, by the size of y = x/d²:
//   large d range  d < d_large_end     y > ymax_walk (default 2^93): GPU, 64-bit kernels (too many rows for the walk)
//   zone A         d < d*              CPU walk (D_odd_walk), one d per thread, from the most expensive d upwards
//   zone B         d* <= d < d0        GPU, 64-bit kernels (y >= 2^60), d taken downwards from d0
//   zone C         d0 <= d <= z        GPU, 32-bit kernels (y < 2^60)
// The cut d* is dynamic by default: the CPU walks go up, the GPU goes down, and they stop where they meet. With
// --dstar the cut is fixed, so that every partial sum is reproducible on any machine.
// For each d on the GPU the columns a >= a_s go to the GPU in blocks (division-free kernels for a >= a_min,
// small-quotient kernels for a_s <= a < a_min); the CPU adds the columns a < a_s and the term -⌊(s+1)/2⌋².
// Every GPU block is checked at its end (β = ⌊y/a_lo⌋, ε = y mod a_lo); a failing block is recomputed on the CPU
// and counted. In addition a random fraction of the blocks (default 0.1%) is recomputed with direct divisions.
// The tail and all values of M come from the Mertens sweep (core/mertens_sweep.hpp), on the CPU, at the same time.
//
// Threads: one GPU feeder thread (plus `feed_threads` that prepare the d), `early_walk_threads` that start the
// walks at once, the sweep on the remaining threads; after the sweep every thread takes walks, CPU parts and
// rechecks. Checkpoints are taken when everything is at rest (pause, drain, save, resume).
#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "../core/int_math.hpp"
#include "../core/odd_wheel.hpp"
#include "../gpu/gpu_api.h"

namespace pipeline {
using namespace pp;

// Exit status of the program.
enum ExitCode {
  EXIT_OK = 0,
  EXIT_FAILED_TEST = 1,
  EXIT_BAD_ARGUMENTS = 2,
  EXIT_STOPPED = 3,         // stopped on request (--stop-after) after saving a checkpoint
  EXIT_BAD_CHECKPOINT = 4,  // checkpoint missing, corrupt or taken with other parameters
  EXIT_GPU_ERROR = 5,
  EXIT_T_EVEN = 6,                // T(x) even: the identity T = 1 + 2 Pi (mod 4) failed
  EXIT_BLOCK_ERRORS = 7,          // some GPU block failed its end-of-block check (recomputed on the CPU)
  EXIT_LIMIT_VIOLATED = 8,        // a word-size limit would be exceeded (see check_limit in gpu_feeder.cpp)
  EXIT_MERTENS_CHECK_FAILED = 9,  // M(10^j) differs from OEIS A084237
  EXIT_RECHECK_DIFFERENCES = 10,  // a GPU block differs from its recomputation with direct divisions
};

// Largest x for which the word-size limits were verified (docs/METHOD.md, "Limits").
const u128 X_MAX = (u128)1 << 107;
// y = x/d² at or above which a d goes to the 64-bit kernels.
const u128 Y_64BIT = (u128)1 << 60;

struct RunParams {
  u128 x = 0;
  double zk = 4.0;                  // z = ⌊zk · x^(2/7)⌋
  double c = 1.0;                   // L2 = ⌊c · x^(2/5)⌋: end of the Mertens sweep
  u32 block_length = 16384;         // terms (odd a) per GPU block
  int batch = 32768;                // GPU blocks per launch
  int sweep_segment_bits = 16;      // log2 of the sweep segment per thread
  bool m32 = false;                 // keep M mod 2^32 instead of mod 2^8 (T_odd is then exact mod 2^32)
  bool cpu_only = false;            // no GPU: every d is walked on the CPU
  u64 dstar = 0;                    // fixed cut d* (CPU walk for d < d*, GPU for d >= d*); 0 = dynamic
  u128 ymax_walk = (u128)1 << 93;   // d with y = x/d² > ymax_walk go to the GPU (at least 2^60)
  double recheck_fraction = 0.001;  // share of GPU blocks recomputed with direct divisions
  u64 recheck_seed = 0;             // seed of that choice (0 = from the clock; saved in the run file)
  int feed_threads = -1;            // threads preparing the d for the GPU (-1 = threads/8, at least 1)
  int early_walk_threads = -1;      // threads walking from t = 0, during the sweep (-1 = threads/8, >= 1)
  std::string checkpoint_file;      // "" = no checkpoints
  double checkpoint_every = 600;    // seconds between checkpoints
  double stop_after = 0;            // > 0: save a checkpoint and stop after this many seconds
  bool resume = false;              // resume from checkpoint_file
  std::string progress_file;        // JSON progress file, rewritten at most every 2 s ("" = none)
};

// Sums and counters of a run. Sums are taken mod 2^64; T_odd is meaningful mod 2^8 (or mod 2^32 with --m32).
// With a fixed cut d* every partial sum is deterministic.
struct Sums {
  u64 walk = 0;       // Σ μ(d) D_odd(x/d²) over the d walked on the CPU (zone A)
  u64 gpu = 0;        // Σ ±acc over all GPU blocks (= Σ_k gpu_by_kind[k])
  u64 cpu_parts = 0;  // CPU part of the GPU d (columns a < a_s and -⌊(s+1)/2⌋²), and D_odd of d too short for the GPU
  u64 tail = 0;       // Σ_{u odd ≤ U} τ(u) M'(t_u), from the sweep
  u64 gpu_by_kind[KERNEL_KINDS] = {0, 0, 0, 0};
  u64 blocks[KERNEL_KINDS] = {0, 0, 0, 0};
  double terms[KERNEL_KINDS] = {0, 0, 0, 0};
  double kernel_seconds[KERNEL_KINDS] = {0, 0, 0, 0};
  u64 walked_d = 0, walk_steps = 0, cpu_part_d = 0, block_errors = 0;
  u64 rechecked_blocks = 0, recheck_differences = 0, rechecked_terms = 0;
  double walk_seconds = 0, cpu_part_seconds = 0, gpu_wait_seconds = 0;
};

// Position of the GPU feeder (saved in the checkpoint).
struct FeederState {
  u64 zone_c_next = 0;      // next odd d of zone C, going down; < d0 means zone C is done
  u64 current_d = 0;        // d whose blocks are being generated (0 = none)
  u64 current_next_hi = 0;  // next a_hi of the current d
  u64 phase = 0;            // 0: blocks with a >= a_min; 1: small-quotient blocks with a_s <= a < a_min
  u64 small_next_hi = 0;    // next a_hi of phase 1
  u64 large_next = 1;       // next odd d of the large-d range (going up)
};

// Counters of the Mertens sweep (saved in the checkpoint: a resumed run does not repeat the sweep).
struct SweepStats {
  u64 L2 = 0, N0s = 0, requests = 0, point_requests = 0, tau_values = 0;
  double seconds_mu_sieve = 0, seconds_requests = 0, seconds_phase_B = 0, seconds_tail = 0, seconds_setup = 0;
  double seconds_total = 0, memory_mb = 0;
};

struct RootParity {
  int k;
  u64 root;  // ⌊x^(1/k)⌋
  int parity;
};

struct Result {
  bool complete = false;
  u64 T_odd = 0, T_mod4 = 0;
  int parity = 0;
  Sums sums;
  u64 z = 0, d0 = 0, U = 0, d_large_end = 1;
  u64 dstar = 0, dstar_fixed = 0, D_odd_U = 0, M_odd_z = 0;
  SweepStats sweep;
  double seconds = 0, sweep_wall_seconds = 0, gpu_end_seconds = 0, cpu_end_seconds = 0;
  int threads = 0, feed_threads = 0, early_walk_threads = 0;
  u64 recheck_seed = 0;
  std::vector<RootParity> roots;    // π(x) ≡ Π(x) - Σ_{k≥2} π(⌊x^(1/k)⌋) (mod 2)
  std::vector<u64> mertens_checks;  // M(10^j) mod 256 computed in the sweep, j = 0, 1, ... (10^j <= L2)
  std::vector<int> mertens_checks_ok;
  u64 mertens_checked = 0, mertens_different = 0;
};

// Runs the pipeline for P.x. quiet: no log lines (used by the cpu-fallback test, many small x at once).
Result compute(const RunParams& P, bool quiet = false);

// ---- helpers shared by the pipeline, the feeder and the tests (gpu_blocks.cpp)

// a_s(y): smallest odd a >= ⌊y^(1/3)⌋/64. Columns a < a_s stay on the CPU; quotients ⌊f/a⌋ for a >= a_s are < 2^22.
u64 small_quotient_start(u128 y);
// PDIV32 may be used for the block [a_lo, a_hi] of y: 8y/a_lo² + 1 + 5a_hi < 2^32 bounds f along the block.
bool pdiv32_fits(u128 y, u64 a_lo, u64 a_hi);
// Σ_{a odd, a < top, a <= s} 2⌊(⌊y/a⌋+1)/2⌋ - ⌊(s+1)/2⌋², mod 2^64: the CPU part of D_odd(y) for the columns a < top.
u64 cpu_columns(u128 y, u64 top);
// CPU part of a d on the GPU: columns a < min(a_s, s_odd + 2), and -⌊(s+1)/2⌋².
u64 cpu_part(u128 y);
// The GPU gets d only if it gives at least a quarter of a block of columns a >= a_s; otherwise D_odd goes to the CPU.
bool worth_gpu(u128 y, u32 block_length);
// acc of the block [a_lo, a_hi] (odd a) computed with direct divisions: Σ 2⌊(⌊y/a⌋+1)/2⌋ mod 2^32.
u32 block_acc_by_division(u128 y, u64 a_hi, u64 a_lo);
// D_odd(y) mod 2^32 computed with the 32/64-bit division-free kernels for a >= a_min and the CPU for the rest
// (used by the tests). block_errors counts blocks that failed the end-of-block check.
u64 D_odd_on_gpu(u128 y, u32 block_length, u64* block_errors = nullptr);

}  // namespace pipeline
