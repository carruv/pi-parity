// Checkpoint file of the pipeline: everything needed to resume a run where it stopped.
//
// Format (portable, the same bytes on Windows and Linux): the 8-byte magic "PIPAR01\0", then every field as 8 bytes
// little-endian (integers as u64, doubles as their IEEE-754 bits), then the FNV-1a hash of all preceding bytes.
// A run resumes only from a checkpoint with the same x and the same parameters that decide which d go where.
#pragma once
#include <cstring>
#include <string>
#include <type_traits>

#include "pipeline.hpp"
#include "platform.hpp"

namespace pipeline {

struct Checkpoint {
  // the Mertens sweep (not saved while it runs: a resumed run repeats it if sweep_done = 0)
  u64 sweep_done = 0, sweep_tail = 0, sweep_M_odd_z = 0;
  // parameters that must match
  u64 x_lo = 0, x_hi = 0, z = 0, d0 = 0, block_length = 0, dstar_fixed = 0, m_bits = 0;
  u64 ymax_lo = 0, ymax_hi = 0, recheck_seed = 0, recheck_ppm = 0;
  // positions
  u64 cpu_next = 0, gpu_next = 0;
  u64 mertens_checked = 0, mertens_different = 0;
  // walks taken but not finished when the checkpoint was saved: they are redone after a resume
  static const int MAX_OPEN_WALKS = 512;
  u64 open_walks = 0, open_walk_d[MAX_OPEN_WALKS] = {};
  FeederState feeder;
  Sums sums;
  SweepStats sweep;
};

template <class F>
void visit_fields(Checkpoint& c, F&& f) {
  f(c.sweep_done);
  f(c.sweep_tail);
  f(c.sweep_M_odd_z);
  f(c.x_lo);
  f(c.x_hi);
  f(c.z);
  f(c.d0);
  f(c.block_length);
  f(c.dstar_fixed);
  f(c.m_bits);
  f(c.ymax_lo);
  f(c.ymax_hi);
  f(c.recheck_seed);
  f(c.recheck_ppm);
  f(c.cpu_next);
  f(c.gpu_next);
  f(c.mertens_checked);
  f(c.mertens_different);
  f(c.open_walks);
  for (int i = 0; i < Checkpoint::MAX_OPEN_WALKS; ++i) f(c.open_walk_d[i]);
  FeederState& g = c.feeder;
  f(g.zone_c_next);
  f(g.current_d);
  f(g.current_next_hi);
  f(g.phase);
  f(g.small_next_hi);
  f(g.large_next);
  Sums& s = c.sums;
  f(s.walk);
  f(s.gpu);
  f(s.cpu_parts);
  f(s.tail);
  for (int k = 0; k < KERNEL_KINDS; ++k) {
    f(s.gpu_by_kind[k]);
    f(s.blocks[k]);
    f(s.terms[k]);
    f(s.kernel_seconds[k]);
  }
  f(s.walked_d);
  f(s.walk_steps);
  f(s.cpu_part_d);
  f(s.block_errors);
  f(s.rechecked_blocks);
  f(s.recheck_differences);
  f(s.rechecked_terms);
  f(s.walk_seconds);
  f(s.cpu_part_seconds);
  f(s.gpu_wait_seconds);
  SweepStats& w = c.sweep;
  f(w.L2);
  f(w.N0s);
  f(w.requests);
  f(w.point_requests);
  f(w.tau_values);
  f(w.seconds_mu_sieve);
  f(w.seconds_requests);
  f(w.seconds_phase_B);
  f(w.seconds_tail);
  f(w.seconds_setup);
  f(w.seconds_total);
  f(w.memory_mb);
}

inline constexpr char CHECKPOINT_MAGIC[8] = {'P', 'I', 'P', 'A', 'R', '0', '1', 0};

inline u64 fnv1a(const unsigned char* p, size_t n) {
  constexpr u64 OFFSET_BASIS = 1469598103934665603ULL, PRIME = 1099511628211ULL;
  u64 h = OFFSET_BASIS;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= PRIME;
  }
  return h;
}

inline void put_u64(std::string& out, u64 v) {
  for (int i = 0; i < 8; ++i) out.push_back((char)(unsigned char)(v >> (8 * i)));
}
inline u64 get_u64(const unsigned char* p) {
  u64 v = 0;
  for (int i = 0; i < 8; ++i) v |= (u64)p[i] << (8 * i);
  return v;
}

inline std::string checkpoint_bytes(Checkpoint c) {
  std::string out(CHECKPOINT_MAGIC, 8);
  visit_fields(c, [&](auto& v) {
    if constexpr (std::is_same_v<std::decay_t<decltype(v)>, double>) {
      u64 bits;
      memcpy(&bits, &v, 8);
      put_u64(out, bits);
    } else {
      put_u64(out, (u64)v);
    }
  });
  put_u64(out, fnv1a((const unsigned char*)out.data(), out.size()));
  return out;
}

inline bool save_checkpoint(const std::string& path, const Checkpoint& c) {
  return platform::write_file_atomic(path, checkpoint_bytes(c));
}

// false if the file is missing, has the wrong size or magic, or fails the hash.
inline bool load_checkpoint(const std::string& path, Checkpoint& c) {
  const size_t size = checkpoint_bytes(Checkpoint{}).size();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  std::string bytes(size + 1, '\0');
  const size_t got = fread(&bytes[0], 1, size + 1, f);
  fclose(f);
  if (got != size || memcmp(bytes.data(), CHECKPOINT_MAGIC, 8) != 0) return false;
  const unsigned char* p = (const unsigned char*)bytes.data();
  if (get_u64(p + size - 8) != fnv1a(p, size - 8)) return false;
  size_t offset = 8;
  visit_fields(c, [&](auto& v) {
    const u64 bits = get_u64(p + offset);
    offset += 8;
    if constexpr (std::is_same_v<std::decay_t<decltype(v)>, double>)
      memcpy(&v, &bits, 8);
    else
      v = (std::decay_t<decltype(v)>)bits;
  });
  return true;
}

}  // namespace pipeline
