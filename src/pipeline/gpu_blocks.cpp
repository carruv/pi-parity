// Helpers on GPU blocks shared by the pipeline and the tests: where the columns of a d are split between CPU and
// GPU, the CPU part, the recomputation of a block with direct divisions, and D_odd(y) computed on the GPU.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "pipeline.hpp"

namespace pipeline {

u64 small_quotient_start(u128 y) {
  constexpr u64 QUOTIENT_BOUND_DIVISOR = 64;  // a >= y^(1/3)/64 keeps ⌊f/a⌋ < 2^22 (float32 estimate + correction)
  u64 a = iroot(y, 3) / QUOTIENT_BOUND_DIVISOR;
  a = a < 1 ? 1 : a;
  return a | 1;
}

bool pdiv32_fits(u128 y, u64 a_lo, u64 a_hi) {
  const u128 f_bound = (8 * y) / ((u128)a_lo * a_lo) + 1 + 5 * (u128)a_hi;
  return f_bound < ((u128)1 << 32);
}

u64 cpu_columns(u128 y, u64 top) {
  const u64 s = isqrt(y), h = (s + 1) / 2;
  u64 sum = 0;
  for (u64 a = 1; a < top && a <= s; a += 2) sum += (u64)odd_column_count(y, a);
  return 2 * sum - h * h;
}

static u64 largest_odd_at_most(u64 s) { return (s & 1) ? s : s - 1; }

u64 cpu_part(u128 y) {
  const u64 s_odd = largest_odd_at_most(isqrt(y));
  return cpu_columns(y, std::min(small_quotient_start(y), s_odd + 2));
}

bool worth_gpu(u128 y, u32 block_length) {
  const u64 s_odd = largest_odd_at_most(isqrt(y)), a_s = small_quotient_start(y);
  return s_odd >= a_s && (s_odd - a_s) / 2 + 1 >= (u64)block_length / 4;
}

u32 block_acc_by_division(u128 y, u64 a_hi, u64 a_lo) {
  u32 acc = 0;
  for (u64 a = a_lo; a <= a_hi; a += 2) {
    const u32 beta = (u32)(u64)div_u128_u64(y, a);
    acc += beta + (beta & 1u);
  }
  return acc;
}

u64 D_odd_on_gpu(u128 y, u32 block_length, u64* block_errors) {
  const u64 s_odd = largest_odd_at_most(isqrt(y)), a_min = recurrence_threshold(y);
  const u64 cpu = cpu_columns(y, std::min(a_min, s_odd + 2));  // columns a < a_min and -h²
  if (s_odd < a_min) return cpu;
  const bool wide = y >= Y_64BIT;
  const int CAPACITY = 32768;
  GpuBuffers* b = gpu_buffers(0, CAPACITY);
  if (!b) {
    fprintf(stderr, "GPU: %s\n", gpu_last_error());
    exit(EXIT_GPU_ERROR);
  }
  std::vector<u64> a_lo(CAPACITY);
  u64 hi = s_odd, errors = 0;
  u32 acc_sum = 0;
  while (true) {
    int n = 0;
    while (hi >= a_min && n < CAPACITY) {
      const u64 len = std::min<u64>(block_length, (hi - a_min) / 2 + 1), lo = hi - 2 * (len - 1);
      b->len[n] = (u32)len;
      if (wide) {
        const BlockStart64 st = block_start64(y, hi);
        b->eps0[n] = st.eps;
        b->gam0[n] = st.gam;
        b->d1_0[n] = st.d1;
        b->beta0[n] = st.beta;
        b->a_hi64[n] = hi;
      } else {
        b->y[n] = (u64)y;
        b->a_hi32[n] = (u32)hi;
      }
      a_lo[n++] = lo;
      if (lo < a_min + 2) {
        hi = 0;
        break;
      }
      hi = lo - 2;
    }
    if (!n) break;
    if (gpu_launch(0, n, wide ? KERNEL_K64 : KERNEL_K32) || gpu_wait(0)) {
      fprintf(stderr, "GPU: %s\n", gpu_last_error());
      exit(EXIT_GPU_ERROR);
    }
    for (int i = 0; i < n; ++i) {
      const u128 q = div_u128_u64(y, a_lo[i]);
      u32 acc = b->acc[i];
      if (b->beta[i] != (u32)(u64)q || b->eps[i] != (u64)(y - q * a_lo[i])) {
        ++errors;
        const u64 a_hi = a_lo[i] + 2ULL * (b->len[i] - 1);
        acc = wide ? block_recurrence64(y, a_hi, a_lo[i]).acc : block_recurrence32((u64)y, (u32)a_hi, (u32)a_lo[i]).acc;
      }
      acc_sum += acc;
    }
    if (hi < a_min || hi == 0) break;
  }
  if (block_errors) *block_errors += errors;
  return (u64)(u32)(cpu + acc_sum);
}

}  // namespace pipeline
