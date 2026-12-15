// GPU library: the four block kernels and the two-slot launch machinery (interface in gpu_api.h).
//
// No floating point is used for any value that enters a result, except the float32 ESTIMATE of a quotient in the
// small-quotient kernels, which is always corrected with exact integer steps. No per-term division, no
// __umul64hi, no fast-math. GPU telemetry uses NVML when it is present (loaded at run time: the library works
// without it).
#define PI_PARITY_GPU_BUILD
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#include "gpu_api.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef unsigned long long u64;
typedef uint32_t u32;

static char last_error[256] = "";
static int fail(cudaError_t e, const char* where) {
  snprintf(last_error, sizeof last_error, "%s: %s", where, cudaGetErrorString(e));
  return 1;
}
#define CUDA_CHECK(call)                           \
  do {                                             \
    cudaError_t e_ = (call);                       \
    if (e_ != cudaSuccess) return fail(e_, #call); \
  } while (0)

// Launch shape and loop unrolling (chosen by measurement; they do not affect results). They can be changed at build
// time for measurements, e.g. cmake -DPI_PARITY_NVCC_FLAGS="-DUNROLL_K64=4".
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 128
#endif
#ifndef UNROLL_K32
#define UNROLL_K32 16
#endif
#ifndef UNROLL_K64
#define UNROLL_K64 2
#endif
#ifndef UNROLL_PDIV32
#define UNROLL_PDIV32 4
#endif
#ifndef UNROLL_PDIV64
#define UNROLL_PDIV64 2
#endif

// ---------------------------------------------------------------------------------------------------------------
// Division-free recurrence (see src/core/odd_wheel.hpp for the derivation). One CUDA thread = one block of `len`
// terms a = a_hi, a_hi - 2, ...
//
// K32: y < 2^60 and a < 2^30. The state (ε, δ1, β, γ) is kept mod 2^32. Validity: for a >= a_min (a³ >= 8y) the
// value f = ε + γ + a satisfies 0 <= f < 4a <= 2^32 - 4 (a odd, a < 2^30), so f is exact in 32 bits and the three
// comparisons give δ2 = ⌊f/a⌋ - 1 exactly; 2a and 3a are below 2^32 as well. β and acc wrap mod 2^32, which is
// what is returned. The host checks a_hi < 2^30 for every block (pipeline.cpp).
template <int UNROLL>
__global__ void kernel_k32(const u64* __restrict__ ys, const u32* __restrict__ a_his, const u32* __restrict__ lens,
                           int n, u32* __restrict__ out_acc, u32* __restrict__ out_beta, u64* __restrict__ out_eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const u64 y = ys[t];
  const u32 a_hi = a_his[t], len = lens[t];
  // initial state at a_hi + 2 and a_hi + 4: two 64-bit divisions per block
  const u64 a2 = (u64)a_hi + 2, a4 = (u64)a_hi + 4, b2 = y / a2, b4 = y / a4;
  u32 eps = (u32)(y - b2 * a2), d1 = (u32)(b2 - b4), beta = (u32)b2, gam = 2u * beta - a_hi * d1, acc = 0, a = a_hi;
#pragma unroll UNROLL
  for (u32 i = 0; i < len; ++i) {
    const u32 f = eps + gam + a;                                            // 0 <= f < 4a
    const u32 d2 = (u32)(f >= 2u * a) + (u32)(f >= 3u * a) - (u32)(f < a);  // ⌊f/a⌋ - 1
    const u32 t2 = d2 * a;
    eps = f - a - t2;  // y mod a
    d1 += d2;          // β(a) - β(a+2)
    gam += 4u * d1 - t2;
    beta += d1;                 // ⌊y/a⌋ mod 2^32
    acc += beta + (beta & 1u);  // 2⌊(β+1)/2⌋
    a -= 2u;
  }
  out_acc[t] = acc;
  out_beta[t] = beta;
  out_eps[t] = eps;
}

// K64: y >= 2^60 (up to 2^107) and a < 2^61. ε, γ, δ1 and a are 64-bit; the initial state comes from the host
// (block_start64). Validity: 0 <= f < 4a < 2^63, so f, 2a and 3a are exact; β and acc wrap mod 2^32.
// The comparisons are written as selections, which is faster on the GPU than multiplying by δ2.
template <int UNROLL>
__global__ void kernel_k64(const u64* __restrict__ eps0, const u64* __restrict__ gam0, const u64* __restrict__ d1_0,
                           const u32* __restrict__ beta0, const u64* __restrict__ a_his, const u32* __restrict__ lens,
                           int n, u32* __restrict__ out_acc, u32* __restrict__ out_beta, u64* __restrict__ out_eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  u64 eps = eps0[t], gam = gam0[t], d1 = d1_0[t], a = a_his[t];
  u32 beta = beta0[t], acc = 0;
  const u32 len = lens[t];
#pragma unroll UNROLL
  for (u32 i = 0; i < len; ++i) {
    const u64 f = eps + gam + a;  // 0 <= f < 4a < 2^63
    const bool ge2 = f >= 2 * a, ge3 = f >= 3 * a, lt1 = f < a;
    const u64 t2 = (ge2 ? a : 0) + (ge3 ? a : 0) - (lt1 ? a : 0);  // δ2·a
    const u64 d2 = (u64)ge2 + (u64)ge3 - (u64)lt1;
    eps = f - a - t2;
    d1 += d2;
    gam += 4 * d1 - t2;
    beta += (u32)d1;
    acc += beta + (beta & 1u);
    a -= 2;
  }
  out_acc[t] = acc;
  out_beta[t] = beta;
  out_eps[t] = eps;
}

// ---------------------------------------------------------------------------------------------------------------
// Small-quotient division, for a_s <= a < a_min (a_s = odd number near y^(1/3)/64): there δ2 may exceed 2, so
// q = ⌊f/a⌋ is computed: q0 = trunc(float(f) * (1/float(a))) is within a few units of q (q < 2^22, so float32 with
// its 24-bit mantissa is accurate enough), then corrected by the two while loops until 0 <= f - q·a < a.
// Then δ2 = q - 1, ε = f - q·a, δ1 += δ2, γ += 4δ1 - (q·a - a), β += δ1, acc += β + (β & 1).
//
// PDIV32: needs f < 2^32 along the whole block: the host uses this kernel only when 8y/a_lo² + 1 + 5a_hi < 2^32.
template <int UNROLL>
__global__ void kernel_pdiv32(const u64* __restrict__ ys, const u32* __restrict__ a_his, const u32* __restrict__ lens,
                              int n, u32* __restrict__ out_acc, u32* __restrict__ out_beta, u64* __restrict__ out_eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const u64 y = ys[t];
  const u32 a_hi = a_his[t], len = lens[t];
  const u64 a2 = (u64)a_hi + 2, a4 = (u64)a_hi + 4, b2 = y / a2, b4 = y / a4;
  u32 eps = (u32)(y - b2 * a2), d1 = (u32)(b2 - b4), beta = (u32)b2, gam = 2u * beta - a_hi * d1, acc = 0, a = a_hi;
#pragma unroll UNROLL
  for (u32 i = 0; i < len; ++i) {
    const u32 f = eps + gam + a;
    u32 q = __float2uint_rz(__uint2float_rz(f) * __frcp_rn(__uint2float_rn(a)));  // estimate of ⌊f/a⌋
    u32 qa = q * a;
    while (qa > f) {  // correction: exact ⌊f/a⌋
      --q;
      qa -= a;
    }
    while (f - qa >= a) {
      ++q;
      qa += a;
    }
    eps = f - qa;
    d1 += q - 1u;
    gam += 4u * d1 - (qa - a);
    beta += d1;
    acc += beta + (beta & 1u);
    a -= 2u;
  }
  out_acc[t] = acc;
  out_beta[t] = beta;
  out_eps[t] = eps;
}

// PDIV64: 64-bit state. The host checks f <= 8y/a_s² + 2a_min < 2^63 for every d (pipeline.cpp).
template <int UNROLL>
__global__ void kernel_pdiv64(const u64* __restrict__ eps0, const u64* __restrict__ gam0, const u64* __restrict__ d1_0,
                              const u32* __restrict__ beta0, const u64* __restrict__ a_his,
                              const u32* __restrict__ lens, int n, u32* __restrict__ out_acc,
                              u32* __restrict__ out_beta, u64* __restrict__ out_eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  u64 eps = eps0[t], gam = gam0[t], d1 = d1_0[t], a = a_his[t];
  u32 beta = beta0[t], acc = 0;
  const u32 len = lens[t];
#pragma unroll UNROLL
  for (u32 i = 0; i < len; ++i) {
    const u64 f = eps + gam + a;
    u64 q = (u64)__float2ull_rz(__ull2float_rz(f) * __frcp_rn(__ull2float_rn(a)));
    u64 qa = q * a;
    while (qa > f) {
      --q;
      qa -= a;
    }
    while (f - qa >= a) {
      ++q;
      qa += a;
    }
    eps = f - qa;
    d1 += q - 1;
    gam += 4 * d1 - (qa - a);
    beta += (u32)d1;
    acc += beta + (beta & 1u);
    a -= 2;
  }
  out_acc[t] = acc;
  out_beta[t] = beta;
  out_eps[t] = eps;
}

// ---------------------------------------------------------------------------------------------------------------
// Slots
struct Slot {
  GpuBuffers host{};                                                   // page-locked host buffers
  u64 *y = 0, *eps0 = 0, *gam0 = 0, *d1_0 = 0, *a_hi64 = 0, *eps = 0;  // device buffers
  u32 *a_hi32 = 0, *beta0 = 0, *len = 0, *acc = 0, *beta = 0;
  cudaStream_t stream = 0;
  cudaEvent_t kernel_start = 0, kernel_end = 0;  // time of the kernel alone (without copies) of the last launch
};
static Slot slots[2];

static void free_slot(Slot& s) {
  cudaFreeHost(s.host.y);
  cudaFreeHost(s.host.a_hi32);
  cudaFreeHost(s.host.eps0);
  cudaFreeHost(s.host.gam0);
  cudaFreeHost(s.host.d1_0);
  cudaFreeHost(s.host.a_hi64);
  cudaFreeHost(s.host.beta0);
  cudaFreeHost(s.host.len);
  cudaFreeHost(s.host.acc);
  cudaFreeHost(s.host.beta);
  cudaFreeHost(s.host.eps);
  cudaFree(s.y);
  cudaFree(s.a_hi32);
  cudaFree(s.eps0);
  cudaFree(s.gam0);
  cudaFree(s.d1_0);
  cudaFree(s.a_hi64);
  cudaFree(s.beta0);
  cudaFree(s.len);
  cudaFree(s.acc);
  cudaFree(s.beta);
  cudaFree(s.eps);
  const cudaStream_t stream = s.stream;
  const cudaEvent_t e0 = s.kernel_start, e1 = s.kernel_end;
  s = Slot();
  s.stream = stream;
  s.kernel_start = e0;
  s.kernel_end = e1;
}

// ---------------------------------------------------------------------------------------------------------------
// NVML, loaded at run time (only for the SM clock and temperature in the benchmark)
typedef int (*NvmlInit)(void);
typedef int (*NvmlGetHandle)(unsigned, void**);
typedef int (*NvmlGetValue)(void*, int, unsigned*);
static void* nvml_device = 0;
static NvmlGetValue nvml_clock = 0, nvml_temperature = 0;
static const int NVML_CLOCK_SM = 1, NVML_TEMPERATURE_GPU = 0;
static void load_nvml() {
#ifdef _WIN32
  HMODULE lib = LoadLibraryA("nvml.dll");
  if (!lib) lib = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");  // default install folder
  if (!lib) return;
  auto symbol = [&](const char* name) { return (void*)GetProcAddress(lib, name); };
#else
  void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
  if (!lib) return;
  auto symbol = [&](const char* name) { return dlsym(lib, name); };
#endif
  auto init = (NvmlInit)symbol("nvmlInit_v2");
  auto get_handle = (NvmlGetHandle)symbol("nvmlDeviceGetHandleByIndex_v2");
  nvml_clock = (NvmlGetValue)symbol("nvmlDeviceGetClockInfo");
  nvml_temperature = (NvmlGetValue)symbol("nvmlDeviceGetTemperature");
  if (!init || !get_handle || !nvml_clock || !nvml_temperature || init() != 0 || get_handle(0, &nvml_device) != 0)
    nvml_device = 0;
}

extern "C" {

GPU_API int gpu_init(int device, GpuInfo* info) {
  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, device));
  if (info) {
    memset(info, 0, sizeof *info);
    strncpy(info->name, p.name, sizeof info->name - 1);
    info->sm_count = p.multiProcessorCount;
    info->cc_major = p.major;
    info->cc_minor = p.minor;
    int clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
    info->clock_mhz = clock_khz / 1000;
    cudaDriverGetVersion(&info->driver_version);
    cudaRuntimeGetVersion(&info->runtime_version);
    info->memory_bytes = p.totalGlobalMem;
  }
  for (int k = 0; k < 2; ++k) {
    if (!slots[k].stream) CUDA_CHECK(cudaStreamCreateWithFlags(&slots[k].stream, cudaStreamNonBlocking));
    if (!slots[k].kernel_start) {
      CUDA_CHECK(cudaEventCreate(&slots[k].kernel_start));
      CUDA_CHECK(cudaEventCreate(&slots[k].kernel_end));
    }
  }
  load_nvml();
  return 0;
}

GPU_API GpuBuffers* gpu_buffers(int slot, int capacity) {
  Slot& s = slots[slot];
  if (capacity <= s.host.capacity) return &s.host;
  free_slot(s);
  const size_t n = (size_t)capacity;
  const bool ok =
      cudaMallocHost(&s.host.y, n * 8) == cudaSuccess && cudaMallocHost(&s.host.a_hi32, n * 4) == cudaSuccess &&
      cudaMallocHost(&s.host.eps0, n * 8) == cudaSuccess && cudaMallocHost(&s.host.gam0, n * 8) == cudaSuccess &&
      cudaMallocHost(&s.host.d1_0, n * 8) == cudaSuccess && cudaMallocHost(&s.host.a_hi64, n * 8) == cudaSuccess &&
      cudaMallocHost(&s.host.beta0, n * 4) == cudaSuccess && cudaMallocHost(&s.host.len, n * 4) == cudaSuccess &&
      cudaMallocHost(&s.host.acc, n * 4) == cudaSuccess && cudaMallocHost(&s.host.beta, n * 4) == cudaSuccess &&
      cudaMallocHost(&s.host.eps, n * 8) == cudaSuccess && cudaMalloc(&s.y, n * 8) == cudaSuccess &&
      cudaMalloc(&s.a_hi32, n * 4) == cudaSuccess && cudaMalloc(&s.eps0, n * 8) == cudaSuccess &&
      cudaMalloc(&s.gam0, n * 8) == cudaSuccess && cudaMalloc(&s.d1_0, n * 8) == cudaSuccess &&
      cudaMalloc(&s.a_hi64, n * 8) == cudaSuccess && cudaMalloc(&s.beta0, n * 4) == cudaSuccess &&
      cudaMalloc(&s.len, n * 4) == cudaSuccess && cudaMalloc(&s.acc, n * 4) == cudaSuccess &&
      cudaMalloc(&s.beta, n * 4) == cudaSuccess && cudaMalloc(&s.eps, n * 8) == cudaSuccess;
  if (!ok) {
    snprintf(last_error, sizeof last_error, "allocation of buffers for %d blocks failed", capacity);
    return 0;
  }
  s.host.capacity = capacity;
  return &s.host;
}

GPU_API int gpu_launch(int slot, int n, int kind) {
  Slot& s = slots[slot];
  if (n <= 0) return 0;
  const int grid = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
  const bool state_from_host = kind == KERNEL_K64 || kind == KERNEL_PDIV64;
  if (!state_from_host) {
    CUDA_CHECK(cudaMemcpyAsync(s.y, s.host.y, n * 8, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.a_hi32, s.host.a_hi32, n * 4, cudaMemcpyHostToDevice, s.stream));
  } else {
    CUDA_CHECK(cudaMemcpyAsync(s.eps0, s.host.eps0, n * 8, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.gam0, s.host.gam0, n * 8, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.d1_0, s.host.d1_0, n * 8, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.beta0, s.host.beta0, n * 4, cudaMemcpyHostToDevice, s.stream));
    CUDA_CHECK(cudaMemcpyAsync(s.a_hi64, s.host.a_hi64, n * 8, cudaMemcpyHostToDevice, s.stream));
  }
  CUDA_CHECK(cudaMemcpyAsync(s.len, s.host.len, n * 4, cudaMemcpyHostToDevice, s.stream));
  CUDA_CHECK(cudaEventRecord(s.kernel_start, s.stream));
  switch (kind) {
    case KERNEL_K32:
      kernel_k32<UNROLL_K32><<<grid, THREADS_PER_BLOCK, 0, s.stream>>>(s.y, s.a_hi32, s.len, n, s.acc, s.beta, s.eps);
      break;
    case KERNEL_K64:
      kernel_k64<UNROLL_K64><<<grid, THREADS_PER_BLOCK, 0, s.stream>>>(s.eps0, s.gam0, s.d1_0, s.beta0, s.a_hi64, s.len,
                                                                       n, s.acc, s.beta, s.eps);
      break;
    case KERNEL_PDIV32:
      kernel_pdiv32<UNROLL_PDIV32>
          <<<grid, THREADS_PER_BLOCK, 0, s.stream>>>(s.y, s.a_hi32, s.len, n, s.acc, s.beta, s.eps);
      break;
    case KERNEL_PDIV64:
      kernel_pdiv64<UNROLL_PDIV64><<<grid, THREADS_PER_BLOCK, 0, s.stream>>>(s.eps0, s.gam0, s.d1_0, s.beta0, s.a_hi64,
                                                                             s.len, n, s.acc, s.beta, s.eps);
      break;
    default:
      snprintf(last_error, sizeof last_error, "unknown kernel kind %d", kind);
      return 1;
  }
  CUDA_CHECK(cudaEventRecord(s.kernel_end, s.stream));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(s.host.acc, s.acc, n * 4, cudaMemcpyDeviceToHost, s.stream));
  CUDA_CHECK(cudaMemcpyAsync(s.host.beta, s.beta, n * 4, cudaMemcpyDeviceToHost, s.stream));
  CUDA_CHECK(cudaMemcpyAsync(s.host.eps, s.eps, n * 8, cudaMemcpyDeviceToHost, s.stream));
  return 0;
}

GPU_API int gpu_wait(int slot) {
  CUDA_CHECK(cudaStreamSynchronize(slots[slot].stream));
  return 0;
}

GPU_API float gpu_kernel_ms(int slot) {
  float ms = 0;
  if (cudaEventElapsedTime(&ms, slots[slot].kernel_start, slots[slot].kernel_end) != cudaSuccess) return -1;
  return ms;
}

GPU_API int gpu_telemetry(unsigned* sm_clock_mhz, unsigned* temperature_c) {
  *sm_clock_mhz = *temperature_c = 0;
  if (!nvml_device) return 1;
  nvml_clock(nvml_device, NVML_CLOCK_SM, sm_clock_mhz);
  nvml_temperature(nvml_device, NVML_TEMPERATURE_GPU, temperature_c);
  return 0;
}

GPU_API const char* gpu_last_error(void) { return last_error; }

}  // extern "C"
