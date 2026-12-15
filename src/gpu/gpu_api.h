/* C interface of the GPU library (src/gpu/gpu_kernels.cu).
 *
 * The library is compiled with nvcc (on Windows with MSVC, as a DLL); the host program is compiled with GCC on both
 * Windows and Linux. The interface therefore uses only plain C types of fixed width.
 *
 * Work unit: a BLOCK of consecutive odd a = a_hi, a_hi - 2, ..., a_hi - 2(len - 1) for one value y. For each block
 * the GPU runs the recurrence of src/core/odd_wheel.hpp and returns
 *   acc  = Σ over the block of 2⌊(β + 1)/2⌋, mod 2^32       (β = ⌊y/a⌋)
 *   beta = final β mod 2^32,  eps = final ε                  (= ⌊y/a_lo⌋ and y mod a_lo when everything is right)
 *
 * Four kernels (KernelKind):
 *   K32     division-free recurrence, 32-bit state, y < 2^60 (initial state computed on the GPU)
 *   K64     division-free recurrence, 64-bit state, y >= 2^60 (initial state from the host)
 *   PDIV32  "small-quotient division" below the recurrence threshold: q = ⌊f/a⌋ < 2^22 from a float32 estimate
 *           corrected with integer steps; 32-bit state
 *   PDIV64  the same with 64-bit state
 *
 * Two SLOTS, each with page-locked host buffers and its own CUDA stream: the caller fills slot k+1 while the GPU
 * works on slot k. */
#ifndef PI_PARITY_GPU_API_H
#define PI_PARITY_GPU_API_H
#include <stdint.h>

#if defined(_WIN32) && defined(PI_PARITY_GPU_BUILD)
#define GPU_API __declspec(dllexport)
#elif defined(_WIN32)
#define GPU_API __declspec(dllimport)
#else
#define GPU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum KernelKind { KERNEL_K32 = 0, KERNEL_K64 = 1, KERNEL_PDIV32 = 2, KERNEL_PDIV64 = 3, KERNEL_KINDS = 4 };

typedef struct {
  char name[96];
  int sm_count, cc_major, cc_minor, clock_mhz;
  int driver_version, runtime_version;
  uint64_t memory_bytes;
} GpuInfo;

/* Host buffers of one slot, `capacity` blocks each. Inputs depend on the kind: K32/PDIV32 read y and a_hi32;
   K64/PDIV64 read the initial state eps0, gam0, d1_0, beta0 and a_hi64. All kinds read len and write acc, beta, eps. */
typedef struct {
  int capacity;
  uint64_t* y;
  uint32_t* a_hi32;
  uint64_t *eps0, *gam0, *d1_0, *a_hi64;
  uint32_t* beta0;
  uint32_t* len;
  uint32_t *acc, *beta;
  uint64_t* eps;
} GpuBuffers;

GPU_API int gpu_init(int device, GpuInfo* info);         /* 0 = ok */
GPU_API GpuBuffers* gpu_buffers(int slot, int capacity); /* slot 0 or 1; reallocates if capacity grows; NULL on error */
GPU_API int gpu_launch(int slot, int blocks, int kind);  /* asynchronous: copies in, kernel, copies out; 0 = ok */
GPU_API int gpu_wait(int slot);                          /* waits for the slot; results are then in its buffers */
GPU_API float gpu_kernel_ms(int slot);                   /* after gpu_wait: milliseconds of the kernel alone */
GPU_API int gpu_telemetry(unsigned* sm_clock_mhz, unsigned* temperature_c); /* 0 = ok (needs NVML) */
GPU_API const char* gpu_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
