// Operating-system services used by the program: CPU and memory information, the number of usable threads,
// atomic file writes, a log that goes to stdout and optionally to a file, and a monotonic clock.
// Windows (MinGW-w64 GCC) and Linux (GCC) only.
#pragma once
#include <omp.h>

#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#ifdef _WIN32
#define PSAPI_VERSION 2
// clang-format off: windows.h must come before psapi.h
#include <windows.h>
#include <psapi.h>
// clang-format on
#else
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace platform {

#ifdef _WIN32
inline const char* os_name() { return "windows"; }
inline double peak_memory_mb() {
  PROCESS_MEMORY_COUNTERS pmc;
  return K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? pmc.PeakWorkingSetSize / 1048576.0 : -1.0;
}
inline double total_memory_gb() {
  MEMORYSTATUSEX m;
  m.dwLength = sizeof m;
  return GlobalMemoryStatusEx(&m) ? (double)m.ullTotalPhys / 1073741824.0 : -1.0;
}
inline int physical_cores() {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  std::vector<char> buffer(len);
  if (!len || !GetLogicalProcessorInformationEx(RelationProcessorCore,
                                                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buffer.data(), &len))
    return -1;
  int n = 0;
  for (DWORD offset = 0; offset < len; ++n)
    offset += ((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buffer.data() + offset))->Size;
  return n;
}
#else
inline const char* os_name() { return "linux"; }
inline double peak_memory_mb() {
  struct rusage r;
  getrusage(RUSAGE_SELF, &r);
  return (double)r.ru_maxrss / 1024.0;
}
inline double total_memory_gb() {
  return (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE) / 1073741824.0;
}
inline int physical_cores() {  // distinct (physical id, core id) pairs in /proc/cpuinfo
  FILE* f = fopen("/proc/cpuinfo", "r");
  if (!f) return -1;
  std::set<std::pair<int, int> > cores;
  char line[512];
  int physical_id = 0;
  while (fgets(line, sizeof line, f)) {
    int v;
    if (sscanf(line, "physical id : %d", &v) == 1)
      physical_id = v;
    else if (sscanf(line, "core id : %d", &v) == 1)
      cores.insert({physical_id, v});
  }
  fclose(f);
  return cores.empty() ? -1 : (int)cores.size();
}
#endif

// CPUs really available to the process. In a container, nproc and hardware_concurrency see the whole machine
// (for example 128) while the cgroup quota grants fewer (for example 30.72): the program uses
// min(affinity, floor(quota)) threads unless OMP_NUM_THREADS is set.
struct CpuQuota {
  int affinity = 0;
  double quota = 0;
  int threads = 0;
};
inline CpuQuota cpu_quota() {
  CpuQuota q;
  q.threads = (int)std::thread::hardware_concurrency();
#ifndef _WIN32
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) q.affinity = CPU_COUNT(&set);
  if (FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r")) {  // cgroup v2: "<quota> <period>" or "max <period>"
    char quota[64] = {0};
    std::int64_t period = 0;
    if (fscanf(f, "%63s %" SCNd64, quota, &period) == 2 && strcmp(quota, "max") != 0 && period > 0)
      q.quota = atof(quota) / (double)period;
    fclose(f);
  } else {  // cgroup v1
    std::int64_t quota = -1, period = 0;
    if (FILE* g = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
      if (fscanf(g, "%" SCNd64, &quota) != 1) quota = -1;
      fclose(g);
    }
    if (FILE* g = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
      if (fscanf(g, "%" SCNd64, &period) != 1) period = 0;
      fclose(g);
    }
    if (quota > 0 && period > 0) q.quota = (double)quota / (double)period;
  }
  if (q.affinity > 0) q.threads = q.affinity;
  if (q.quota >= 1) q.threads = std::min(q.threads, (int)q.quota);
#endif
  q.threads = std::max(1, q.threads);
  return q;
}

inline std::string cpu_model() {
#if defined(__x86_64__) || defined(__i386__)
  unsigned r[12] = {0};
  for (unsigned i = 0; i < 3; ++i)
    __get_cpuid(0x80000002u + i, &r[4 * i], &r[4 * i + 1], &r[4 * i + 2], &r[4 * i + 3]);  // brand string
  char brand[49];
  memcpy(brand, r, 48);
  brand[48] = 0;
  std::string m(brand);
  while (!m.empty() && m.back() == ' ') m.pop_back();
  while (!m.empty() && m.front() == ' ') m.erase(m.begin());
  return m;
#else
  return "unknown";
#endif
}

// Atomic write: temporary file, flush to disk, then replace (rename on POSIX, MoveFileEx on Windows), so that a
// crash leaves either the old or the new file, never a truncated one. Binary mode: same bytes on both systems.
inline bool write_file_atomic(const std::string& path, const std::string& data) {
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  bool ok = fwrite(data.data(), 1, data.size(), f) == data.size() && fflush(f) == 0;
#ifndef _WIN32
  ok = ok && fsync(fileno(f)) == 0;
#endif
  ok = (fclose(f) == 0) && ok;
  if (!ok) return false;
#ifdef _WIN32
  return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
  return std::rename(tmp.c_str(), path.c_str()) == 0;
#endif
}

// Seconds since the first call (monotonic clock).
inline double now_seconds() {
  static const auto start = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Log file (stdout only when null). log_printf writes to stdout and, if set, to the log file; both are flushed.
inline FILE*& log_file() {
  static FILE* f = nullptr;
  return f;
}
inline void log_printf(const char* format, ...) __attribute__((format(printf, 1, 2)));
inline void log_printf(const char* format, ...) {
  va_list args;
  va_start(args, format);
  vfprintf(stdout, format, args);
  va_end(args);
  fflush(stdout);
  if (FILE* f = log_file()) {
    va_start(args, format);
    vfprintf(f, format, args);
    va_end(args);
    fflush(f);
  }
}

}  // namespace platform
