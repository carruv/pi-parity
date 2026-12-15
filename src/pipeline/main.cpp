// pi_parity: parity of π(x) for x up to 2^107 with a CPU + GPU pipeline. Usage: pi_parity --help.
#include <omp.h>

#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

#include "pipeline.hpp"
#include "platform.hpp"
#include "run_file.hpp"
#include "self_tests.hpp"

using namespace pipeline;
using platform::log_printf;

static const char* const USAGE = R"(pi_parity: parity of pi(x) for 1 <= x <= 2^107 (CPU + NVIDIA GPU)

  pi_parity run <x> [options]       compute the parity of pi(x); x as 123, 1e20, 10^20, 2^97, 10^30-34484
  pi_parity test <name> [args]      self-test: dodd, walk, small-quotient, blocks, sweep, cpu-fallback
  pi_parity bench [--seconds S] [--json FILE] [--sweep-x X]
                                    machine benchmark (GPU kernels, sweep, CPU walk), JSON output

Options of run (defaults in brackets; none of them changes the result, only where and how fast it is computed):
  --zk K                 z = floor(K * x^(2/7)): end of the direct part [4]
  --c C                  L2 = floor(C * x^(2/5)): end of the Mertens sweep [1]
  --block-length N       odd a per GPU block [16384]
  --batch N              GPU blocks per launch [32768]
  --sweep-segment-bits B sweep segment of 2^B values per thread [16]
  --dstar D              fixed cut: CPU walk for d < D, GPU for d >= D; makes every partial sum reproducible
                         [0 = dynamic]
  --ymax-walk Y          d with x/d^2 > Y go to the GPU instead of the CPU walk (Y >= 2^60) [2^93]
  --m32                  keep M mod 2^32 instead of mod 2^8: T_odd is then checked mod 2^32 (more memory)
  --cpu-only             no GPU (slow; for small x and tests)
  --recheck-fraction F   share of GPU blocks recomputed on the CPU with direct divisions [0.001]
  --recheck-seed S       seed of that choice [0 = from the clock; written to the run file]
  --feed-threads N       threads preparing the d for the GPU [threads/8, at least 1]
  --early-walk-threads N threads walking during the sweep [threads/8, at least 1]
  --checkpoint FILE      save a checkpoint to FILE every --checkpoint-every seconds [600]
  --resume               resume from the checkpoint FILE
  --stop-after S         save a checkpoint and stop after S seconds (exit status 3)
  --runfile FILE         write the run file (JSON) to FILE
  --out-dir DIR          write the run file to DIR/<x as written>/<date>-<time>.json (never overwritten)
  --progress FILE        progress file (JSON), rewritten every few seconds
  --log FILE             append the log to FILE as well

Threads: OMP_NUM_THREADS, or else the CPUs the process may use (affinity and cgroup quota).
Exit status: 0 ok, 1 test failed, 2 bad arguments, 3 stopped (checkpoint saved), 4 bad checkpoint, 5 GPU error,
6 T(x) even, 7 GPU block errors, 8 word-size limit, 9 check of M(10^j) failed, 10 recheck differences.
)";

static std::string run_file_path(const std::string& dir, const std::string& expression) {
  std::string name;
  for (char ch : expression)
    name += (isalnum((unsigned char)ch) || ch == '^' || ch == '+' || ch == '-' || ch == '.') ? ch : '_';
  const std::string folder = dir + "/" + name;
  std::error_code ec;
  std::filesystem::create_directories(folder, ec);
  if (ec) {
    fprintf(stderr, "folder %s: %s\n", folder.c_str(), ec.message().c_str());
    exit(EXIT_BAD_ARGUMENTS);
  }
  char stamp[32];
  const time_t now = time(nullptr);
  strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", localtime(&now));
  for (int k = 1;; ++k) {
    const std::string path = folder + "/" + stamp + (k > 1 ? "-" + std::to_string(k) : std::string()) + ".json";
    if (FILE* f = fopen(path.c_str(), "rb")) {
      fclose(f);
      continue;
    }
    return path;
  }
}

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
    fputs(USAGE, argc < 2 ? stderr : stdout);
    return argc < 2 ? EXIT_BAD_ARGUMENTS : EXIT_OK;
  }
  const std::string command = argv[1];
  const platform::CpuQuota quota = platform::cpu_quota();
  if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(quota.threads);

  RunParams P;
  std::string log_path, run_path, out_dir, json_path;
  double bench_seconds = 20;
  u128 bench_sweep_x = (u128)10000000000ULL * 1000000000000ULL;  // 1e22
  std::vector<std::string> positional;
  try {
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + a);
        return argv[++i];
      };
      if (a == "--zk")
        P.zk = std::stod(value());
      else if (a == "--c")
        P.c = std::stod(value());
      else if (a == "--block-length")
        P.block_length = (u32)std::stoul(value());
      else if (a == "--batch")
        P.batch = std::stoi(value());
      else if (a == "--sweep-segment-bits")
        P.sweep_segment_bits = std::stoi(value());
      else if (a == "--dstar")
        P.dstar = (u64)parse_u128(value());
      else if (a == "--ymax-walk")
        P.ymax_walk = parse_u128(value());
      else if (a == "--m32")
        P.m32 = true;
      else if (a == "--cpu-only")
        P.cpu_only = true;
      else if (a == "--recheck-fraction")
        P.recheck_fraction = std::stod(value());
      else if (a == "--recheck-seed")
        P.recheck_seed = (u64)parse_u128(value());
      else if (a == "--feed-threads")
        P.feed_threads = std::stoi(value());
      else if (a == "--early-walk-threads")
        P.early_walk_threads = std::stoi(value());
      else if (a == "--checkpoint")
        P.checkpoint_file = value();
      else if (a == "--checkpoint-every")
        P.checkpoint_every = std::stod(value());
      else if (a == "--stop-after")
        P.stop_after = std::stod(value());
      else if (a == "--resume")
        P.resume = true;
      else if (a == "--runfile")
        run_path = value();
      else if (a == "--out-dir")
        out_dir = value();
      else if (a == "--progress")
        P.progress_file = value();
      else if (a == "--log")
        log_path = value();
      else if (a == "--json")
        json_path = value();
      else if (a == "--seconds")
        bench_seconds = std::stod(value());
      else if (a == "--sweep-x")
        bench_sweep_x = parse_u128(value());
      else if (a.rfind("--", 0) == 0)
        throw std::invalid_argument("unknown option " + a);
      else
        positional.push_back(a);
    }
    if (P.block_length < 1 || P.batch < 1 || P.sweep_segment_bits < 12 || P.sweep_segment_bits > 30 || P.zk <= 0 ||
        P.c <= 0)
      throw std::invalid_argument("parameter out of range (see --help)");
  } catch (std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return EXIT_BAD_ARGUMENTS;
  }
  if (!log_path.empty()) platform::log_file() = fopen(log_path.c_str(), "a");

  const bool needs_gpu = (command == "run" && !P.cpu_only) || command == "bench" ||
                         (command == "test" && !positional.empty() && test_needs_gpu(positional[0]));
  GpuInfo gpu{};
  if (needs_gpu) {
    if (gpu_init(0, &gpu)) {
      fprintf(stderr, "GPU: %s\n", gpu_last_error());
      return EXIT_GPU_ERROR;
    }
    log_printf("[gpu] %s, sm_%d%d, %d SM, %d MHz, driver %d, runtime %d\n", gpu.name, gpu.cc_major, gpu.cc_minor,
               gpu.sm_count, gpu.clock_mhz, gpu.driver_version, gpu.runtime_version);
  }

  if (command == "run") {
    if (positional.size() != 1) {
      fprintf(stderr, "run: exactly one x expected (see --help)\n");
      return EXIT_BAD_ARGUMENTS;
    }
    const std::string expression = positional[0];
    try {
      P.x = parse_u128(expression);
    } catch (std::exception& e) {
      fprintf(stderr, "invalid x: %s\n", e.what());
      return EXIT_BAD_ARGUMENTS;
    }
    if (P.x < 1 || P.x > X_MAX) {
      fprintf(stderr, "x must be in [1, 2^107]: the word-size limits are verified up to 2^107\n");
      return EXIT_BAD_ARGUMENTS;
    }
    if (!out_dir.empty()) run_path = run_file_path(out_dir, expression);
    log_printf("[run] x = %s = %s, git %s%s%s\n", expression.c_str(), to_string(P.x).c_str(), PI_PARITY_GIT,
               run_path.empty() ? "" : ", run file ", run_path.c_str());
    const Result R = compute(P);
    if (!run_path.empty() && !write_run_file(run_path, P, R, expression, needs_gpu ? &gpu : nullptr, quota))
      fprintf(stderr, "run file %s: writing failed\n", run_path.c_str());
    if (!R.complete) return EXIT_STOPPED;
    // T = T_odd + 2 floor(log2 x) holds only mod 4: beyond that, T_odd is compared (mod 2^8, or mod 2^32 with --m32)
    const u64 mask = P.m32 ? 0xffffffffULL : 0xffULL;
    log_printf("RESULT x=%s T mod 4 = %llu, T_odd mod 2^%d = %llu, parity of pi = %d, block errors = %llu, %.2f s\n",
               to_string(P.x).c_str(), (unsigned long long)R.T_mod4, P.m32 ? 32 : 8,
               (unsigned long long)(R.T_odd & mask), R.parity, (unsigned long long)R.sums.block_errors, R.seconds);
    log_printf("CSV,%s,%llu,%d,%llu,%llu,%.3f,%llu,%llu\n", to_string(P.x).c_str(), (unsigned long long)R.T_mod4,
               R.parity, (unsigned long long)(R.T_odd & mask), (unsigned long long)R.sums.block_errors, R.seconds,
               (unsigned long long)R.z, (unsigned long long)P.block_length);
    if (R.sums.recheck_differences) {
      log_printf("ERROR: %llu differences in the recheck of GPU blocks\n",
                 (unsigned long long)R.sums.recheck_differences);
      return EXIT_RECHECK_DIFFERENCES;
    }
    return R.sums.block_errors ? EXIT_BLOCK_ERRORS : EXIT_OK;
  }
  if (command == "test") {
    if (positional.empty()) {
      fprintf(stderr, "test: name expected (see --help)\n");
      return EXIT_BAD_ARGUMENTS;
    }
    return run_self_test(positional[0], std::vector<std::string>(positional.begin() + 1, positional.end()), P);
  }
  if (command == "bench") return run_benchmark(bench_seconds, bench_sweep_x, json_path, gpu, quota);
  fprintf(stderr, "unknown command: %s (see --help)\n", command.c_str());
  return EXIT_BAD_ARGUMENTS;
}
