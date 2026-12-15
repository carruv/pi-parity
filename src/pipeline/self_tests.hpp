// Self-tests (self_tests.cpp) and machine benchmark (bench.cpp) of the GPU program.
#pragma once
#include <string>
#include <vector>

#include "../gpu/gpu_api.h"
#include "pipeline.hpp"
#include "platform.hpp"

namespace pipeline {

bool test_needs_gpu(const std::string& name);
int run_self_test(const std::string& name, const std::vector<std::string>& args, const RunParams& P);

// Benchmark: GPU kernels, Mertens sweep at 1, 2, 4, ... threads, CPU walk and CPU parts. Writes JSON to stdout and,
// if json_path is not empty, to that file.
int run_benchmark(double seconds_per_kernel, u128 sweep_x, const std::string& json_path, const GpuInfo& gpu,
                  const platform::CpuQuota& quota);

}  // namespace pipeline
