cmake_minimum_required(VERSION 3.16)
project(PiParity CXX)

# Targets:
#   pi_parity    the CPU + GPU program (needs the CUDA Toolkit; build/gpu/pi_parity, with the GPU library next to it)
#   core_tests   tests of the CPU building blocks (no GPU)
#   reference    the short reference implementation (reference/parity_reference.cpp, no GPU)
# Options:
#   -DPI_PARITY_GPU=OFF          build only the CPU targets
#   -DPI_PARITY_CUDA_ARCH=sm_89  GPU architecture for nvcc (sm_75 T500/T4, sm_80 A100, sm_86/sm_89 RTX 30/40, sm_90 H100)
#   -DPI_PARITY_NVCC_FLAGS=...   extra nvcc flags, e.g. "-DUNROLL_K64=4" (kernel tuning for measurements)
#   -DPI_PARITY_SANITIZE=ON      AddressSanitizer + UndefinedBehaviorSanitizer on the host code (Linux)
#
# The host program is always compiled with GCC (MinGW-w64 on Windows). The GPU library is compiled with nvcc:
#   Windows: as a DLL with nvcc + MSVC (tools/nvcc.cmd loads the Visual Studio Build Tools environment);
#   Linux:   as a shared library (-shared -fPIC), found next to the executable (rpath $ORIGIN).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
if(MINGW)
  # MinGW does not align the stack to 32 bytes for AVX: without this, copies of structs can crash
  add_compile_options(-Wa,-muse-unaligned-vector-move)
endif()

option(PI_PARITY_GPU "Build the CPU + GPU program (needs nvcc)" ON)
set(PI_PARITY_CUDA_ARCH "sm_75" CACHE STRING "GPU architecture for nvcc")
set(PI_PARITY_NVCC_FLAGS "" CACHE STRING "extra nvcc flags (measurements only, e.g. -DUNROLL_K64=4)")
separate_arguments(_nvcc_extra UNIX_COMMAND "${PI_PARITY_NVCC_FLAGS}")
option(PI_PARITY_SANITIZE "AddressSanitizer + UndefinedBehaviorSanitizer (host code)" OFF)

find_package(OpenMP REQUIRED)

add_library(core INTERFACE)
target_include_directories(core INTERFACE src)
target_link_libraries(core INTERFACE OpenMP::OpenMP_CXX)
target_compile_options(core INTERFACE -Wall -Wextra)
if(MINGW)
  # static libstdc++; WinLibs has libgomp only as a DLL: copy it next to the executables
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static-libgcc -static-libstdc++")
  get_filename_component(_compiler_dir ${CMAKE_CXX_COMPILER} DIRECTORY)
  foreach(_dll libgomp-1.dll libwinpthread-1.dll libgcc_s_seh-1.dll)
    if(EXISTS ${_compiler_dir}/${_dll})
      file(COPY ${_compiler_dir}/${_dll} DESTINATION ${CMAKE_BINARY_DIR})
      file(COPY ${_compiler_dir}/${_dll} DESTINATION ${CMAKE_BINARY_DIR}/gpu)
    endif()
  endforeach()
endif()
if(PI_PARITY_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_executable(core_tests tests/core_tests.cpp)
target_link_libraries(core_tests core)

add_executable(reference reference/parity_reference.cpp)
target_compile_options(reference PRIVATE -Wall -Wextra)

if(PI_PARITY_GPU)
  set(_gpu_dir ${CMAKE_BINARY_DIR}/gpu)
  file(MAKE_DIRECTORY ${_gpu_dir})
  set(_cu ${CMAKE_SOURCE_DIR}/src/gpu/gpu_kernels.cu)
  if(WIN32)
    set(GPU_LIBRARY ${_gpu_dir}/pi_parity_gpu.dll)
    file(RELATIVE_PATH _relative_out ${CMAKE_SOURCE_DIR} ${GPU_LIBRARY})
    file(TO_NATIVE_PATH ${_relative_out} _relative_out)
    add_custom_command(OUTPUT ${GPU_LIBRARY}
      COMMAND cmd /c tools\\nvcc.cmd -O3 -arch=${PI_PARITY_CUDA_ARCH} ${_nvcc_extra} --shared -o ${_relative_out} src\\gpu\\gpu_kernels.cu
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      DEPENDS ${_cu} ${CMAKE_SOURCE_DIR}/src/gpu/gpu_api.h
      COMMENT "nvcc (MSVC) -> ${GPU_LIBRARY}")
  else()
    find_program(NVCC_EXECUTABLE nvcc HINTS ENV CUDA_HOME PATH_SUFFIXES bin PATHS /usr/local/cuda/bin)
    if(NOT NVCC_EXECUTABLE)
      message(FATAL_ERROR "nvcc not found: install the CUDA Toolkit, put nvcc on PATH, or use -DPI_PARITY_GPU=OFF")
    endif()
    set(GPU_LIBRARY ${_gpu_dir}/libpi_parity_gpu.so)
    add_custom_command(OUTPUT ${GPU_LIBRARY}
      COMMAND ${NVCC_EXECUTABLE} -O3 -arch=${PI_PARITY_CUDA_ARCH} ${_nvcc_extra} --shared -Xcompiler -fPIC -o ${GPU_LIBRARY} ${_cu} -ldl
      DEPENDS ${_cu} ${CMAKE_SOURCE_DIR}/src/gpu/gpu_api.h
      COMMENT "nvcc -> ${GPU_LIBRARY}")
  endif()
  add_custom_target(pi_parity_gpu DEPENDS ${GPU_LIBRARY})
  add_executable(pi_parity
    src/pipeline/main.cpp src/pipeline/pipeline.cpp src/pipeline/gpu_feeder.cpp src/pipeline/gpu_blocks.cpp
    src/pipeline/self_tests.cpp src/pipeline/bench.cpp)
  add_dependencies(pi_parity pi_parity_gpu)
  # git commit of the source, written to every run file (regenerated at every build; from GIT_HASH in a source archive)
  add_custom_target(git_hash COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/git_hash.h
                    -P ${CMAKE_SOURCE_DIR}/cmake/git_hash.cmake BYPRODUCTS ${CMAKE_BINARY_DIR}/git_hash.h)
  add_dependencies(pi_parity git_hash)
  target_include_directories(pi_parity PRIVATE ${CMAKE_BINARY_DIR})
  target_link_libraries(pi_parity core ${GPU_LIBRARY})
  set_target_properties(pi_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${_gpu_dir})
  if(NOT WIN32)
    set_target_properties(pi_parity PROPERTIES BUILD_RPATH "\$ORIGIN")
  endif()
endif()

enable_testing()
foreach(section basics divisor exact parity wheel roots)
  add_test(NAME ${section} COMMAND core_tests ${section})
endforeach()
foreach(section random1e9 known wheel1e7)
  add_test(NAME ${section} COMMAND core_tests ${section})
  set_tests_properties(${section} PROPERTIES LABELS long)
endforeach()
add_test(NAME reference_self_check COMMAND reference --self-check 1000000)
