#!/usr/bin/env bash
# Checks with AddressSanitizer + UndefinedBehaviorSanitizer on the host code (Linux), x <= 1e16:
#   cmake -S . -B build-asan -DPI_PARITY_SANITIZE=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build-asan -j
#   tools/sanitize_check.sh [build-asan]
# protect_shadow_gap=0 is needed with CUDA (the runtime maps memory in the shadow gap of ASan).
set -u
cd "$(dirname "$0")/.."
BUILD=${1:-build-asan}
export ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1:abort_on_error=0
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
export LSAN_OPTIONS=suppressions=$(pwd)/tools/lsan.supp:print_suppressions=1  # leaks inside the NVIDIA libraries
export PI_PARITY_BUILD=$BUILD
LOG="$BUILD/sanitize_$(date +%Y%m%d-%H%M).log"
TMP=$(mktemp -d)
status=0
run() {
  echo "=== $*" | tee -a "$LOG"
  "$@" 2>&1 | tail -12 | tee -a "$LOG"
  local s=${PIPESTATUS[0]}
  [ $s -ne 0 ] && { echo "FAILED (exit status $s)" | tee -a "$LOG"; status=1; }
}
echo "sanitizers $(date), $BUILD" | tee "$LOG"
run bash -c "cd $BUILD && ctest -LE long --output-on-failure"
run "$BUILD/gpu/pi_parity" test dodd
run "$BUILD/gpu/pi_parity" test cpu-fallback 100000
run "$BUILD/gpu/pi_parity" test small-quotient 1000 1000
run "$BUILD/gpu/pi_parity" test sweep 1e12 1
run "$BUILD/gpu/pi_parity" test sweep 1e16 0.5
run python3 tools/validate_end_to_end.py --only 12,13,14,15,16
run "$BUILD/gpu/pi_parity" run 1e16 --m32 --dstar 1 --checkpoint "$TMP/checkpoint.bin" --checkpoint-every 0.05 \
  --runfile "$TMP/run.json" --progress "$TMP/progress.json"
run "$BUILD/gpu/pi_parity" run 1e16 --cpu-only --m32
grep -E "ERROR: (Address|Leak)Sanitizer|runtime error" "$LOG" && status=1
rm -rf "$TMP"
echo "SANITIZERS: $([ $status -eq 0 ] && echo 'no errors' || echo 'ERRORS')" | tee -a "$LOG"
exit $status
