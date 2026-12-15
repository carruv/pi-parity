#!/usr/bin/env bash
# Validation of a build, the same on Windows (Git Bash) and Linux.
#   tools/validate.sh [BUILD_DIR] [--quick]
# --quick: short checks for a new machine before a long run (about 2 minutes). Without it: the full validation
# (about 30-60 minutes on a laptop GPU). Stops with status 1 at the first failure; the log is written to
# validate_<os>_<date>.log in the build folder.
set -u
cd "$(dirname "$0")/.."
BUILD=build; QUICK=0
for a in "$@"; do case "$a" in --quick) QUICK=1 ;; *) BUILD="$a" ;; esac; done
EXT=""; [ -x "$BUILD/gpu/pi_parity.exe" ] && EXT=".exe"
PROGRAM="$BUILD/gpu/pi_parity$EXT"
PY=python3; "$PY" -c 1 2>/dev/null || PY=python  # on Windows "python3" may be the Store placeholder
OS=$(uname -s | tr 'A-Z' 'a-z' | cut -c1-5)
LOG="$BUILD/validate_${OS}_$(date +%Y%m%d-%H%M).log"
export PI_PARITY_BUILD="$BUILD"
step() {  # step <description> <command...>
  local description="$1"; shift
  echo "=== $description" | tee -a "$LOG"
  local t0=$(date +%s)
  "$@" 2>&1 | tee -a "$LOG"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then echo "FAILED ($description), exit status $status" | tee -a "$LOG"; exit 1; fi
  echo "--- ok ($(( $(date +%s) - t0 )) s)" | tee -a "$LOG"
}
echo "validation $(date) on $(uname -a), build $BUILD" | tee "$LOG"
if [ $QUICK -eq 1 ]; then
  step "odd-only identities (x <= 1e6)" "$BUILD/core_tests$EXT" wheel-quick
  step "D_odd on the GPU vs column sum and CPU walk" "$PROGRAM" test dodd
  step "small-quotient kernels vs CPU (2000 + 2000 y)" "$PROGRAM" test small-quotient 2000 2000
  step "GPU blocks with y in [2^97, 2^107] vs divisions" "$PROGRAM" test blocks 60 97 107
  step "T(10^k), k = 12, 15, 18, 21, end to end vs data/T_powers_of_10.csv" "$PY" tools/validate_end_to_end.py --only 12,15,18,21
else
  step "CPU tests (ctest, without the long ones)" bash -c "cd '$BUILD' && ctest -LE long --output-on-failure"
  step "D_odd on the GPU vs column sum and CPU walk" "$PROGRAM" test dodd
  step "CPU walk vs GPU 64 bit" "$PROGRAM" test walk 300 21
  step "small-quotient kernels vs CPU (10^4 + 10^4 y)" "$PROGRAM" test small-quotient 10000 10000
  step "GPU blocks with y in [2^61, 2^107] vs divisions" "$PROGRAM" test blocks 600 61 107
  for xc in "1e12 1" "1e16 0.5" "1e20 1" "1e22 4"; do
    set -- $xc
    step "Mertens sweep vs recursion, x=$1 c=$2" "$PROGRAM" test sweep $1 $2
  done
  step "pipeline without GPU vs grouped-S, every x <= 1e6" "$PROGRAM" test cpu-fallback 1000000
  step "end to end: 10^k (k = 12..24) vs table, T_odd vs reference (k <= 14), two parameter sets" \
    "$PY" tools/validate_end_to_end.py --kmax 24
fi
echo "VALIDATION COMPLETE: all ok" | tee -a "$LOG"
