#!/usr/bin/env bash
# A queue of runs on a remote machine, detached from the terminal (setsid + nohup, no systemd needed).
#
#   tools/run_queue.sh start  <queue file> [--dir DIR] [-- options of pi_parity run common to every value]
#   tools/run_queue.sh status [--dir DIR]
#   tools/run_queue.sh stop   [--dir DIR]
#
# Queue file: one line per value (empty lines and lines starting with # are ignored), fields separated by spaces:
#   <name> <expression> [expected=0|1] [estimate=<seconds>] [options of pi_parity run for this value only...]
#   e.g.  p2_92   2^92   expected=0
#         p10_30  10^30  expected=1  estimate=7500
# For each value, in order: quick validation (tools/validate.sh --quick; VALIDATE=0 skips it) -> pi_parity run with a
# checkpoint in DIR (automatic resume after errors or kills, at most MAX_RETRIES times) -> one line in
# DIR/results.tsv. The queue STOPS (file DIR/STOP with the reason) if the quick validation fails, if pi_parity exits
# with a non-recoverable error (2, 4, 6-10), if the parity is not the expected one, or if the time exceeds
# ESTIMATE_FACTOR (default 1.5) times the estimate. When the queue is done: file DIR/DONE. Run files go to
# DIR/runs/<expression>/<date>-<time>.json; logs to DIR/log_<name>.txt; progress to DIR/progress.json.
# Environment: PI_PARITY_BUILD (default build), CHECKPOINT_EVERY (default 600 s), MAX_RETRIES (default 20),
#              VALIDATE (default 1), ESTIMATE_FACTOR (default 1.5), PI_PARITY_PROVIDER (written to the run files).
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)
ACTION=${1:-}
[ -n "$ACTION" ] || { sed -n '2,20p' "$0"; exit 2; }
shift
QUEUE=""
if [ "$ACTION" = start ] || [ "$ACTION" = _run ]; then QUEUE=${1:-}; shift || true; fi
DIR="$ROOT/queue"; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR="$2"; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd)
PROGRAM="$ROOT/${PI_PARITY_BUILD:-build}/gpu/pi_parity"; [ -x "$PROGRAM.exe" ] && PROGRAM="$PROGRAM.exe"
PIDFILE="$DIR/queue.pid"; LOG="$DIR/queue.log"; RESULTS="$DIR/results.tsv"; COMMON="$DIR/common_options"
PY=python3; "$PY" -c 1 2>/dev/null || PY=python
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

last_result() {  # parity, seconds, block errors, recheck differences, M(10^j) differences, file, x of the newest run file
  "$PY" - "$DIR/runs/$1" <<'PYEOF'
import glob, json, os, sys
files = sorted(glob.glob(os.path.join(sys.argv[1], "*.json")), key=os.path.getmtime)
for f in reversed(files):
    r = json.load(open(f, encoding="utf-8"))
    if r.get("complete"):
        c = r["checks"]
        print(r["result"]["pi_parity"], round(r["times"]["total"], 1), r["result"]["block_errors"],
              c["recheck_differences"], c["M10_different"], os.path.basename(f), r["x"])
        break
PYEOF
}

run_queue() {  # runs detached
  echo $$ > "$PIDFILE"
  [ -f "$RESULTS" ] || printf 'name\texpression\tx\tparity\texpected\toutcome\tseconds\tblock_errors\trecheck_differences\tM10_different\tfile\n' > "$RESULTS"
  log "queue started: $QUEUE"
  while read -r NAME EXPRESSION REST; do
    [ -z "${NAME:-}" ] && continue
    case "$NAME" in \#*) continue ;; esac
    [ -f "$DIR/STOP" ] && { log "STOP present: leaving"; break; }
    [ -f "$DIR/done_$NAME" ] && continue
    EXPECTED="-"; ESTIMATE=""; OPTIONS=()
    for f in $REST; do
      case "$f" in expected=*) EXPECTED=${f#expected=} ;; estimate=*) ESTIMATE=${f#estimate=} ;; *) OPTIONS+=("$f") ;; esac
    done
    if [ "${VALIDATE:-1}" = 1 ]; then
      log "$NAME: quick validation"
      if ! bash tools/validate.sh "${PI_PARITY_BUILD:-build}" --quick >> "$DIR/validate_$NAME.log" 2>&1; then
        echo "quick validation failed before $NAME (see validate_$NAME.log)" > "$DIR/STOP"; log "VALIDATION FAILED: stopping"; break
      fi
    fi
    CHECKPOINT="$DIR/checkpoint_$NAME.bin"; tries=0; status=1; t0=$(date +%s)
    while true; do
      resume=(); [ -f "$CHECKPOINT" ] && resume=(--resume)
      log "$NAME: start $EXPRESSION (attempt $tries) ${resume[*]:-}"
      "$PROGRAM" run "$EXPRESSION" --out-dir "$DIR/runs" --checkpoint "$CHECKPOINT" \
        --checkpoint-every "${CHECKPOINT_EVERY:-600}" --progress "$DIR/progress.json" --log "$DIR/log_$NAME.txt" \
        "${resume[@]}" $(cat "$COMMON" 2>/dev/null) "${OPTIONS[@]}" >> "$DIR/log_$NAME.stdout" 2>&1
      status=$?
      log "$NAME: exit status $status"
      [ $status -eq 0 ] && break
      case $status in 2|4|6|7|8|9|10) break ;; esac  # not recoverable: do not retry blindly
      tries=$((tries + 1))
      [ $tries -ge "${MAX_RETRIES:-20}" ] && break
      sleep 10
    done
    SECONDS_USED=$(( $(date +%s) - t0 ))
    if [ $status -ne 0 ]; then
      printf '%s\t%s\t-\t-\t%s\tERROR_%s\t%s\t-\t-\t-\t-\n' "$NAME" "$EXPRESSION" "$EXPECTED" "$status" "$SECONDS_USED" >> "$RESULTS"
      echo "$NAME: pi_parity exited with $status" > "$DIR/STOP"; log "ERROR $status on $NAME: stopping"; break
    fi
    FOLDER=$(echo "$EXPRESSION" | sed 's/[^A-Za-z0-9^+.-]/_/g')
    read -r PARITY TOTAL ERRORS RECHECK M10 FILE X <<< "$(last_result "$FOLDER")"
    OUTCOME=ok
    [ "$EXPECTED" != "-" ] && [ "$PARITY" != "$EXPECTED" ] && OUTCOME=DIFFERENT
    [ "$ERRORS" != 0 ] || [ "$RECHECK" != 0 ] || [ "$M10" != 0 ] && OUTCOME=CHECKS
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$NAME" "$EXPRESSION" "$X" "$PARITY" "$EXPECTED" "$OUTCOME" \
      "$SECONDS_USED" "$ERRORS" "$RECHECK" "$M10" "$FILE" >> "$RESULTS"
    rm -f "$CHECKPOINT"
    date '+%F %T' > "$DIR/done_$NAME"
    log "$NAME: parity $PARITY (expected $EXPECTED), $SECONDS_USED s: $OUTCOME"
    if [ "$OUTCOME" != ok ]; then echo "$NAME: $OUTCOME (parity $PARITY, expected $EXPECTED)" > "$DIR/STOP"; log "stopping: $OUTCOME"; break; fi
    if [ -n "$ESTIMATE" ] && "$PY" -c "import sys; sys.exit(0 if $SECONDS_USED > ${ESTIMATE_FACTOR:-1.5} * $ESTIMATE else 1)"; then
      echo "$NAME: $SECONDS_USED s, more than ${ESTIMATE_FACTOR:-1.5} times the estimate ($ESTIMATE s)" > "$DIR/STOP"
      log "stopping: over the estimate"; break
    fi
  done < "$QUEUE"
  [ -f "$DIR/STOP" ] || { date '+%F %T' > "$DIR/DONE"; log "queue DONE"; }
  rm -f "$PIDFILE"
}

case "$ACTION" in
  start)
    [ -f "$QUEUE" ] || { echo "queue file not found: $QUEUE"; exit 2; }
    running && { echo "queue already running (pid $(cat "$PIDFILE"))"; exit 0; }
    QUEUE=$(cd "$(dirname "$QUEUE")" && pwd)/$(basename "$QUEUE")
    cp -f "$QUEUE" "$DIR/queue.txt"
    if [ ${#EXTRA[@]} -gt 0 ]; then printf '%s ' "${EXTRA[@]}" > "$COMMON"; fi
    rm -f "$DIR/STOP"
    setsid nohup bash "$0" _run "$DIR/queue.txt" --dir "$DIR" > /dev/null 2>&1 < /dev/null &
    sleep 1
    echo "queue started: $DIR (status: tools/run_queue.sh status --dir $DIR)"
    ;;
  _run) run_queue ;;
  status)
    if [ -f "$DIR/DONE" ]; then echo "DONE on $(cat "$DIR/DONE")"
    elif [ -f "$DIR/STOP" ]; then echo "STOPPED: $(cat "$DIR/STOP")"
    elif running; then echo "running (pid $(cat "$PIDFILE"))"; else echo "NOT running"; fi
    [ -f "$RESULTS" ] && { column -t -s $'\t' "$RESULTS" 2>/dev/null || cat "$RESULTS"; }
    [ -f "$DIR/progress.json" ] && cat "$DIR/progress.json"
    [ -f "$LOG" ] && tail -5 "$LOG"
    ;;
  stop)
    if running; then
      pid=$(cat "$PIDFILE")
      pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null
      rm -f "$PIDFILE"; echo "queue stopped: 'start' resumes from the last checkpoint"
    else echo "no queue running"; fi
    ;;
  *) echo "unknown action: $ACTION"; exit 2 ;;
esac
