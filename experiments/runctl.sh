#!/bin/bash
# Run the experiment queue in the background, independent of any Claude Code session.
#
#   runctl.sh start    start (or continue) the queue, detached
#   runctl.sh pause    freeze the current job: no CPU/GPU, but it keeps its memory
#   runctl.sh resume   unfreeze a paused job
#   runctl.sh stop     kill the current job and free its memory; `start` later re-runs it,
#                      and finished completion files / judged conditions are skipped
#   runctl.sh status   state, current job, queue, last log lines
#
# Jobs are the lines of experiments/queue.txt (blank lines and # comments skipped), run in order.
# A job that exits 0 is appended to experiments/queue.done and never re-run; a failing job halts the queue.
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)"
Q="${RUNCTL_QUEUE:-$DIR/experiments/queue.txt}"
DONE="${Q%.txt}.done"
STATE="${Q%.txt}.state"
LOG="${RUNCTL_LOG:-$DIR/../queue.log}"
mkdir -p "$STATE"
touch "$DONE"

export PYTORCH_ENABLE_MPS_FALLBACK=1
# cap Metal memory at ~32 GB so a leak fails loudly instead of swapping the machine
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.62 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5

next_job() {
  grep -v -e '^[[:space:]]*$' -e '^[[:space:]]*#' "$Q" | while IFS= read -r job; do
    grep -qxF -- "$job" "$DONE" || { echo "$job"; break; }
  done
}

runner_pid() {
  local p
  p=$(cat "$STATE/runner.pid" 2>/dev/null) || return 1
  kill -0 "$p" 2>/dev/null && echo "$p"
}

# all processes in the runner's process group (runner + current job and its children)
signal_group() {
  local p; p=$(runner_pid) || { echo "queue is not running"; return 1; }
  kill "-$1" -- "-$p"
}

run_loop() {
  echo $$ > "$STATE/runner.pid"
  while job=$(next_job) && [ -n "$job" ]; do
    echo "$job" > "$STATE/current"
    echo "=== $(date '+%F %T') start: $job" >> "$LOG"
    (cd "$DIR" && eval "$job") >> "$LOG" 2>&1
    rc=$?
    echo "=== $(date '+%F %T') exit $rc: $job" >> "$LOG"
    if [ $rc -ne 0 ]; then
      echo "failed (exit $rc): $job" > "$STATE/current"
      exit $rc
    fi
    echo "$job" >> "$DONE"
  done
  echo "queue finished $(date '+%F %T')" > "$STATE/current"
  echo "=== $(date '+%F %T') queue finished" >> "$LOG"
}

case "${1:-status}" in
  start)
    if p=$(runner_pid); then echo "already running (pid $p)"; exit 0; fi
    rm -f "$STATE/paused"
    # set -m gives the background runner its own process group, so pause/stop reach every child
    set -m
    nohup "$0" _run > /dev/null 2>&1 &
    disown
    sleep 1; echo "started (pid $(cat "$STATE/runner.pid")); log: $LOG"
    ;;
  _run) run_loop ;;
  pause)  signal_group STOP && touch "$STATE/paused" && echo "paused: $(cat "$STATE/current")" ;;
  resume) signal_group CONT && rm -f "$STATE/paused" && echo "resumed: $(cat "$STATE/current")" ;;
  stop)
    p=$(runner_pid) || { echo "queue is not running"; exit 0; }
    kill -CONT -- "-$p" 2>/dev/null; kill -TERM -- "-$p"
    sleep 3; kill -0 "$p" 2>/dev/null && kill -KILL -- "-$p"
    rm -f "$STATE/paused"
    echo "stopped: $(cat "$STATE/current") (re-runs on next start)"
    echo "=== $(date '+%F %T') stopped by runctl" >> "$LOG"
    ;;
  status)
    if p=$(runner_pid); then
      [ -f "$STATE/paused" ] && echo "PAUSED (pid $p)" || echo "RUNNING (pid $p)"
    else echo "NOT RUNNING"; fi
    echo "current: $(cat "$STATE/current" 2>/dev/null)"
    echo "remaining:"; grep -v -e '^[[:space:]]*$' -e '^[[:space:]]*#' "$Q" | while IFS= read -r j; do
      grep -qxF -- "$j" "$DONE" && echo "  [done] $j" || echo "  [ ]    $j"; done
    echo "log tail:"; tail -c 2000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -v -E 'it/s\]|s/it\]|[Ww]arn' | tail -4 | cut -c1-160
    ;;
  *) echo "usage: $0 {start|pause|resume|stop|status}"; exit 2 ;;
esac
