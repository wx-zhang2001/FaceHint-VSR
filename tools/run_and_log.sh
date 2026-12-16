#!/usr/bin/env bash
# Run a command and keep its console output next to the run's RUNLOG.md.
#
#   tools/run_and_log.sh <run-name> <command ...>
#
# - full console     -> logs/<run-name>.log                (gitignored, can be large)
# - last 300 lines   -> runlogs/<run-name>/console_tail.log (refreshed every 60 s, pushed with runlogs)
# - exit status      -> runlogs/<run-name>/exit.json
# - SYNC_EVERY=<minutes> also pushes runlogs/ in the background while the command runs
#   (tools/sync_runlogs.sh; needs a configured git remote, see runlogs/README.md)
set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <run-name> <command ...>" >&2
    exit 2
fi
name="$1"; shift
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runlogs="${RUNLOG_DIR:-$repo/runlogs}"
mkdir -p "$repo/logs" "$runlogs/$name"
log="$repo/logs/$name.log"
tail_file="$runlogs/$name/console_tail.log"

{
    echo "# $(date '+%F %T') host=$(hostname) git=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "# cmd: $*"
} >>"$log"

refresh_tail() { tail -n 300 "$log" >"$tail_file.tmp" 2>/dev/null && mv "$tail_file.tmp" "$tail_file"; }

( while sleep 60; do refresh_tail; done ) &
tail_pid=$!
disown "$tail_pid"
sync_pid=""
if [[ -n "${SYNC_EVERY:-}" ]]; then
    "$repo/tools/sync_runlogs.sh" --loop "$SYNC_EVERY" >>"$repo/logs/sync.log" 2>&1 &
    sync_pid=$!
    disown "$sync_pid"
fi

start=$(date +%s)
"$@" 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}
end=$(date +%s)

kill "$tail_pid" 2>/dev/null
refresh_tail
printf '{"run": "%s", "exit_code": %d, "seconds": %d, "finished": "%s", "host": "%s"}\n' \
    "$name" "$status" "$((end - start))" "$(date '+%F %T')" "$(hostname)" >"$runlogs/$name/exit.json"
if [[ -n "$sync_pid" ]]; then
    kill "$sync_pid" 2>/dev/null
    "$repo/tools/sync_runlogs.sh" >>"$repo/logs/sync.log" 2>&1 || true
fi
echo "[run_and_log] $name exit=$status ($(( (end - start) / 60 )) min); console: $log"
exit "$status"
