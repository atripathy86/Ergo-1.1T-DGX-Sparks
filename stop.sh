#!/usr/bin/env bash
# Stop all four TP=4 Ergo containers in parallel, archiving logs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# shellcheck source=scripts/config.sh
source ./scripts/config.sh
# shellcheck source=scripts/nodes.sh
source ./scripts/nodes.sh

mkdir -p "$STATE_DIR" "$LOG_DIR"
RUN_LOG_DIR=$(readlink -f "$LOG_DIR/current" 2>/dev/null || true)
[[ -n "$RUN_LOG_DIR" && -d "$RUN_LOG_DIR" ]] || { RUN_LOG_DIR="$LOG_DIR/run-tp4-stopped-$(date -u +%Y%m%dT%H%M%SZ)-$$"; mkdir -p "$RUN_LOG_DIR"; }

stop_one() {
  local idx="$1"
  if [[ "$idx" == 0 ]]; then
    if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
      [[ "$(docker inspect -f '{{index .Config.Labels "tf.recipe"}}' "$CONTAINER_NAME")" == ergo-spark ]] \
        || fail "$CONTAINER_NAME on spark1 is not managed by ergo-spark"
      log "Stopping rank 0 on spark1..."
      docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || docker kill "$CONTAINER_NAME" >/dev/null 2>&1 || true
      docker logs --timestamps "$CONTAINER_NAME" > "$RUN_LOG_DIR/rank0.log" 2>&1 || true
      docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
  else
    local host; host=$(whost "$idx")
    if wssh_n "$idx" docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
      [[ "$(wssh_n "$idx" "docker inspect -f '{{index .Config.Labels \"tf.recipe\"}}' '$CONTAINER_NAME'" 2>/dev/null || true)" == ergo-spark ]] \
        || fail "$CONTAINER_NAME on $host is not managed by ergo-spark"
      log "Stopping rank $idx on $host..."
      wssh_n "$idx" docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || wssh_n "$idx" docker kill "$CONTAINER_NAME" >/dev/null 2>&1 || true
      wssh_n "$idx" docker logs --timestamps "$CONTAINER_NAME" > "$RUN_LOG_DIR/rank${idx}.log" 2>&1 || true
      wssh_n "$idx" docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fi
  fi
}

# Stop all four ranks in parallel
declare -a stop_pids=()
stop_one 0 &
stop_pids+=($!)
for i in $(worker_ids); do
  stop_one "$i" &
  stop_pids+=($!)
done
for p in "${stop_pids[@]}"; do
  wait "$p" || true
done

archive="$LOG_DIR/ergo-spark-tp4-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
if ls "$RUN_LOG_DIR"/rank*.log >/dev/null 2>&1; then
  tar -czf "$archive" -C "$RUN_LOG_DIR" . 2>/dev/null || true
  log "Saved logs to $archive"
fi
rm -f "$LOG_DIR/current"
# Keep newest LOG_KEEP archives
mapfile -t archives < <(ls -1t "$LOG_DIR"/ergo-spark-tp4-*.tar.gz 2>/dev/null || true)
if (( ${#archives[@]} > LOG_KEEP )); then
  for old in "${archives[@]:$LOG_KEEP}"; do rm -f "$old"; done
fi
log "All four ranks stopped."
