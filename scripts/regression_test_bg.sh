#!/usr/bin/env bash
set -euo pipefail

# Background launcher for regression tests, with a watchdog that kills all children if the run dies without cleanup.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${ROOT_DIR}/regression_test_out"
mkdir -p "${OUTPUT_ROOT}"
BG_LOG="${OUTPUT_ROOT}/background_process.log"
PIDS_FILE="${OUTPUT_ROOT}/rt_children.pids"

# Fail in the foreground if another regression test is running
if ! flock -n "${ROOT_DIR}/.regression_test.lock" true; then
  echo "ERROR: another regression test is already active (lock: ${ROOT_DIR}/.regression_test.lock)." >&2
  echo "Wait for it to finish or stop it first." >&2
  exit 1
fi

# Run the regression tests in their own session and capture any errors/output
setsid nohup bash "${ROOT_DIR}/scripts/regression_test.sh" >"${BG_LOG}" 2>&1 </dev/null &
RT_PID=$!
echo "${RT_PID}" > "${OUTPUT_ROOT}/rt.pid"

# Watchdog: once the run is gone, kill the recorded process groups that still contain one of our tools and remove the
# build containers. After a clean exit there is nothing left to do.
setsid nohup bash -c '
  rt_pid="$1"; pids_file="$2"
  while kill -0 "${rt_pid}" 2>/dev/null; do sleep "${RT_WATCHDOG_POLL:-30}"; done
  sleep 5 # on a clean death, let the run finish its own EXIT trap first
  for sig in TERM KILL; do
    if [ -f "${pids_file}" ]; then
      while IFS= read -r pg; do
        [ -n "${pg}" ] && [ "${pg}" -gt 1 ] 2>/dev/null || continue
        if pgrep -g "${pg}" -a 2>/dev/null | grep -qE "vsim|snitch_cluster|build_sim|podman|timeout|make|bender"; then
          echo "sweeping leftover process group ${pg} (${sig})"
          pkill "-${sig}" -g "${pg}" 2>/dev/null || true
        fi
      done < "${pids_file}"
    fi
    sleep 5
  done
  podman ps -a --format "{{.Names}}" 2>/dev/null | grep "^rtbuild_${rt_pid}_" | while read -r name; do
    echo "removing leftover build container ${name}"
    podman rm -f "${name}" >/dev/null 2>&1 || true
  done
  echo "watchdog done"
' rt-watchdog "${RT_PID}" "${PIDS_FILE}" >"${OUTPUT_ROOT}/watchdog.log" 2>&1 </dev/null &

echo "Regression tests started in background (PID ${RT_PID})." >&2
echo "  Log:  ${BG_LOG}" >&2

# Print the summary and build-log paths, which the detached run can only write to BG_LOG
for _ in $(seq 1 20); do
  grep -q '^Build log:' "${BG_LOG}" 2>/dev/null && break
  sleep 0.5
done
grep -E '^(Summary file|Build log):' "${BG_LOG}" >&2 || true
