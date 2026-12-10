#!/usr/bin/env bash
# Lightweight 24/7 session keeper for Qwen4-35B-A3B-OBLITERATED on Google Colab.
#
# Ensures `KEEPER_TARGET` (default: 1) Colab sessions named `<prefix>-01..` stay
# connected to your shared Qwen4 Router. Any runtime reclaimed by Colab or unassigned
# by TTL/unhealthy watchdogs is replaced on the next pass without touching LongCat sessions.
#
# Usage:
#   qwen_keeper.sh <prefix> <router-url> [target-count]
#
# Env:
#   COLAB_ACCOUNT            Optional account id (required only if egress registry is configured)
#   KEEPER_INTERVAL          Poll interval seconds (default: 600)
#   KEEPER_GPUS              "<primary> <comma-fallbacks>" (default: "A100 H100,G4,L4")
#   KEEPER_STEP              Max new starts per pass (default: 2)
#   LOG_DIR                  Directory for per-session logs (default: /tmp/qwen4-colab-logs)
set -uo pipefail

PREFIX="${1:?prefix required (e.g. qwen4)}"
ROUTER="${2:?router-url required (e.g. https://qwen.example.com)}"
TARGET="${3:-1}"
STEP="${KEEPER_STEP:-2}"
INTERVAL="${KEEPER_INTERVAL:-600}"
GPUS="${KEEPER_GPUS:-"A100 H100,G4,L4"}"
LOG_DIR="${LOG_DIR:-/tmp/qwen4-colab-logs}"

D="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "${LOG_DIR}"
read -r FIRST_GPU FALLBACK_GPUS <<<"${GPUS}"

log() { printf '%s qwen-keeper[%s] %s\n' "$(date -u +%FT%TZ)" "${PREFIX}" "$*"; }

listed_sessions() {
  timeout 120 python3 "${D}/scripts/colab/qwen_colab_fleet.py" fleet-health --prefix "${PREFIX}-" 2>/dev/null |
    python3 -c 'import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(1)
for s in d.get("sessions") or []:
    print(s.get("session", ""))'
}

while true; do
  if names=$(listed_sessions); then
    active_count=$(grep -c . <<<"${names}" || true)
    log "runtimes listed=${active_count} target=${TARGET}"
    started=0
    for i in $(seq 1 "${TARGET}"); do
      s="${PREFIX}-$(printf '%02d' "${i}")"
      if grep -qx "${s}" <<<"${names}"; then continue; fi
      if pgrep -f "qwen_colab_fleet.py start -s ${s} " >/dev/null 2>&1; then continue; fi
      if (( started >= STEP )); then break; fi
      log "session ${s} missing: starting (${FIRST_GPU}, fallback ${FALLBACK_GPUS})"
      nohup "${D}/scripts/colab/start_qwen_session.sh" "${s}" "${ROUTER}" "${FIRST_GPU}" "${FALLBACK_GPUS}" >>"${LOG_DIR}/${s}.log" 2>&1 &
      started=$((started + 1))
    done
  else
    log "could not list Colab sessions; retrying next pass"
  fi
  sleep "${INTERVAL}"
done
