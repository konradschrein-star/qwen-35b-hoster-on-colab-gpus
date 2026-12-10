#!/usr/bin/env bash
# Starts one Qwen4-35B-A3B-OBLITERATED Google Colab GPU runtime connected to the shared Router
# (or standalone Cloudflare Quick Tunnel if router URL is omitted).
#
# Usage:
#   start_qwen_session.sh <session> [router-url] [gpu] [fallback-gpus] [extra qwen_colab_fleet.py args...]
#
# Optional env:
#   COLAB_ACCOUNT            Google account id (when sharing multi-account homes/proxies)
#   QWEN_ENV_FILE            Env file containing QWEN_WORKER_KEY / QWEN_API_KEY / HF_TOKEN (default: .env)
#   QWEN_ENGINE              auto | llama_cpp | vllm (default: auto)
#   QWEN_QUANT               auto | Q8_0 | Q4_K_M | BF16 (default: auto)
set -euo pipefail

D="$(cd "$(dirname "$0")/../.." && pwd)"
S="${1:?session name required (e.g. qwen4-01)}"
ROUTER="${2:-${QWEN_ROUTER_URL:-}}"
GPU="${3:-A100}"
FB="${4:-H100,G4,L4}"
shift $(( $# >= 4 ? 4 : $# ))

ENV_FILE="${QWEN_ENV_FILE:-${D}/.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

ARGS=(
  start
  -s "${S}"
  --gpu "${GPU}"
  --fallback-gpus "${FB}"
  --engine "${QWEN_ENGINE:-auto}"
  --quant "${QWEN_QUANT:-auto}"
  --idle-unassign-seconds "${IDLE_UNASSIGN_SECONDS:-900}"
  --max-session-ttl-seconds "${MAX_SESSION_TTL_SECONDS:-14400}"
  --unhealthy-unassign-seconds "${UNHEALTHY_UNASSIGN_SECONDS:-600}"
  --wait-ready
  --ready-timeout "${READY_TIMEOUT:-1200}"
  --gpu-max-rounds 1
)
if [[ -n "${ROUTER}" ]]; then
  ARGS+=(--router-url "${ROUTER}")
fi

exec python3 "${D}/scripts/colab/qwen_colab_fleet.py" "${ARGS[@]}" "$@"
