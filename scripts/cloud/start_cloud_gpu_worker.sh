#!/usr/bin/env bash
# 1-Command Dedicated Cloud / Bare-Metal Linux GPU Worker Launcher for OBLITERATUS/Qwen4-35B-A3B-OBLITERATED
# Works on Runpod Pods, Vast.ai, Lambda, Hetzner GPU, or local Linux CUDA hosts (24GB-96GB VRAM).
# Connects outbound over an authenticated Reverse WebSocket Tunnel (zero open inbound ports required).
#
# Required env vars:
#   QWEN_ROUTER_URL   e.g. https://your-router.example.com
#   QWEN_WORKER_KEY   Shared HMAC worker secret configured on router.py
#
# Optional env vars:
#   QWEN_NODE_ID          Unique node id (default: cloud-<hostname>-<rand>)
#   QWEN_WORKER_PROVIDER  dedicated | runpod | cloud | vast | bare_metal (default: dedicated)
#   QWEN_ENGINE           auto | llama_cpp | vllm (default: auto)
#   QWEN_QUANT            auto | Q8_0 | Q4_K_M | BF16 (default: auto)
#   QWEN_MODEL_DIR        Persistent volume path for cached weights (default: /workspace/models)
#   IDLE_UNASSIGN_SECONDS Auto-exit idle seconds (default: 0 = stay online 24/7)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -z "${QWEN_ROUTER_URL:-}" ]]; then
  echo "ERROR: QWEN_ROUTER_URL is required (e.g. https://your-router.example.com)" >&2
  exit 1
fi
if [[ -z "${QWEN_WORKER_KEY:-}" ]]; then
  echo "ERROR: QWEN_WORKER_KEY is required (must match router.py QWEN_WORKER_KEY)" >&2
  exit 1
fi

export QWEN_WORKER_PROVIDER="${QWEN_WORKER_PROVIDER:-dedicated}"
export QWEN_NODE_ID="${QWEN_NODE_ID:-cloud-$(hostname -s 2>/dev/null || echo gpu)-$(tr -dc 'a-f0-9' </dev/urandom | head -c 6)}"
export QWEN_ENGINE="${QWEN_ENGINE:-auto}"
export QWEN_QUANT="${QWEN_QUANT:-auto}"
export QWEN_MODEL_DIR="${QWEN_MODEL_DIR:-/workspace/models}"
export LOCAL_MODELS_DIR="${QWEN_MODEL_DIR}"
export QWEN_API_KEY="${QWEN_API_KEY:-qwen4_cloud_$(tr -dc 'a-zA-Z0-9' </dev/urandom | head -c 24)}"
export ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-1}"
export QWEN_TUNNEL_MODE="${QWEN_TUNNEL_MODE:-reverse_ws}"
export IDLE_UNASSIGN_SECONDS="${IDLE_UNASSIGN_SECONDS:-0}"
export MAX_SESSION_TTL_SECONDS="${MAX_SESSION_TTL_SECONDS:-0}"
export UNHEALTHY_UNASSIGN_SECONDS="${UNHEALTHY_UNASSIGN_SECONDS:-0}"

mkdir -p "${QWEN_MODEL_DIR}"
echo "[cloud-worker] Starting Qwen4-35B-A3B-OBLITERATED dedicated worker '${QWEN_NODE_ID}' (provider=${QWEN_WORKER_PROVIDER})"
echo "[cloud-worker] Connecting outbound via Reverse WS Tunnel to ${QWEN_ROUTER_URL} (mode=${QWEN_TUNNEL_MODE})"
echo "[cloud-worker] Model cache dir: ${QWEN_MODEL_DIR}"

exec bash "${REPO_ROOT}/scripts/colab/bootstrap_colab_qwen4_35b.sh" \
  --direct-nvme \
  --model-dir "${QWEN_MODEL_DIR}" \
  --engine "${QWEN_ENGINE}" \
  --quant "${QWEN_QUANT}" \
  --router-url "${QWEN_ROUTER_URL}" \
  --idle-unassign-seconds "${IDLE_UNASSIGN_SECONDS}" \
  --max-session-ttl-seconds "${MAX_SESSION_TTL_SECONDS}" \
  --unhealthy-unassign-seconds "${UNHEALTHY_UNASSIGN_SECONDS}"
