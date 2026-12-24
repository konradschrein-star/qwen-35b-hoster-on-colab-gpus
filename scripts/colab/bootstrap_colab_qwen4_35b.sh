#!/usr/bin/env bash
# ==============================================================================
# Qwen4-35B-A3B-OBLITERATED — Turnkey Google Colab GPU Bootstrapper
# ==============================================================================
# Idempotent setup + selective weight staging + llama-server / vLLM launch +
# Cloudflare HTTPS tunnel + optional Router registration + CU anti-burn bridge
# for Google Colab runtimes (G4 Blackwell 96GB, H100 80GB, A100 80GB/40GB, L4 24GB).
#
# Key guarantees:
#   1. NEVER downloads both BF16 safetensors (112 GB) and GGUFs (95 GB) together;
#      stages ONLY the exact artifact matching the GPU tier & selected engine.
#   2. Preserves Colab's preinstalled CUDA-matched `torch` & `numpy` (uses prebuilt
#      official `ggml-org/llama.cpp` CUDA binaries for `llama_cpp`, or an isolated
#      `uv` venv `/opt/qwen4-vllm-venv` for `vllm` nightly).
#   3. Never exposes an unauthenticated public tunnel: auto-generates a strong
#      `QWEN_API_KEY` (mode 0600) if none is set, and passes it via env var
#      (`LLAMA_API_KEY` / `VLLM_API_KEY`) so secrets never appear in `ps aux`.
#   4. Automatic OOM step-down fallback on `llama-server` startup plus 3-layer CU
#      anti-burn guardrails via `qwen_bridge.py`.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKER_DIR="${WORKER_DIR:-${REPO_ROOT}/services/qwen-colab-worker}"

QWEN_MODEL_ID="${QWEN_MODEL_ID:-OBLITERATUS/Qwen4-35B-A3B-OBLITERATED}"
QWEN_ENGINE="${QWEN_ENGINE:-auto}"
QWEN_QUANT="${QWEN_QUANT:-auto}"
QWEN_ENABLE_MTP="${QWEN_ENABLE_MTP:-}"

DRIVE_MODELS_DIR="${DRIVE_MODELS_DIR:-/content/drive/MyDrive/qwen4-35b-obliterated/models}"
LOCAL_MODELS_DIR="${LOCAL_MODELS_DIR:-/content/models}"
LLAMA_INSTALL_DIR="${LLAMA_INSTALL_DIR:-/opt/llama-cpp}"
VLLM_VENV_DIR="${VLLM_VENV_DIR:-/opt/qwen4-vllm-venv}"

ENGINE_HOST="${HOST:-127.0.0.1}"
ENGINE_PORT="${PORT:-8000}"

SETUP_ONLY=0
SKIP_WEIGHTS=0
DIRECT_NVME=0
ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-1}"
ROUTER_URL="${QWEN_ROUTER_URL:-}"
CLOUDFLARE_TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"
PUBLIC_URL="${QWEN_PUBLIC_URL:-}"
IDLE_UNASSIGN_SECONDS="${IDLE_UNASSIGN_SECONDS:-900}"
MAX_SESSION_TTL_SECONDS="${MAX_SESSION_TTL_SECONDS:-14400}"
UNHEALTHY_UNASSIGN_SECONDS="${UNHEALTHY_UNASSIGN_SECONDS:-600}"
ALLOW_T4_EXPERIMENTAL="${ALLOW_T4_EXPERIMENTAL:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup-only)
      SETUP_ONLY=1
      shift
      ;;
    --skip-weights)
      SKIP_WEIGHTS=1
      shift
      ;;
    --direct-nvme)
      DIRECT_NVME=1
      shift
      ;;
    --engine)
      QWEN_ENGINE="$2"
      shift 2
      ;;
    --engine=*)
      QWEN_ENGINE="${1#*=}"
      shift
      ;;
    --quant)
      QWEN_QUANT="$2"
      shift 2
      ;;
    --quant=*)
      QWEN_QUANT="${1#*=}"
      shift
      ;;
    --model-id)
      QWEN_MODEL_ID="$2"
      shift 2
      ;;
    --model-id=*)
      QWEN_MODEL_ID="${1#*=}"
      shift
      ;;
    --model-dir)
      LOCAL_MODELS_DIR="$2"
      shift 2
      ;;
    --model-dir=*)
      LOCAL_MODELS_DIR="${1#*=}"
      shift
      ;;
    --router-url)
      ROUTER_URL="$2"
      shift 2
      ;;
    --router-url=*)
      ROUTER_URL="${1#*=}"
      shift
      ;;
    --no-cloudflared)
      ENABLE_CLOUDFLARED=0
      shift
      ;;
    --enable-cloudflared)
      ENABLE_CLOUDFLARED=1
      shift
      ;;
    --cloudflared-token)
      CLOUDFLARE_TUNNEL_TOKEN="$2"
      shift 2
      ;;
    --cloudflared-token=*)
      CLOUDFLARE_TUNNEL_TOKEN="${1#*=}"
      shift
      ;;
    --public-url)
      PUBLIC_URL="$2"
      shift 2
      ;;
    --public-url=*)
      PUBLIC_URL="${1#*=}"
      shift
      ;;
    --idle-unassign-seconds)
      IDLE_UNASSIGN_SECONDS="$2"
      shift 2
      ;;
    --idle-unassign-seconds=*)
      IDLE_UNASSIGN_SECONDS="${1#*=}"
      shift
      ;;
    --max-session-ttl-seconds)
      MAX_SESSION_TTL_SECONDS="$2"
      shift 2
      ;;
    --max-session-ttl-seconds=*)
      MAX_SESSION_TTL_SECONDS="${1#*=}"
      shift
      ;;
    --unhealthy-unassign-seconds)
      UNHEALTHY_UNASSIGN_SECONDS="$2"
      shift 2
      ;;
    --unhealthy-unassign-seconds=*)
      UNHEALTHY_UNASSIGN_SECONDS="${1#*=}"
      shift
      ;;
    --allow-t4-experimental)
      ALLOW_T4_EXPERIMENTAL=1
      shift
      ;;
    *)
      echo "[qwen4-bootstrap] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export ALLOW_T4_EXPERIMENTAL QWEN_ENGINE QWEN_QUANT QWEN_MODEL_ID
export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

log() {
  printf '[qwen4-colab %s] %s\n' "$(date -u +%H:%M:%S)" "$*"
}

# ------------------------------------------------------------------------------
# 1. GPU Verification & Profile Selection
# ------------------------------------------------------------------------------
log "Checking NVIDIA GPU availability..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  log "ERROR: nvidia-smi not found. Switch Google Colab runtime to G4, H100, A100, or L4 GPU."
  exit 2
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

PROFILE_ARGS=(--detect-gpu --json --engine "${QWEN_ENGINE}" --quant "${QWEN_QUANT}")
if [[ "${ALLOW_T4_EXPERIMENTAL}" == "1" ]]; then
  PROFILE_ARGS+=(--allow-t4-experimental)
fi

PROFILE_JSON="$(python3 "${WORKER_DIR}/qwen_weights.py" "${PROFILE_ARGS[@]}" || true)"
if [[ -z "${PROFILE_JSON}" ]]; then
  log "ERROR: Failed to evaluate GPU profile via qwen_weights.py."
  exit 2
fi
echo "${PROFILE_JSON}"

GPU_SUPPORTED="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("1" if d.get("supported") else "0")' "${PROFILE_JSON}")"
if [[ "${GPU_SUPPORTED}" != "1" ]]; then
  GPU_REASON="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("reason","Unsupported GPU"))' "${PROFILE_JSON}")"
  log "ERROR: ${GPU_REASON}"
  exit 2
fi

ACTIVE_ENGINE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["engine"])' "${PROFILE_JSON}")"
ACTIVE_QUANT="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["quant"])' "${PROFILE_JSON}")"
TIER_ID="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["tier_id"])' "${PROFILE_JSON}")"
CTX_SIZE="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["llama_cpp"]["ctx_size"])' "${PROFILE_JSON}")"
PARALLEL_SLOTS="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["llama_cpp"]["parallel"])' "${PROFILE_JSON}")"

log "Selected engine=${ACTIVE_ENGINE} quant=${ACTIVE_QUANT} tier=${TIER_ID} ctx=${CTX_SIZE} parallel=${PARALLEL_SLOTS}"

# ------------------------------------------------------------------------------
# 2. Minimal System Utilities & Fast HF Download Client (Preserving Colab Torch)
# ------------------------------------------------------------------------------
NEED_APT=0
for cmd_check in curl tar git; do
  if ! command -v "${cmd_check}" >/dev/null 2>&1; then
    NEED_APT=1
  fi
done
if [[ "${NEED_APT}" == "1" ]]; then
  log "Installing minimal system utilities (curl, tar, git, ca-certificates)..."
  if [[ "$(id -u)" == "0" ]]; then
    apt-get update -qq
    apt-get install -y --no-install-recommends curl tar git ca-certificates
  else
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends curl tar git ca-certificates
  fi
fi

if ! python3 -c "import huggingface_hub, websockets, httpx" >/dev/null 2>&1; then
  log "Installing huggingface_hub, websockets, and httpx..."
  python3 -m pip install -q --upgrade "huggingface_hub>=0.25.0" "websockets>=12.0" "httpx>=0.27.0"
fi

# ------------------------------------------------------------------------------
# 3. Provision Selected Inference Engine (Prebuilt llama.cpp CUDA OR vLLM Nightly)
# ------------------------------------------------------------------------------
ENGINE_BIN=""

install_llama_cpp() {
  local server_bin="${LLAMA_INSTALL_DIR}/llama-server"
  if [[ -x "${server_bin}" ]]; then
    if LD_LIBRARY_PATH="${LLAMA_INSTALL_DIR}:${LD_LIBRARY_PATH:-}" "${server_bin}" --version >/dev/null 2>&1; then
      log "Verified cached llama-server at ${server_bin}."
      ENGINE_BIN="${server_bin}"
      return 0
    fi
  fi

  mkdir -p "${LLAMA_INSTALL_DIR}"
  log "Probing ggml-org/llama.cpp GitHub Releases for prebuilt Ubuntu CUDA binary..."
  local urls_json
  urls_json="$(python3 - <<'PY' || true
import json, re, subprocess, sys, urllib.request

driver_cuda = 12.8
try:
    out = subprocess.check_output(["nvidia-smi"], text=True, timeout=10)
    m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out)
    if m:
        driver_cuda = float(m.group(1))
except Exception:
    pass

req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
    headers={"Accept": "application/vnd.github+json", "User-Agent": "qwen4-colab-bootstrap"},
)
releases = []
try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
except Exception:
    releases = []

# Prefer cuda-13.5 only if driver supports >= 13.5; otherwise prefer cuda-12.8.
cuda_prefs = ["cuda-13.5", "cuda-12.8"] if driver_cuda >= 13.5 else ["cuda-12.8"]
for rel in releases:
    assets = rel.get("assets") or []
    by_name = {a.get("name", ""): a.get("browser_download_url", "") for a in assets}
    for pref in cuda_prefs:
        llama_asset = next((n for n in by_name if n.startswith("llama-") and f"ubuntu-{pref}-x64.tar.gz" in n), None)
        cudart_asset = next((n for n in by_name if n.startswith("cudart-llama-") and f"ubuntu-{pref}-x64.tar.gz" in n), None)
        if llama_asset:
            print(json.dumps({
                "tag": rel.get("tag_name"),
                "driver_cuda": driver_cuda,
                "cuda_flavor": pref,
                "llama_url": by_name[llama_asset],
                "cudart_url": by_name.get(cudart_asset, "") if cudart_asset else "",
            }))
            sys.exit(0)

# Fallback when api.github.com rate-limits shared Colab IPs (HTTP 403):
# resolve /releases/latest redirect + /releases/expanded_assets/<tag> on github.com HTML.
fallback_tags = []
try:
    latest_req = urllib.request.Request(
        "https://github.com/ggml-org/llama.cpp/releases/latest",
        headers={"User-Agent": "qwen4-colab-bootstrap"},
    )
    with urllib.request.urlopen(latest_req, timeout=15) as r:
        final_url = r.geturl()
    m_tag = re.search(r"/releases/tag/([^/?#]+)", final_url)
    if m_tag:
        fallback_tags.append(m_tag.group(1))
except Exception:
    pass
if "b13678" not in fallback_tags:
    fallback_tags.append("b13678")

for tag in fallback_tags:
    try:
        exp_req = urllib.request.Request(
            f"https://github.com/ggml-org/llama.cpp/releases/expanded_assets/{tag}",
            headers={"User-Agent": "qwen4-colab-bootstrap"},
        )
        with urllib.request.urlopen(exp_req, timeout=20) as r:
            html = r.read().decode("utf-8", errors="ignore")
        hrefs = re.findall(r'href="(/ggml-org/llama\.cpp/releases/download/[^"]+\.tar\.gz)"', html)
        by_name = {h.rsplit("/", 1)[-1]: f"https://github.com{h}" for h in hrefs}
        for pref in cuda_prefs:
            llama_asset = next((n for n in by_name if n.startswith("llama-") and f"ubuntu-{pref}-x64.tar.gz" in n), None)
            cudart_asset = next((n for n in by_name if n.startswith("cudart-llama-") and f"ubuntu-{pref}-x64.tar.gz" in n), None)
            if llama_asset:
                print(json.dumps({
                    "tag": tag,
                    "driver_cuda": driver_cuda,
                    "cuda_flavor": pref,
                    "llama_url": by_name[llama_asset],
                    "cudart_url": by_name.get(cudart_asset, "") if cudart_asset else "",
                }))
                sys.exit(0)
    except Exception:
        continue

print(json.dumps({"error": "No matching Ubuntu CUDA binary release found"}))
PY
)"
  local llama_url cudart_url tag
  llama_url="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("llama_url",""))' "${urls_json}")"
  cudart_url="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("cudart_url",""))' "${urls_json}")"
  tag="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("tag",""))' "${urls_json}")"

  if [[ -n "${llama_url}" ]]; then
    log "Downloading prebuilt llama.cpp ${tag} -> ${LLAMA_INSTALL_DIR}..."
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    if curl -fsSL --retry 3 "${llama_url}" -o "${tmp_dir}/llama.tar.gz"; then
      tar -xzf "${tmp_dir}/llama.tar.gz" -C "${tmp_dir}"
      if [[ -n "${cudart_url}" ]]; then
        curl -fsSL --retry 3 "${cudart_url}" -o "${tmp_dir}/cudart.tar.gz" && tar -xzf "${tmp_dir}/cudart.tar.gz" -C "${tmp_dir}" || true
      fi
      find "${tmp_dir}" \( -type f -o -type l \) \( -name "llama-server" -o -name "llama-cli" -o -name "*.so" -o -name "*.so.*" \) -exec cp -a {} "${LLAMA_INSTALL_DIR}/" \;
      ldconfig -n "${LLAMA_INSTALL_DIR}" 2>/dev/null || true
      chmod +x "${LLAMA_INSTALL_DIR}/llama-server" 2>/dev/null || true
    fi
    rm -rf "${tmp_dir}"

    if [[ -x "${server_bin}" ]] && LD_LIBRARY_PATH="${LLAMA_INSTALL_DIR}:${LD_LIBRARY_PATH:-}" "${server_bin}" --version >/dev/null 2>&1; then
      log "Prebuilt llama-server (${tag}) verified and ready!"
      ENGINE_BIN="${server_bin}"
      return 0
    fi
    log "WARN: Prebuilt llama-server binary failed compatibility check; falling back to local CUDA build..."
  fi

  # Fallback: compile llama-server with CUDA support from latest ggml-org/llama.cpp master
  log "Building llama-server from source (ggml-org/llama.cpp, GGML_CUDA=ON)..."
  if [[ "$(id -u)" == "0" ]]; then
    apt-get update -qq && apt-get install -y --no-install-recommends build-essential cmake ninja-build libcurl4-openssl-dev
  else
    sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends build-essential cmake ninja-build libcurl4-openssl-dev
  fi
  local src_dir="/tmp/llama-cpp-src"
  rm -rf "${src_dir}"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${src_dir}"
  cmake -S "${src_dir}" -B "${src_dir}/build" -G Ninja \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build "${src_dir}/build" --target llama-server -j "$(nproc)"
  cp -a "${src_dir}/build/bin/llama-server" "${LLAMA_INSTALL_DIR}/llama-server"
  find "${src_dir}/build/bin" \( -type f -o -type l \) -name "*.so*" -exec cp -a {} "${LLAMA_INSTALL_DIR}/" \; 2>/dev/null || true
  ldconfig -n "${LLAMA_INSTALL_DIR}" 2>/dev/null || true
  rm -rf "${src_dir}"
  chmod +x "${server_bin}"
  ENGINE_BIN="${server_bin}"
}

install_vllm_nightly() {
  local vllm_bin="${VLLM_VENV_DIR}/bin/vllm"
  if [[ -x "${vllm_bin}" ]]; then
    log "Verified cached vLLM nightly venv at ${VLLM_VENV_DIR}."
    ENGINE_BIN="${vllm_bin}"
    return 0
  fi

  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv for fast isolated vLLM nightly provisioning..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
  fi

  log "Creating isolated vLLM nightly venv at ${VLLM_VENV_DIR} (leaves Colab system torch untouched)..."
  uv venv "${VLLM_VENV_DIR}" --python python3
  uv pip install --python "${VLLM_VENV_DIR}/bin/python" -U vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly

  if [[ -x "${VLLM_VENV_DIR}/bin/flashinfer" ]]; then
    log "Preloading FlashInfer prebuilt kernels (optional speedup)..."
    "${VLLM_VENV_DIR}/bin/flashinfer" download-kernels || true
  fi
  ENGINE_BIN="${vllm_bin}"
}

if [[ "${ACTIVE_ENGINE}" == "vllm" ]]; then
  install_vllm_nightly
else
  install_llama_cpp
fi

# ------------------------------------------------------------------------------
# 4. Selective Weight Staging (Direct NVMe or Drive Cache -> NVMe)
# ------------------------------------------------------------------------------
MODEL_PATH="${QWEN_MODEL_PATH:-}"
if [[ "${SKIP_WEIGHTS}" != "1" && "${SETUP_ONLY}" != "1" ]]; then
  STAGE_ARGS=(
    --engine "${ACTIVE_ENGINE}"
    --quant "${ACTIVE_QUANT}"
    --repo-id "${QWEN_MODEL_ID}"
    --local-root "${LOCAL_MODELS_DIR}"
    --json
  )
  if [[ "${DIRECT_NVME}" == "1" ]]; then
    STAGE_ARGS+=(--direct-nvme)
  elif [[ -d "/content/drive/MyDrive" ]]; then
    STAGE_ARGS+=(--drive-root "${DRIVE_MODELS_DIR}")
  else
    STAGE_ARGS+=(--direct-nvme)
  fi
  if [[ "${ALLOW_T4_EXPERIMENTAL}" == "1" ]]; then
    STAGE_ARGS+=(--allow-t4-experimental)
  fi
  log "Staging ONLY required weights (${ACTIVE_ENGINE} / ${ACTIVE_QUANT}) via qwen_weights.py..."
  STAGE_JSON="$(python3 "${WORKER_DIR}/qwen_weights.py" "${STAGE_ARGS[@]}")"
  echo "${STAGE_JSON}"
  MODEL_PATH="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["model_path"])' "${STAGE_JSON}")"
  log "Active MODEL_PATH=${MODEL_PATH}"
fi

# ------------------------------------------------------------------------------
# 5. API Key Hygiene (Auto-Generate Strong Secret If Unset)
# ------------------------------------------------------------------------------
if [[ -z "${QWEN_API_KEY:-}" ]]; then
  if [[ -f "/tmp/qwen_api_key.txt" && -s "/tmp/qwen_api_key.txt" ]]; then
    QWEN_API_KEY="$(cat /tmp/qwen_api_key.txt)"
  else
    QWEN_API_KEY="qwen4_$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
    umask 077
    printf '%s' "${QWEN_API_KEY}" > /tmp/qwen_api_key.txt
    chmod 600 /tmp/qwen_api_key.txt
    log "Generated strong random QWEN_API_KEY (saved to /tmp/qwen_api_key.txt, mode 0600)."
  fi
fi

ENV_EXPORT_FILE="/tmp/qwen4_worker_colab.env"
umask 077
cat > "${ENV_EXPORT_FILE}" <<EOF
export QWEN_MODEL_ID="${QWEN_MODEL_ID}"
export QWEN_MODEL_PATH="${MODEL_PATH}"
export QWEN_ENGINE_ACTIVE="${ACTIVE_ENGINE}"
export QWEN_QUANT_ACTIVE="${ACTIVE_QUANT}"
export QWEN_TIER_ID="${TIER_ID}"
export QWEN_CTX_SIZE="${CTX_SIZE}"
export QWEN_PARALLEL="${PARALLEL_SLOTS}"
export QWEN_ENGINE_BIN="${ENGINE_BIN}"
export LLAMA_INSTALL_DIR="${LLAMA_INSTALL_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
EOF
chmod 600 "${ENV_EXPORT_FILE}"

if [[ "${SETUP_ONLY}" == "1" ]]; then
  log "Setup complete (--setup-only). Environment metadata written to ${ENV_EXPORT_FILE}."
  exit 0
fi

# ------------------------------------------------------------------------------
# 6. Launch Inference Engine (with Automatic OOM Step-Down on llama-server)
# ------------------------------------------------------------------------------
export QWEN_API_KEY
export LLAMA_API_KEY="${QWEN_API_KEY}"
export VLLM_API_KEY="${QWEN_API_KEY}"
export QWEN_ENGINE_ACTIVE="${ACTIVE_ENGINE}"
export QWEN_QUANT_ACTIVE="${ACTIVE_QUANT}"
export QWEN_TIER_ID="${TIER_ID}"
export QWEN_CTX_SIZE="${CTX_SIZE}"
export QWEN_PARALLEL="${PARALLEL_SLOTS}"

ENGINE_LOG="/tmp/qwen_engine.log"

start_engine() {
  local step_down="${1:-0}"
  local cmd_args=(
    --build-cmd
    --engine "${ACTIVE_ENGINE}"
    --quant "${ACTIVE_QUANT}"
    --repo-id "${QWEN_MODEL_ID}"
    --engine-bin "${ENGINE_BIN}"
    --model-path "${MODEL_PATH}"
    --host "${ENGINE_HOST}"
    --port "${ENGINE_PORT}"
  )
  if [[ "${ALLOW_T4_EXPERIMENTAL}" == "1" ]]; then
    cmd_args+=(--allow-t4-experimental)
  fi
  if [[ "${step_down}" == "1" ]]; then
    cmd_args+=(--step-down)
  fi

  local argv_json
  argv_json="$(python3 "${WORKER_DIR}/qwen_weights.py" "${cmd_args[@]}")"
  log "Launching ${ACTIVE_ENGINE} (step_down=${step_down}, log=${ENGINE_LOG})..."

  if [[ "${ACTIVE_ENGINE}" == "vllm" ]]; then
    export VLLM_USE_RUST_FRONTEND=1
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
  else
    export LD_LIBRARY_PATH="${LLAMA_INSTALL_DIR}:${LD_LIBRARY_PATH:-}"
  fi

  python3 - "${argv_json}" "${ENGINE_LOG}" <<'PY' &
import json, subprocess, sys
argv = json.loads(sys.argv[1])
log_path = sys.argv[2]
with open(log_path, "ab") as lf:
    proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
    raise SystemExit(proc.wait())
PY
  ENGINE_PID=$!
}

start_engine 0

cleanup() {
  if [[ -n "${ENGINE_PID:-}" ]] && kill -0 "${ENGINE_PID}" >/dev/null 2>&1; then
    log "Stopping local ${ACTIVE_ENGINE} process (pid=${ENGINE_PID})..."
    kill "${ENGINE_PID}" >/dev/null 2>&1 || true
    wait "${ENGINE_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Quick 20s startup sanity check for llama-server OOM -> auto step-down retry once
if [[ "${ACTIVE_ENGINE}" == "llama_cpp" ]]; then
  for _ in 1 2 3 4; do
    sleep 5
    if ! kill -0 "${ENGINE_PID}" >/dev/null 2>&1; then
      if grep -qiE "out of memory|cudaMalloc failed|failed to allocate" "${ENGINE_LOG}" 2>/dev/null; then
        log "WARN: llama-server exited with CUDA OOM; retrying automatically with stepped-down ncmoe/ctx..."
        start_engine 1
      fi
      break
    fi
  done
fi

# ------------------------------------------------------------------------------
# 7. Launch Tunnel + Router Registration + CU Anti-Burn Bridge
# ------------------------------------------------------------------------------
BRIDGE_ARGS=(
  --engine-url "http://${ENGINE_HOST}:${ENGINE_PORT}"
  --engine-type "${ACTIVE_ENGINE}"
  --quant "${ACTIVE_QUANT}"
  --model-id "${QWEN_MODEL_ID}"
  --tier-id "${TIER_ID}"
  --ctx-size "${CTX_SIZE}"
  --max-concurrency "${PARALLEL_SLOTS}"
  --idle-unassign-seconds "${IDLE_UNASSIGN_SECONDS}"
  --max-session-ttl-seconds "${MAX_SESSION_TTL_SECONDS}"
  --unhealthy-unassign-seconds "${UNHEALTHY_UNASSIGN_SECONDS}"
)
if [[ -n "${ROUTER_URL}" ]]; then
  BRIDGE_ARGS+=(--router-url "${ROUTER_URL}")
fi
if [[ "${ENABLE_CLOUDFLARED}" != "1" ]]; then
  BRIDGE_ARGS+=(--no-cloudflared)
fi
if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN}" ]]; then
  BRIDGE_ARGS+=(--cloudflared-token "${CLOUDFLARE_TUNNEL_TOKEN}")
fi
if [[ -n "${PUBLIC_URL}" ]]; then
  BRIDGE_ARGS+=(--public-url "${PUBLIC_URL}")
fi

log "Launching qwen_bridge.py ${BRIDGE_ARGS[*]}..."
python3 "${WORKER_DIR}/qwen_bridge.py" "${BRIDGE_ARGS[@]}"
