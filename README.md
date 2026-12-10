# Qwen4-35B-A3B-OBLITERATED — Google Colab GPU Hoster

Host [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (35B total / 3B active MoE, hybrid Gated DeltaNet + Qwen Sparse Attention, 20B Per-Layer N-gram Embeddings, built-in MTP, 1M context) on **Google Colab GPUs** (`G4` RTX PRO 6000 Blackwell 96 GB, `H100` 80 GB, `A100` 80 GB / 40 GB, and `L4` 24 GB) — built on the same multi-account headless `google-colab-cli` fleet, CU anti-burn guardrails, and turnkey Colab notebook architecture used for LongCat 1.6, designed to run cleanly **alongside** LongCat 1.6 without session collisions.

---

## Why This Repo Exists

`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` is **206.5 GB** in total on HuggingFace because it bundles BOTH the **111.9 GB BF16 safetensors** (including the 20B N-gram/PLE table) AND **94.6 GB of GGUF quantizations** (`Q8_0` 59.1 GB + `Q4_K_M` 35.5 GB). Downloading it naively overflows Google Colab disk (`ENOSPC`), and loading the 20B PLE table onto GPU VRAM causes instant OOM on 24–40 GB GPUs.

This hoster solves all of that automatically:

- **Selective Artifact Staging (`qwen_weights.py`)** — downloads ONLY the single required GGUF (`35.5 GB` `Q4_K_M` or `59.1 GB` `Q8_0`) or BF16 safetensors ignoring `gguf/*` (`111.9 GB`), with binary header integrity checks and optional Google Drive caching.
- **Dual Verified Inference Engines:**
  - **`llama_cpp` (Default, ~60–90s cold boot):** auto-fetches official prebuilt CUDA `llama-server` from `ggml-org/llama.cpp` releases, offloads `per_layer_token_embd=CPU` (`-ot`), configures tier-tuned MoE offload (`-ncmoe`), Q8_0 KV cache, Flash Attention, native `<think>` reasoning parsing, MTP speculative decoding (`--spec-type draft-mtp`), and the model card's recommended sampling defaults (`T=0.7, top_p=0.95, min_p=0.08, top_k=0`). Exposes **OpenAI** (`/v1/chat/completions`), **Anthropic** (`/v1/messages` for Claude Code), and a built-in Web Chat UI.
  - **`vllm` (Optional on `G4` 96 GB / `H100` 80 GB / `A100` 80 GB):** installs `vllm` nightly (`0.36.0+`) into an isolated `uv` venv (`/opt/qwen4-vllm-venv`) without touching Colab's system `torch`/`numpy`, serving full **BF16 + Multimodal Vision + MTP + NVFP4 KV cache** (`--tool-call-parser qwen4 --reasoning-parser qwen4`).
- **One Permanent Shared Endpoint for You + Your Friend (`services/qwen-router/router.py`):** pools 1..N Colab GPUs across multiple Google accounts behind ONE permanent OpenAI + Anthropic URL with zero-buffering SSE streaming, least-loaded routing, automatic failover, and multi-user API keys (`QWEN_CLIENT_API_KEY="konrad-key,friend-key"`).
- **3-Layer Compute-Unit Anti-Burn Guardrails:** auto-unassigns Colab VMs on idle (`15m`), max TTL (`4h`), unhealthy engine (`10m`), or boot failure rollback (`colab stop`).
- **Safe Coexistence with LongCat 1.6:** isolates sessions under the `qwen4-*` prefix and skips accounts with `active_assignments > 0` in the parallel GPU watchdog so Qwen4 never touches running LongCat 1.6 Colab runtimes.

---

## Supported Colab GPU Tiers

| Colab GPU | VRAM | Host RAM | Default Engine & Quant | PLE Offload | `-ncmoe` | Context | Concurrent Slots | Optional `vLLM` BF16+Vision |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **G4 Blackwell (`G4`)** | `96 GB` | `~170 GB` | `llama_cpp` `Q8_0` (`59.1 GB`) | CPU RAM | `0` | `262,144` | `4` | Supported (`NVFP4` KV + MTP) |
| **H100 (`H100`)** | `80 GB` | `~167 GB` | `llama_cpp` `Q8_0` (`59.1 GB`) | CPU RAM | `0` | `262,144` | `4` | Supported (`NVFP4` KV + MTP) |
| **A100 80GB (`A100 --high-mem`)** | `80 GB` | `~167 GB` | `llama_cpp` `Q8_0` (`59.1 GB`) | CPU RAM | `0` | `262,144` | `4` | Supported (`auto` KV + MTP) |
| **A100 40GB (`A100`)** | `40 GB` | `~83.5 GB` | `llama_cpp` `Q4_K_M` (`35.5 GB`) | CPU RAM | `0` | `131,072` | `2` | Use `llama_cpp` |
| **L4 (`L4`)** | `24 GB` | `~53 GB` | `llama_cpp` `Q4_K_M` (`35.5 GB`) | CPU RAM (lazy) | `16` (`2 GiB` cache) | `65,536` | `1` | Use `llama_cpp` |
| **T4 High-RAM (`T4`, experimental)** | `15 GB` | `~51 GB` | `llama_cpp` `Q4_K_M` (`ALLOW_T4_EXPERIMENTAL=1`) | CPU RAM (lazy) | `34` (`1 GiB` cache) | `16,384` | `1` | Unsupported |

---

## Quickstart 1 — 1-Click Google Colab Browser Notebook (Easiest for Your Friend)

1. Open [`notebooks/Qwen4_35B_OBLITERATED_Colab_Hoster.ipynb`](./notebooks/Qwen4_35B_OBLITERATED_Colab_Hoster.ipynb) in Google Colab:
   - `File -> Open notebook -> GitHub -> konradschrein-star/qwen-35b-hoster-on-colab-gpus`
2. Select **`Runtime -> Change runtime type -> G4 / H100 / A100 / L4 GPU`**.
3. *(Optional)* Add secrets in Colab's left-sidebar **Secrets** panel:
   - `HF_TOKEN` — faster HuggingFace downloads
   - `QWEN_API_KEY` — custom Bearer key (auto-generated if omitted)
   - `QWEN_ROUTER_URL` + `QWEN_WORKER_KEY` — auto-join your shared multi-GPU router pool
4. Run **Cells 1 -> 5**. Cell 5 prints your live HTTPS OpenAI base URL (`https://<id>.trycloudflare.com/v1`) and API key.

---

## Quickstart 2 — Headless `google-colab-cli` Single Session

```bash
pip install -r requirements.txt google-colab-cli
colab auth login

export QWEN_API_KEY="my-strong-secret-key"
export HF_TOKEN="hf_..."   # optional, speeds up downloads

# Start on A100 (falling back to H100 -> G4 -> L4) and wait for live HTTPS endpoint:
python3 scripts/colab/qwen_colab_fleet.py start \
  -s qwen4-01 \
  --gpu A100 --fallback-gpus H100,G4,L4 \
  --wait-ready

# Run a live chat completion smoke test on the remote Colab GPU:
python3 scripts/colab/qwen_colab_fleet.py smoke-chat -s qwen4-01

# Check live VRAM, tunnel URL, and TTL:
python3 scripts/colab/qwen_colab_fleet.py fleet-health --prefix qwen4-

# Stop immediately when done (stops Compute Unit burn):
python3 scripts/colab/qwen_colab_fleet.py stop -s qwen4-01
```

To force **vLLM BF16 + Multimodal Vision** on a `G4` (96 GB) or `H100` (80 GB):

```bash
python3 scripts/colab/qwen_colab_fleet.py start \
  -s qwen4-vllm-01 \
  --gpu G4 --fallback-gpus H100 \
  --engine vllm --quant BF16 \
  --wait-ready --ready-timeout 1800
```

---

## Quickstart 3 — Shared Multi-GPU Endpoint for You + Your Friend

Run the lightweight router once on a VPS (or either machine behind Cloudflare/Nginx):

```bash
export QWEN_WORKER_KEY="shared-worker-secret-min-16-chars"
export QWEN_CLIENT_API_KEY="konrad-api-key,friend-api-key"

python3 services/qwen-router/router.py --host 0.0.0.0 --port 8080
```

Then connect ANY number of Colab GPUs (from your headless Ultra accounts AND/OR your friend's Colab browser notebook) by passing:

```bash
export QWEN_ROUTER_URL="https://qwen.yourdomain.com"
export QWEN_WORKER_KEY="shared-worker-secret-min-16-chars"

python3 scripts/colab/qwen_colab_fleet.py start \
  -s qwen4-01 --gpu G4 --fallback-gpus H100,A100,L4 \
  --router-url "${QWEN_ROUTER_URL}" \
  --wait-ready
```

Both you and your friend point OpenAI SDK / Open WebUI / Cursor / Cline / Claude Code at **`https://qwen.yourdomain.com/v1`** — requests stream seamlessly across all healthy Colab GPUs with automatic failover.

### Client Examples

#### OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://qwen.yourdomain.com/v1",  # or https://<id>.trycloudflare.com/v1
    api_key="konrad-api-key",
)

resp = client.chat.completions.create(
    model="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    messages=[{"role": "user", "content": "Write a fast Python async rate limiter."}],
    max_tokens=8192,
    temperature=0.7,
    top_p=0.95,
    extra_body={"min_p": 0.08, "top_k": 0},
)
print(resp.choices[0].message.content)
```

#### Coding Agent Harnesses (**Pi**, **OpenCode**, & **Claude Code**)

Install all three coding agent CLIs:

```bash
npm install -g @earendil-works/pi-coding-agent opencode-ai @anthropic-ai/claude-code
```

Verify installation & configure Pi (`~/.pi/agent/models.json`) and OpenCode (`~/.config/opencode/opencode.json`) in one shot:

```bash
python3 scripts/qwen_agent.py doctor --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"
python3 scripts/qwen_agent.py setup-all --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"
```

Launch any of the 3 harnesses interactively (or headless with `--prompt "..."`, or auto-discovering a running Colab session with `--session qwen4-01`):

```bash
# 1. Pi (<1K prompt, OBLITERATUS per-thinking-level sampling, fastest with Qwen4-35B)
python3 scripts/qwen_agent.py pi --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"

# 2. OpenCode (batteries-included model-agnostic coding agent; headless via `opencode run`)
python3 scripts/qwen_agent.py opencode --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"

# 3. Claude Code (native /v1/messages + /v1/messages/count_tokens, KV-cache safe headers)
python3 scripts/qwen_agent.py claude --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"
# Optional `--bare` skips Claude.ai keychain OAuth / hooks completely:
python3 scripts/qwen_agent.py claude --bare --base-url https://qwen.yourdomain.com --api-key "$QWEN_API_KEY"
```

---

## Quickstart 4 — Sharing Your Existing LongCat 1.6 Multi-Account Ultra Fleet

If you already operate multi-account Colab Ultra profiles with pinned fixed-ISP proxies (e.g., for LongCat 1.6), point the Qwen4 CLI, Watchdog, or Auto-Scaling Supervisor directly at those directories without re-enrolling OAuth:

```bash
# Single Qwen4 session on an existing enrolled account (zero interference with LongCat sessions):
python3 scripts/colab/qwen_colab_fleet.py \
  --account your-ultra-account-id \
  --egress-file /path/to/google-account-egress.json \
  --colab-home-root /path/to/colab/accounts \
  start -s qwen4-01 --gpu G4 --fallback-gpus H100,A100,L4 \
  --router-url "${QWEN_ROUTER_URL}" --wait-ready

# Or run the parallel GPU sniping watchdog (automatically skips accounts busy with LongCat!):
python3 scripts/colab/qwen_gpu_watchdog.py \
  --mode watch-and-host \
  --tiers G4,H100,A100-80GB \
  --accounts-root /path/to/colab/accounts \
  --egress-file /path/to/google-account-egress.json \
  --router-url "${QWEN_ROUTER_URL}"

# Or run the full auto-scaling multi-account supervisor daemon:
cp configs/fleet.example.json configs/fleet.json
python3 scripts/colab/qwen_fleet_supervisor.py --simulate-soak
python3 scripts/colab/qwen_fleet_supervisor.py --config configs/fleet.json --preflight --allow-partial-preflight
python3 scripts/colab/qwen_fleet_supervisor.py --config configs/fleet.json
```

---

## Documentation & Verification

- [Architecture, VRAM/RAM/Disk Math & Engine Comparison](./docs/ARCHITECTURE.md)
- [Production Operations & CU Anti-Burn Runbook](./docs/RUNBOOK_COLAB_PRODUCTION.md)

Run the automated test suite locally:

```bash
pip install -r requirements-dev.txt
pytest -q
```
