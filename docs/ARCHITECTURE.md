# Architecture — Hosting `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` on Google Colab GPUs

## 1. Model Memory Anatomy (`qwen4_moe` / `qwen4exp`)

`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` is built on `Qwen/Qwen4-35B-A3B`:

- **Backbone:** 35B total parameters (`256` routed experts, `8` active per token -> **3B active parameters**), `40` layers interleaving Gated DeltaNet linear attention (`3:1`) with Qwen Sparse Attention (QSA) and 4-stream Hyper-Connections.
- **Per-Layer N-gram Embeddings (PLE / Engram):** `~20B` static lookup parameters (`per_layer_token_embd.weight` in GGUF; `ple_embedding.ngram_embedding.shard_0..127` in BF16 safetensors). Retrieved in $O(1)$ per token; designed to reside in **host system RAM or mmap**, not scarce GPU VRAM.
- **Multi-Token Prediction (MTP):** `1` native speculative draft layer (`blk.40` / `num_mtp_layers: 1`, ~2B params) accelerating single-user decode speeds.
- **Vision Encoder:** 27-layer ViT (`Qwen4MoeForConditionalGeneration`) preserved 100% untouched in the BF16 safetensors checkpoint.

### Exact Upstream Artifact Sizes (`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`)

| Artifact | Size on Disk | GPU VRAM (PLE on CPU) | Host RAM Needed | Best Engine |
| :--- | :---: | :---: | :---: | :--- |
| `gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` | `35.52 GB` | `~22 GB` (`0` MoE offload) or `~16 GB` (`-ncmoe 16`) | `~14–22 GB` | `llama-server` |
| `gguf/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf` | `59.08 GB` | `~38 GB` (`0` MoE offload) | `~22 GB` | `llama-server` |
| `model-00001..00003.safetensors` (BF16) | `111.93 GB` | `~72.7 GB` | `~41 GB` + runtime headroom | `vllm` (`0.36.0+` nightly) |

> **Why selective staging is mandatory:** `snapshot_download("OBLITERATUS/Qwen4-35B-A3B-OBLITERATED")` without filters downloads **206.5 GB** (both safetensors and both GGUFs) and crashes Colab with `ENOSPC`. `qwen_weights.py` downloads strictly the single chosen GGUF file (for `llama_cpp`) or explicitly ignores `gguf/**` (for `vllm`).

---

## 2. System Topology

```
                        +-------------------------------------+
   You (Open WebUI /    |   services/qwen-router/router.py    |
   Cursor / SDK /       |   One Permanent HTTPS Endpoint      |
   Claude Code)  ------>|   /v1/chat/completions (SSE)        |
   Friend        ------>|   /v1/completions, /v1/messages     |
                        |   Least-Loaded Routing + Failover   |
                        +------------------+------------------+
                                           | HTTPS + Bearer (per-node key)
                       +-------------------+-------------------+
                       |                                       |
         +-------------v--------------+         +--------------v-------------+
         |  Colab GPU VM #1 (G4/H100) |         |  Colab GPU VM #2 (A100/L4) |
         |  cloudflared HTTPS tunnel  |         |  cloudflared HTTPS tunnel  |
         |  qwen_bridge.py (HMAC HB + |         |  qwen_bridge.py (HMAC HB + |
         |    3-layer CU watchdogs)   |         |    3-layer CU watchdogs)   |
         |  llama-server OR vllm :8000|         |  llama-server :8000        |
         +----------------------------+         +----------------------------+
                       ^                                       ^
                       +-------------------+-------------------+
                                           | google-colab-cli (per-account HOME + optional fixed-ISP proxy)
                        +------------------+------------------+
                        |  qwen_fleet_supervisor.py /         |
                        |  qwen_gpu_watchdog.py /             |
                        |  qwen_colab_fleet.py                |
                        +-------------------------------------+
```

For single-user / zero-VPS operation, omit `router.py` entirely — each Colab VM exposes its own authenticated `https://<id>.trycloudflare.com/v1` (or permanent Cloudflare Named Tunnel domain).

---

## 3. Engine Tradeoffs (`llama_cpp` vs `vllm`)

| Dimension | `llama_cpp` (`llama-server`, Default) | `vllm` (`0.36.0+` nightly) |
| :--- | :--- | :--- |
| **Cold Boot Time on Colab** | **~60–90 seconds** (prebuilt CUDA tarball + 35–59 GB GGUF) | ~4–8 minutes (uv venv + FlashInfer kernels + 112 GB BF16) |
| **Supported Colab GPUs** | **All** (`G4`, `H100`, `A100-80GB`, `A100-40GB`, `L4`, experimental `T4`) | `>= 75 GB` VRAM only (`G4` 96 GB, `H100` 80 GB, `A100` 80 GB) |
| **Multimodal Vision Input** | Text-only (GGUF has no companion `mmproj` file in upstream repo) | **Full native Vision + Text** (`Qwen4MoeForConditionalGeneration`) |
| **APIs Exposed** | OpenAI `/v1/*`, Anthropic `/v1/messages`, Built-in Web UI, Prometheus `/metrics` | OpenAI `/v1/*`, Prometheus `/metrics` |
| **Native MTP Speculative Decoding** | `--spec-type draft-mtp` | `--speculative-config '{"method":"mtp","num_speculative_tokens":3,...}'` |
| **Native KV Cache Compression** | `--cache-type-k q8_0 --cache-type-v q8_0` | `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` (Hopper/Blackwell) |

---

## 4. Safe Coexistence with LongCat 1.6 on the Same Colab Accounts

1. **Disjoint Session Prefixes:** LongCat 1.6 uses `lc-colab-*` / `longcat-*`; Qwen4 uses `qwen4-*`. `fleet-health`, `reap`, and `qwen_fleet_supervisor.py` filter strictly by `session_prefix` and never inspect or stop LongCat runtimes.
2. **Active-Assignment Guard:** `qwen_gpu_watchdog.py` checks `colab usage` (`Active assignments`) before probing an account and skips accounts currently running LongCat 1.6.
3. **Shared OAuth Homes & Fixed-ISP Egress:** Point `--accounts-root` and `--egress-file` to your existing enrolled account folders to reuse existing Google OAuth tokens with zero re-login and strict IP isolation.
