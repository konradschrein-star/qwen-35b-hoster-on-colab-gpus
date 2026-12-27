"""
Google Colab GPU Tier Profiling, Selective Weight Staging & Inference Command Builder
for `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (`qwen_weights.py`).

Why selective staging matters for `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`:
  The upstream HuggingFace repository holds ~206.5 GB total:
    - BF16 safetensors (`model-00001..00003.safetensors`): 111.93 GB
      (35B MoE backbone + 2B MTP + vision encoder = ~72.7 GB VRAM;
       20B Per-Layer N-gram Embedding / PLE table = ~41 GB offloaded to host RAM)
    - `gguf/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf`:          59.08 GB (single file incl. PLE)
    - `gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf`:        35.52 GB (single file incl. PLE)

  Downloading the entire repository blindly exhausts Colab disk space (`ENOSPC`).
  This module stages ONLY the exact artifact required for the selected engine & GPU tier,
  verifies binary GGUF / safetensors integrity, supports optional Google Drive caching +
  NVMe staging, and builds verified `llama-server` or `vllm serve` invocations.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("qwen4.colab_weights")

DEFAULT_MODEL_REPO_ID = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
DEFAULT_SERVED_ALIASES = (
    "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    "qwen4-35b-obliterated",
    "qwen4-35b",
)

GGUF_FILENAMES: Dict[str, str] = {
    "Q4_K_M": "gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf",
    "Q8_0": "gguf/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf",
}

GGUF_APPROX_GB: Dict[str, float] = {
    "Q4_K_M": 35.52,
    "Q8_0": 59.08,
}

# Sanity floor used to catch obviously truncated GGUF downloads (bytes).
GGUF_MIN_BYTES: Dict[str, int] = {
    "Q4_K_M": 30_000_000_000,
    "Q8_0": 50_000_000_000,
}

BF16_APPROX_GB = 111.93
PLE_CPU_OVERRIDE = "per_layer_token_embd=CPU"

# Coding-agent anti-loop sampling defaults for Q4_K_M / Q8_0 OBLITERATUS/Qwen4-35B-A3B-OBLITERATED.
# Pairs Qwen thinking-mode coding parameters with gentle presence/repeat penalties and code-safe
# DRY sampling (allowed_length=4 keeps 2-3 token code idioms and JSON keys free while exponentially
# suppressing multi-token phrase loops).
RECOMMENDED_SAMPLING: Dict[str, Any] = {
    "temp": 0.6,
    "top_p": 0.95,
    "min_p": 0.05,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "repeat_last_n": 128,
    "presence_penalty": 0.25,
    "dry_multiplier": 0.5,
    "dry_base": 1.75,
    "dry_allowed_length": 4,
    "dry_penalty_last_n": 2048,
}

COPY_BUFFER_BYTES = 8 * 1024 * 1024  # 8 MiB chunks for Drive FUSE throughput
GB = float(1024 ** 3)


# ---------------------------------------------------------------------------
# Hardware & System Probing
# ---------------------------------------------------------------------------


def _probe_nvidia_smi(device_id: int = 0) -> Optional[Tuple[str, float, Tuple[int, int]]]:
    """Probe GPU name, total VRAM (GiB), and compute capability via `nvidia-smi`."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        res = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
        if device_id >= len(lines):
            return None
        parts = [p.strip() for p in lines[device_id].split(",")]
        if len(parts) < 3:
            return None
        name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 2)
        cap_parts = parts[2].split(".")
        cc = (int(cap_parts[0]), int(cap_parts[1]) if len(cap_parts) > 1 else 0)
        return name, vram_gb, cc
    except Exception as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
        return None


def _probe_torch_cuda(device_id: int = 0) -> Optional[Tuple[str, float, Tuple[int, int]]]:
    """Probe GPU via `torch.cuda` when PyTorch is installed."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
            return None
        props = torch.cuda.get_device_properties(device_id)
        name = str(torch.cuda.get_device_name(device_id))
        vram_gb = round(float(props.total_memory) / GB, 2)
        cc = (int(props.major), int(props.minor))
        return name, vram_gb, cc
    except Exception as exc:
        logger.debug("torch.cuda probe failed: %s", exc)
        return None


def probe_host_ram_gb() -> Optional[float]:
    """Return total host RAM in GiB (Linux `/proc/meminfo` or `os.sysconf`)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / GB, 2)
        except Exception:
            pass
    return None


def probe_free_disk_gb(path: Path = Path("/content")) -> Optional[float]:
    """Return free disk space in GiB at `path` (or its nearest existing ancestor)."""
    target = Path(path)
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        usage = shutil.disk_usage(str(target))
        return round(float(usage.free) / GB, 2)
    except OSError:
        return None


def _infer_cc_from_name(gpu_name: str) -> Tuple[int, int]:
    upper = gpu_name.upper()
    if (
        "PRO 6000" in upper
        or "RTX 6000 BLACKWELL" in upper
        or "BLACKWELL" in upper
        or "5090" in upper
        or "5080" in upper
        or "GB20" in upper
    ):
        return (12, 0)
    if "B300" in upper or "B200" in upper or "B100" in upper or "GB200" in upper or "GB300" in upper:
        return (10, 0)
    if "H200" in upper or "H100" in upper or "GH200" in upper:
        return (9, 0)
    if "L40" in upper or "L4" in upper or "4090" in upper or "4080" in upper or "6000 ADA" in upper:
        return (8, 9)
    if "A10G" in upper or "3090" in upper or "A6000" in upper or "A40" in upper:
        return (8, 6)
    if "A100" in upper:
        return (8, 0)
    if "T4" in upper:
        return (7, 5)
    if "V100" in upper:
        return (7, 0)
    return (8, 0)


# ---------------------------------------------------------------------------
# GPU Tier Classification & Profile Selection
# ---------------------------------------------------------------------------


def _build_profile(
    *,
    tier_id: str,
    gpu_name: str,
    vram_gb: float,
    compute_capability: str,
    host_ram_gb: Optional[float],
    free_disk_gb: Optional[float],
    supported: bool,
    reason: str,
    engine: str,
    quant: str,
    ctx_size: int,
    parallel: int,
    ncmoe: int,
    moe_cache_mib: int,
    offload_ple_cpu: bool,
    lazy_mode: str,
    enable_mtp: bool,
    vllm_supported: bool,
    vllm_kv_cache_dtype: str = "auto",
    vllm_indexer_kv_dtype: Optional[str] = None,
    vllm_gpu_memory_utilization: float = 0.92,
) -> Dict[str, Any]:
    gguf_file = GGUF_FILENAMES.get(quant) if engine == "llama_cpp" else None
    est_download_gb = (
        BF16_APPROX_GB
        if engine == "vllm"
        else GGUF_APPROX_GB.get(quant, GGUF_APPROX_GB["Q4_K_M"])
    )
    return {
        "tier_id": tier_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "compute_capability": compute_capability,
        "host_ram_gb": host_ram_gb,
        "free_disk_gb": free_disk_gb,
        "supported": supported,
        "reason": reason,
        "engine": engine,
        "quant": quant,
        "gguf_file": gguf_file,
        "estimated_download_gb": est_download_gb,
        "llama_cpp": {
            "quant": quant if quant in GGUF_FILENAMES else "Q4_K_M",
            "gguf_file": GGUF_FILENAMES.get(quant, GGUF_FILENAMES["Q4_K_M"]),
            "ngl": 99,
            "ncmoe": ncmoe,
            "moe_cache_mib": moe_cache_mib,
            "offload_ple_cpu": offload_ple_cpu,
            "load_mode": "mmap",
            "lazy_mode": lazy_mode,
            "ctx_size": ctx_size,
            "parallel": parallel,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "reasoning_format": "deepseek",
            "enable_mtp": enable_mtp,
            "sampling": dict(RECOMMENDED_SAMPLING),
        },
        "vllm": {
            "supported": vllm_supported,
            "dtype": "bfloat16",
            "max_model_len": "auto" if vram_gb >= 88.0 else "65536",
            "kv_cache_dtype": vllm_kv_cache_dtype,
            "indexer_kv_dtype": vllm_indexer_kv_dtype,
            "gpu_memory_utilization": vllm_gpu_memory_utilization,
            "enable_mtp": enable_mtp,
            "num_speculative_tokens": 3,
        },
    }


def detect_qwen4_gpu_profile(
    device_id: int = 0,
    *,
    requested_engine: str = "auto",
    requested_quant: str = "auto",
    allow_t4_experimental: Optional[bool] = None,
    gpu_name: Optional[str] = None,
    vram_gb: Optional[float] = None,
    compute_capability: Optional[Tuple[int, int]] = None,
    host_ram_gb: Optional[float] = None,
    free_disk_gb: Optional[float] = None,
    enable_mtp: Optional[bool] = None,
) -> Dict[str, Any]:
    """Detect or classify a Google Colab GPU and return tuned Qwen4-35B-A3B settings."""
    if allow_t4_experimental is None:
        raw_allow = os.environ.get("ALLOW_T4_EXPERIMENTAL", "0").strip().lower()
        allow_t4 = raw_allow in ("1", "true", "yes", "on")
    else:
        allow_t4 = bool(allow_t4_experimental)

    req_engine = (requested_engine or os.environ.get("QWEN_ENGINE", "auto")).strip().lower()
    if req_engine in ("llama", "llama-cpp", "llamacpp", "gguf"):
        req_engine = "llama_cpp"
    if req_engine not in ("auto", "llama_cpp", "vllm"):
        raise ValueError(f"Unsupported engine '{requested_engine}'. Choose from: auto, llama_cpp, vllm")

    req_quant = (requested_quant or os.environ.get("QWEN_QUANT", "auto")).strip().upper()
    if req_quant not in ("AUTO", "Q4_K_M", "Q8_0", "BF16"):
        raise ValueError(f"Unsupported quant '{requested_quant}'. Choose from: auto, Q4_K_M, Q8_0, BF16")

    if gpu_name is None or vram_gb is None:
        probed = _probe_torch_cuda(device_id) or _probe_nvidia_smi(device_id)
        if probed is not None:
            p_name, p_vram, p_cc = probed
            gpu_name = gpu_name or p_name
            vram_gb = p_vram if vram_gb is None else float(vram_gb)
            compute_capability = compute_capability or p_cc

    eff_ram = host_ram_gb if host_ram_gb is not None else probe_host_ram_gb()
    eff_disk = free_disk_gb if free_disk_gb is not None else probe_free_disk_gb()

    if not gpu_name or vram_gb is None or float(vram_gb) <= 0.0:
        return _build_profile(
            tier_id="unsupported",
            gpu_name=gpu_name or "none",
            vram_gb=0.0,
            compute_capability="0.0",
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=False,
            reason=(
                "No NVIDIA CUDA GPU detected. Switch Google Colab runtime to G4 (96 GB), "
                "H100 (80 GB), A100 (40/80 GB), or L4 (24 GB)."
            ),
            engine="llama_cpp",
            quant="Q4_K_M",
            ctx_size=16384,
            parallel=1,
            ncmoe=34,
            moe_cache_mib=0,
            offload_ple_cpu=True,
            lazy_mode="on",
            enable_mtp=False,
            vllm_supported=False,
        )

    eff_vram = round(float(vram_gb), 2)
    cc_major, cc_minor = (
        compute_capability if compute_capability is not None else _infer_cc_from_name(gpu_name)
    )
    cc_str = f"{cc_major}.{cc_minor}"
    upper = gpu_name.upper()

    # Helper to apply optional explicit QWEN_ENABLE_MTP override
    def _resolve_mtp(default_val: bool) -> bool:
        if enable_mtp is not None:
            return bool(enable_mtp)
        raw_env = os.environ.get("QWEN_ENABLE_MTP", "").strip().lower()
        if raw_env in ("0", "false", "no", "off"):
            return False
        if raw_env in ("1", "true", "yes", "on"):
            return True
        return default_val

    # --- Tier 1: >= 70 GiB VRAM (Colab G4 Blackwell 96 GB, H100 80 GB, A100 80 GB) ---
    if eff_vram >= 70.0:
        if cc_major >= 10 or "PRO 6000" in upper or "BLACKWELL" in upper or "B200" in upper or "B300" in upper:
            tier_id = "g4_blackwell_96gb" if eff_vram >= 88.0 else "blackwell_80gb"
        elif cc_major >= 9 or "H100" in upper or "H200" in upper:
            tier_id = "h100_80gb"
        else:
            tier_id = "a100_80gb"

        has_nvfp4_kv = cc_major >= 9
        vllm_ram_ok = eff_ram is None or eff_ram >= 56.0
        vllm_disk_ok = eff_disk is None or eff_disk >= 122.0
        vllm_vram_ok = eff_vram >= 75.0
        vllm_ok = bool(vllm_vram_ok and vllm_ram_ok and vllm_disk_ok)

        if req_engine == "vllm" or (req_engine == "auto" and req_quant == "BF16"):
            if not vllm_ok:
                why: List[str] = []
                if not vllm_vram_ok:
                    why.append(f"VRAM {eff_vram:.1f} GiB < 75 GiB required for BF16")
                if not vllm_ram_ok and eff_ram is not None:
                    why.append(f"Host RAM {eff_ram:.1f} GiB < 56 GiB needed for 41 GB N-gram/PLE table")
                if not vllm_disk_ok and eff_disk is not None:
                    why.append(f"Free disk {eff_disk:.1f} GiB < 122 GiB needed for 112 GB BF16 safetensors")
                return _build_profile(
                    tier_id=tier_id,
                    gpu_name=gpu_name,
                    vram_gb=eff_vram,
                    compute_capability=cc_str,
                    host_ram_gb=eff_ram,
                    free_disk_gb=eff_disk,
                    supported=False,
                    reason=(
                        f"vLLM BF16 cannot fit on {gpu_name} ({'; '.join(why)}). "
                        "Use --engine llama_cpp (Q8_0 or Q4_K_M) instead."
                    ),
                    engine="vllm",
                    quant="BF16",
                    ctx_size=65536,
                    parallel=4,
                    ncmoe=0,
                    moe_cache_mib=0,
                    offload_ple_cpu=True,
                    lazy_mode="auto",
                    enable_mtp=_resolve_mtp(True),
                    vllm_supported=False,
                )
            return _build_profile(
                tier_id=tier_id,
                gpu_name=gpu_name,
                vram_gb=eff_vram,
                compute_capability=cc_str,
                host_ram_gb=eff_ram,
                free_disk_gb=eff_disk,
                supported=True,
                reason=(
                    f"{gpu_name} (sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM): "
                    "vLLM nightly serving native BF16 (~72.7 GB VRAM + 41 GB host-RAM PLE), "
                    f"multimodal vision, MTP speculative decoding, KV cache={'nvfp4' if has_nvfp4_kv else 'auto'}."
                ),
                engine="vllm",
                quant="BF16",
                ctx_size=131072 if eff_vram >= 88.0 else 65536,
                parallel=8 if eff_vram >= 88.0 else 4,
                ncmoe=0,
                moe_cache_mib=0,
                offload_ple_cpu=True,
                lazy_mode="auto",
                enable_mtp=_resolve_mtp(True),
                vllm_supported=True,
                vllm_kv_cache_dtype="nvfp4" if has_nvfp4_kv else "auto",
                vllm_indexer_kv_dtype="fp8" if has_nvfp4_kv else None,
                vllm_gpu_memory_utilization=0.92 if eff_vram >= 88.0 else 0.94,
            )

        # Default fast path on >=70 GiB GPUs: llama-server Q8_0 (59 GB download, ~38 GB VRAM w/ PLE on CPU).
        # Qwen4 has 3:1 Gated DeltaNet + Sparse Attention (only 10 attention layers, 2 KV heads), so 262K Q8_0 KV is ~2.7 GB.
        chosen_quant = "Q4_K_M" if req_quant == "Q4_K_M" else "Q8_0"
        return _build_profile(
            tier_id=tier_id,
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=True,
            reason=(
                f"{gpu_name} (sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM): "
                f"llama-server {chosen_quant} (full GPU MoE offload, PLE in host RAM, 262K ctx for coding agents, MTP). "
                "Pass --engine vllm for native BF16 + multimodal vision."
            ),
            engine="llama_cpp",
            quant=chosen_quant,
            ctx_size=262144,
            parallel=4,
            ncmoe=0,
            moe_cache_mib=0,
            offload_ple_cpu=True,
            lazy_mode="auto",
            enable_mtp=_resolve_mtp(False),
            vllm_supported=vllm_ok,
            vllm_kv_cache_dtype="nvfp4" if has_nvfp4_kv else "auto",
            vllm_indexer_kv_dtype="fp8" if has_nvfp4_kv else None,
            vllm_gpu_memory_utilization=0.92 if eff_vram >= 88.0 else 0.94,
        )

    # Reject explicit vLLM BF16 on <70 GiB GPUs with clear actionable message
    if req_engine == "vllm":
        return _build_profile(
            tier_id="a100_40gb" if eff_vram >= 34.0 else "l4_24gb",
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=False,
            reason=(
                f"vLLM serving BF16 OBLITERATUS/Qwen4-35B-A3B-OBLITERATED needs ~72.7 GiB VRAM "
                f"(detected {gpu_name} with {eff_vram:.1f} GiB). Use --engine llama_cpp (default) "
                "which runs the repo's Q4_K_M GGUF cleanly on A100-40GB and L4-24GB."
            ),
            engine="vllm",
            quant="BF16",
            ctx_size=32768,
            parallel=1,
            ncmoe=0,
            moe_cache_mib=0,
            offload_ple_cpu=True,
            lazy_mode="on",
            enable_mtp=False,
            vllm_supported=False,
        )

    # --- Tier 2: 34..70 GiB VRAM (Colab A100 40GB ~39.56 GiB, L40S 48GB) ---
    if eff_vram >= 34.0:
        tier_id = "l40s_48gb" if eff_vram >= 44.0 else "a100_40gb"
        chosen_quant = "Q8_0" if (req_quant == "Q8_0" and eff_vram >= 44.0) else "Q4_K_M"
        ncmoe = 6 if chosen_quant == "Q8_0" else 0
        ctx = 131072 if chosen_quant == "Q4_K_M" else 98304
        parallel = 2
        return _build_profile(
            tier_id=tier_id,
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=True,
            reason=(
                f"{gpu_name} (sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM): "
                f"llama-server {chosen_quant} (~22 GiB backbone on GPU, PLE in host RAM, "
                f"ncmoe={ncmoe}, ctx={ctx} for coding agents, MTP)."
            ),
            engine="llama_cpp",
            quant=chosen_quant,
            ctx_size=ctx,
            parallel=parallel,
            ncmoe=ncmoe,
            moe_cache_mib=2048 if ncmoe > 0 else 0,
            offload_ple_cpu=True,
            lazy_mode="auto",
            enable_mtp=_resolve_mtp(False),
            vllm_supported=False,
        )

    # --- Tier 3: 20..34 GiB VRAM (Colab L4 24GB ~22.0-22.5 GiB, RTX 4090 24GB, RTX 5090 32GB) ---
    if eff_vram >= 20.0:
        if eff_vram >= 30.0:
            tier_id = "rtx_32gb"
            ncmoe = 0
            moe_cache_mib = 0
            ctx = 65536
            parallel = 2
            lazy_mode = "auto"
            default_mtp = False
        elif eff_vram >= 23.5:
            tier_id = "l4_24gb"
            ncmoe = 12
            moe_cache_mib = 2048
            ctx = 131072
            parallel = 1
            lazy_mode = "on"
            default_mtp = False
        else:
            # Colab L4 reports 22.0-22.5 GiB VRAM and ~53 GiB host RAM.
            # With 3:1 Gated DeltaNet + Q8_0 KV, 131K ctx takes only ~1.5 GiB VRAM, preventing coding-agent compaction overflows.
            tier_id = "l4_24gb"
            ncmoe = 16
            moe_cache_mib = 2048
            ctx = 131072
            parallel = 1
            lazy_mode = "on"
            default_mtp = False
        return _build_profile(
            tier_id=tier_id,
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=True,
            reason=(
                f"{gpu_name} (sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM): "
                f"llama-server Q4_K_M with PLE on CPU + ncmoe={ncmoe} + moe_cache={moe_cache_mib} MiB "
                f"+ lazy mmap (ctx={ctx}). Lowest CU burn (~2 CU/hr on Colab L4)."
            ),
            engine="llama_cpp",
            quant="Q4_K_M",
            ctx_size=ctx,
            parallel=parallel,
            ncmoe=ncmoe,
            moe_cache_mib=moe_cache_mib,
            offload_ple_cpu=True,
            lazy_mode=lazy_mode,
            enable_mtp=_resolve_mtp(default_mtp),
            vllm_supported=False,
        )

    # --- Tier 4: < 20 GiB VRAM (Colab T4 15 GiB) ---
    if not allow_t4:
        return _build_profile(
            tier_id="unsupported",
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=False,
            reason=(
                f"{gpu_name} (sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM) is disabled by default "
                "because standard T4 runtimes have only 15 GiB VRAM / 12.7 GiB RAM. Switch Colab to "
                "L4 (24 GB), A100 (40/80 GB), H100 (80 GB), or G4 (96 GB) — or pass "
                "ALLOW_T4_EXPERIMENTAL=1 on a High-RAM T4 runtime."
            ),
            engine="llama_cpp",
            quant="Q4_K_M",
            ctx_size=16384,
            parallel=1,
            ncmoe=34,
            moe_cache_mib=1024,
            offload_ple_cpu=True,
            lazy_mode="on",
            enable_mtp=False,
            vllm_supported=False,
        )

    if eff_ram is not None and eff_ram < 32.0:
        return _build_profile(
            tier_id="unsupported",
            gpu_name=gpu_name,
            vram_gb=eff_vram,
            compute_capability=cc_str,
            host_ram_gb=eff_ram,
            free_disk_gb=eff_disk,
            supported=False,
            reason=(
                f"{gpu_name} has only {eff_ram:.1f} GiB host RAM (standard non-High-RAM T4). "
                "Qwen4-35B-A3B Q4_K_M with CPU MoE/PLE offload needs >= 32 GiB host RAM; enable High-RAM "
                "or switch to L4 / A100 / H100 / G4."
            ),
            engine="llama_cpp",
            quant="Q4_K_M",
            ctx_size=16384,
            parallel=1,
            ncmoe=34,
            moe_cache_mib=1024,
            offload_ple_cpu=True,
            lazy_mode="on",
            enable_mtp=False,
            vllm_supported=False,
        )

    return _build_profile(
        tier_id="t4_experimental",
        gpu_name=gpu_name,
        vram_gb=eff_vram,
        compute_capability=cc_str,
        host_ram_gb=eff_ram,
        free_disk_gb=eff_disk,
        supported=True,
        reason=(
            f"Experimental override (ALLOW_T4_EXPERIMENTAL=1) on {gpu_name} "
            f"(sm_{cc_major}{cc_minor}, {eff_vram:.1f} GiB VRAM): llama-server Q4_K_M + "
            "PLE on CPU + ncmoe=24 + lazy mmap (ctx=131072)."
        ),
        engine="llama_cpp",
        quant="Q4_K_M",
        ctx_size=131072,
        parallel=1,
        ncmoe=24,
        moe_cache_mib=1024,
        offload_ple_cpu=True,
        lazy_mode="on",
        enable_mtp=False,
        vllm_supported=False,
    )


def step_down_llama_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Return a more VRAM-conservative copy of `profile` after a CUDA OOM during startup."""
    updated = json.loads(json.dumps(profile))
    lc = updated["llama_cpp"]
    lc["ncmoe"] = min(40, int(lc.get("ncmoe", 0)) + 8)
    lc["ctx_size"] = max(8192, int(lc.get("ctx_size", 32768)) // 2)
    lc["parallel"] = max(1, int(lc.get("parallel", 2)) - 1)
    lc["enable_mtp"] = False
    lc["lazy_mode"] = "on"
    lc["moe_cache_mib"] = min(1024, int(lc.get("moe_cache_mib", 0)))
    return updated


# ---------------------------------------------------------------------------
# Weight Integrity Verification (GGUF & Safetensors)
# ---------------------------------------------------------------------------


def gguf_file_problem(path: Path, *, min_bytes: int = 0) -> Optional[str]:
    """Verify a GGUF file exists, starts with `GGUF` magic, has valid header counts, and meets min size."""
    p = Path(path)
    if not p.is_file():
        return f"GGUF file missing: {p}"
    try:
        size = p.stat().st_size
    except OSError as exc:
        return f"Cannot stat GGUF file {p}: {exc}"
    if size < 24:
        return f"GGUF file truncated ({size} bytes): {p}"
    if min_bytes > 0 and size < min_bytes:
        return f"GGUF file smaller than expected ({size} < {min_bytes} bytes): {p}"
    try:
        with p.open("rb") as f:
            hdr = f.read(24)
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
    except Exception as exc:
        return f"Failed reading GGUF header in {p}: {exc}"
    if magic != b"GGUF":
        return f"Invalid GGUF magic {magic!r} in {p}"
    if version < 2 or version > 10:
        return f"Unsupported GGUF version {version} in {p}"
    if n_tensors == 0 or n_kv == 0:
        return f"Empty GGUF header (n_tensors={n_tensors}, n_kv={n_kv}) in {p}"
    return None


def safetensors_file_problem(path: Path) -> Optional[str]:
    """Verify a `.safetensors` shard has a parseable JSON header and data offsets within file bounds."""
    p = Path(path)
    if not p.is_file():
        return f"Safetensors shard missing: {p}"
    try:
        size = p.stat().st_size
        if size < 16:
            return f"Safetensors shard truncated ({size} bytes): {p}"
        with p.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > size:
                return f"Invalid safetensors header length ({hdr_len}) in {p}"
            hdr_raw = f.read(hdr_len)
        header = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(header, dict) or not header:
            return f"Empty safetensors JSON header in {p}"
        data_bytes = size - (8 + hdr_len)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return f"Malformed tensor metadata '{name}' in {p}"
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or offsets[1] > data_bytes
            ):
                return f"Out-of-bounds tensor '{name}' offsets {offsets} > {data_bytes} in {p}"
        return None
    except Exception as exc:
        return f"Corrupt safetensors shard {p}: {exc}"


def verify_bf16_dir(model_dir: Path) -> List[str]:
    """Verify BF16 safetensors bundle directory completeness and header integrity."""
    d = Path(model_dir)
    if not d.is_dir():
        return [f"Model directory missing: {d}"]
    problems: List[str] = []
    for req_file in ("config.json", "model.safetensors.index.json"):
        if not (d / req_file).is_file():
            problems.append(f"Missing required file: {d / req_file}")
    if problems:
        return problems
    try:
        idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map") or {}
        shards = sorted(set(str(v) for v in weight_map.values()))
    except Exception as exc:
        return [f"Corrupt model.safetensors.index.json: {exc}"]
    if not shards:
        return [f"No shards listed in {d / 'model.safetensors.index.json'}"]
    for shard in shards:
        prob = safetensors_file_problem(d / shard)
        if prob:
            problems.append(prob)
    return problems


def _prune_incomplete_files(directory: Path) -> List[str]:
    removed: List[str] = []
    if not directory.is_dir():
        return removed
    for item in list(directory.rglob("*")):
        if not item.is_file():
            continue
        try:
            if item.suffix in (".incomplete", ".part", ".lock") or item.stat().st_size == 0:
                item.unlink(missing_ok=True)
                removed.append(str(item))
        except OSError:
            pass
    return removed


def _copy_file_atomic(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return dst
    tmp = dst.with_name(f".{dst.name}.part")
    try:
        with src.open("rb") as f_in, tmp.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=COPY_BUFFER_BYTES)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


# ---------------------------------------------------------------------------
# Selective HuggingFace Staging (Direct NVMe or Drive Cache -> NVMe)
# ---------------------------------------------------------------------------


def stage_qwen4_weights(
    *,
    profile: Dict[str, Any],
    repo_id: str = DEFAULT_MODEL_REPO_ID,
    local_root: Path = Path("/content/models"),
    drive_root: Optional[Path] = None,
    direct_nvme: bool = False,
    hf_token: Optional[str] = None,
    enforce_min_bytes: bool = True,
    hf_hub_download_fn: Optional[Callable[..., str]] = None,
    snapshot_download_fn: Optional[Callable[..., str]] = None,
) -> Dict[str, Any]:
    """Download/verify ONLY the required Qwen4-35B-A3B artifact for `profile` and stage to local NVMe.

    For `llama_cpp`: downloads ONLY `gguf/Qwen4-35B-A3B-OBLITERATED-{Q4_K_M|Q8_0}.gguf` (35.5 GB or 59.1 GB).
    For `vllm`: downloads ONLY BF16 safetensors + configs, explicitly ignoring `gguf/*` (111.9 GB vs 206.5 GB).
    """
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    engine = str(profile["engine"])
    quant = str(profile["quant"])
    local_root = Path(local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None

    use_drive = (
        not direct_nvme
        and drive_root is not None
        and Path(drive_root).parent.exists()
    )

    if engine == "llama_cpp":
        if quant not in GGUF_FILENAMES:
            quant = "Q4_K_M"
        rel_gguf = GGUF_FILENAMES[quant]
        min_b = GGUF_MIN_BYTES[quant] if enforce_min_bytes else 0
        local_gguf = local_root / "Qwen4-35B-A3B-OBLITERATED" / rel_gguf

        if gguf_file_problem(local_gguf, min_bytes=min_b) is None:
            logger.info("Local NVMe GGUF verified: %s", local_gguf)
            return {
                "engine": "llama_cpp",
                "quant": quant,
                "model_path": str(local_gguf),
                "source": "local_nvme_cached",
            }

        def _download_gguf(dest_dir: Path) -> Path:
            dest_dir.mkdir(parents=True, exist_ok=True)
            _prune_incomplete_files(dest_dir)
            dl_fn = hf_hub_download_fn
            if dl_fn is None:
                from huggingface_hub import hf_hub_download  # type: ignore

                dl_fn = hf_hub_download
            downloaded = dl_fn(
                repo_id=repo_id,
                filename=rel_gguf,
                local_dir=str(dest_dir),
                token=token,
            )
            return Path(downloaded)

        if use_drive and drive_root is not None:
            drive_model_dir = Path(drive_root) / "Qwen4-35B-A3B-OBLITERATED"
            drive_gguf = drive_model_dir / rel_gguf
            if gguf_file_problem(drive_gguf, min_bytes=min_b) is not None:
                logger.info("Caching %s (%s) into Google Drive at %s...", repo_id, rel_gguf, drive_model_dir)
                drive_gguf = _download_gguf(drive_model_dir)
                prob = gguf_file_problem(drive_gguf, min_bytes=min_b)
                if prob:
                    raise RuntimeError(f"Drive GGUF verification failed after download: {prob}")

            free_nvme = probe_free_disk_gb(local_root)
            needed_gb = GGUF_APPROX_GB.get(quant, 36.0) + 8.0
            if free_nvme is None or free_nvme >= needed_gb:
                logger.info("Staging GGUF from Google Drive -> NVMe (%s)...", local_gguf)
                _copy_file_atomic(drive_gguf, local_gguf)
                return {
                    "engine": "llama_cpp",
                    "quant": quant,
                    "model_path": str(local_gguf),
                    "source": "drive_staged_to_nvme",
                }
            logger.warning(
                "Tight NVMe space (%.1f GiB free < %.1f GiB); serving GGUF directly from Drive: %s",
                free_nvme,
                needed_gb,
                drive_gguf,
            )
            return {
                "engine": "llama_cpp",
                "quant": quant,
                "model_path": str(drive_gguf),
                "source": "drive_direct",
            }

        logger.info("Downloading %s (%s) directly to NVMe %s...", repo_id, rel_gguf, local_root)
        target_dir = local_root / "Qwen4-35B-A3B-OBLITERATED"
        downloaded_path = _download_gguf(target_dir)
        prob = gguf_file_problem(downloaded_path, min_bytes=min_b)
        if prob:
            raise RuntimeError(f"Downloaded GGUF failed verification: {prob}")
        return {
            "engine": "llama_cpp",
            "quant": quant,
            "model_path": str(downloaded_path),
            "source": "hf_direct_nvme",
        }

    # --- vLLM BF16 selective snapshot download (strictly ignores gguf/* to save 95 GB!) ---
    local_bf16_dir = local_root / "Qwen4-35B-A3B-OBLITERATED-BF16"
    if not verify_bf16_dir(local_bf16_dir):
        logger.info("Local NVMe BF16 weights verified: %s", local_bf16_dir)
        return {
            "engine": "vllm",
            "quant": "BF16",
            "model_path": str(local_bf16_dir),
            "source": "local_nvme_cached",
        }

    if use_drive and drive_root is not None:
        drive_bf16_dir = Path(drive_root) / "Qwen4-35B-A3B-OBLITERATED-BF16"
        if not verify_bf16_dir(drive_bf16_dir):
            free_nvme = probe_free_disk_gb(local_root)
            if free_nvme is None or free_nvme >= 122.0:
                logger.info("Staging verified BF16 safetensors from Google Drive -> NVMe (%s)...", local_bf16_dir)
                for src_file in sorted(drive_bf16_dir.rglob("*")):
                    if src_file.is_file():
                        rel = src_file.relative_to(drive_bf16_dir)
                        _copy_file_atomic(src_file, local_bf16_dir / rel)
                return {
                    "engine": "vllm",
                    "quant": "BF16",
                    "model_path": str(local_bf16_dir),
                    "source": "drive_staged_to_nvme",
                }
            logger.warning(
                "Tight NVMe space (%.1f GiB free < 122 GiB); serving BF16 directly from Drive: %s",
                free_nvme,
                drive_bf16_dir,
            )
            return {
                "engine": "vllm",
                "quant": "BF16",
                "model_path": str(drive_bf16_dir),
                "source": "drive_direct",
            }

    free_nvme = probe_free_disk_gb(local_root)
    if free_nvme is not None and free_nvme < 120.0:
        raise RuntimeError(
            f"Insufficient free disk on {local_root} ({free_nvme:.1f} GiB < 120 GiB required for BF16). "
            "Switch to --engine llama_cpp (Q8_0 needs 59 GB, Q4_K_M needs 36 GB)."
        )

    snap_fn = snapshot_download_fn
    if snap_fn is None:
        from huggingface_hub import snapshot_download  # type: ignore

        snap_fn = snapshot_download

    local_bf16_dir.mkdir(parents=True, exist_ok=True)
    _prune_incomplete_files(local_bf16_dir)
    logger.info("Downloading BF16 safetensors (ignoring gguf/*) from %s -> %s...", repo_id, local_bf16_dir)
    snap_fn(
        repo_id=repo_id,
        local_dir=str(local_bf16_dir),
        ignore_patterns=["gguf/*", "gguf/**", "*.gguf", "documentation/**"],
        token=token,
    )
    problems = verify_bf16_dir(local_bf16_dir)
    if problems:
        raise RuntimeError(f"BF16 safetensors verification failed: {'; '.join(problems[:5])}")
    return {
        "engine": "vllm",
        "quant": "BF16",
        "model_path": str(local_bf16_dir),
        "source": "hf_direct_nvme",
    }


# ---------------------------------------------------------------------------
# Verified Inference Engine Command Builders (Zero Secrets in argv!)
# ---------------------------------------------------------------------------


def build_llama_server_cmd(
    *,
    llama_server_bin: str,
    model_path: str,
    profile: Dict[str, Any],
    host: str = "127.0.0.1",
    port: int = 8000,
    aliases: Sequence[str] = DEFAULT_SERVED_ALIASES,
    ctx_size_override: Optional[int] = None,
    parallel_override: Optional[int] = None,
    ncmoe_override: Optional[int] = None,
) -> List[str]:
    """Build a verified `llama-server` argv list for `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`.

    API keys MUST be supplied via `LLAMA_API_KEY` env var (never passed in argv).
    """
    lc = profile["llama_cpp"]
    ctx_size = int(ctx_size_override if ctx_size_override is not None else lc["ctx_size"])
    parallel = int(parallel_override if parallel_override is not None else lc["parallel"])
    ncmoe = int(ncmoe_override if ncmoe_override is not None else lc["ncmoe"])
    moe_cache_mib = int(lc.get("moe_cache_mib", 0))
    sampling = lc.get("sampling") or RECOMMENDED_SAMPLING

    cmd: List[str] = [
        llama_server_bin,
        "--model",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--alias",
        ",".join(aliases),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        str(parallel),
        "-ngl",
        str(int(lc.get("ngl", 99))),
        "--flash-attn",
        str(lc.get("flash_attn", "on")),
        "--cache-type-k",
        str(lc.get("cache_type_k", "q8_0")),
        "--cache-type-v",
        str(lc.get("cache_type_v", "q8_0")),
        "--load-mode",
        str(lc.get("load_mode", "mmap")),
        "--lazy-mode",
        str(lc.get("lazy_mode", "auto")),
        "--jinja",
        "--reasoning-format",
        str(lc.get("reasoning_format", "deepseek")),
        "--metrics",
        "--temp",
        str(sampling.get("temp", 0.6)),
        "--top-p",
        str(sampling.get("top_p", 0.95)),
        "--min-p",
        str(sampling.get("min_p", 0.05)),
        "--top-k",
        str(sampling.get("top_k", 20)),
        "--repeat-penalty",
        str(sampling.get("repeat_penalty", 1.05)),
        "--repeat-last-n",
        str(sampling.get("repeat_last_n", 128)),
        "--presence-penalty",
        str(sampling.get("presence_penalty", 0.25)),
        "--dry-multiplier",
        str(sampling.get("dry_multiplier", 0.5)),
        "--dry-base",
        str(sampling.get("dry_base", 1.75)),
        "--dry-allowed-length",
        str(sampling.get("dry_allowed_length", 4)),
        "--dry-penalty-last-n",
        str(sampling.get("dry_penalty_last_n", 2048)),
    ]

    if lc.get("offload_ple_cpu", True):
        cmd.extend(["-ot", PLE_CPU_OVERRIDE])
    if ncmoe > 0:
        cmd.extend(["-ncmoe", str(ncmoe)])
    if moe_cache_mib > 0 and ncmoe > 0:
        cmd.extend(["--moe-cache-mib", str(moe_cache_mib)])
    if lc.get("enable_mtp", False):
        cmd.extend(["--spec-type", "draft-mtp"])

    return cmd


def build_vllm_serve_cmd(
    *,
    vllm_bin: str,
    model_path: str,
    profile: Dict[str, Any],
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: str = DEFAULT_MODEL_REPO_ID,
    max_model_len_override: Optional[str] = None,
) -> List[str]:
    """Build a verified `vllm serve` argv list matching `recipes.vllm.ai/Qwen/Qwen4-35B-A3B`.

    API keys MUST be supplied via `VLLM_API_KEY` env var (never passed in argv).
    """
    vc = profile["vllm"]
    max_len = str(max_model_len_override or vc.get("max_model_len", "auto"))

    cmd: List[str] = [
        vllm_bin,
        "serve",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        served_model_name,
        "--dtype",
        str(vc.get("dtype", "bfloat16")),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        max_len,
        "--gpu-memory-utilization",
        str(vc.get("gpu_memory_utilization", 0.92)),
        "--disable-flashinfer-autotune",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
    ]

    kv_dtype = str(vc.get("kv_cache_dtype") or "auto")
    if kv_dtype != "auto":
        cmd.extend(["--kv-cache-dtype", kv_dtype])
    idx_dtype = vc.get("indexer_kv_dtype")
    if idx_dtype:
        cmd.extend(["--attention-config.indexer_kv_dtype", str(idx_dtype)])
    if vc.get("enable_mtp", True):
        spec_cfg = json.dumps(
            {
                "method": "mtp",
                "num_speculative_tokens": int(vc.get("num_speculative_tokens", 3)),
                "index_share_for_mtp_iteration": True,
            },
            separators=(",", ":"),
        )
        cmd.extend(["--speculative-config", spec_cfg])

    return cmd


# ---------------------------------------------------------------------------
# CLI Entrypoint (consumed by bootstrap_colab_qwen4_35b.sh)
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B-OBLITERATED Colab GPU profiler & weight stager")
    p.add_argument("--detect-gpu", action="store_true", help="Detect GPU profile and exit.")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p.add_argument("--engine", default=os.environ.get("QWEN_ENGINE", "auto"), help="auto | llama_cpp | vllm")
    p.add_argument("--quant", default=os.environ.get("QWEN_QUANT", "auto"), help="auto | Q4_K_M | Q8_0 | BF16")
    p.add_argument("--repo-id", default=os.environ.get("QWEN_MODEL_ID", DEFAULT_MODEL_REPO_ID))
    p.add_argument("--local-root", type=Path, default=Path("/content/models"))
    p.add_argument("--drive-root", type=Path, default=None)
    p.add_argument("--direct-nvme", action="store_true")
    p.add_argument("--allow-t4-experimental", action="store_true")
    p.add_argument("--build-cmd", action="store_true", help="Print engine launch argv as JSON array.")
    p.add_argument("--engine-bin", default="llama-server")
    p.add_argument("--model-path", default="")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--step-down", action="store_true", help="Apply one OOM step-down to llama_cpp profile.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[qwen-weights] %(message)s", stream=sys.stderr)
    args = _build_parser().parse_args(argv)

    profile = detect_qwen4_gpu_profile(
        requested_engine=args.engine,
        requested_quant=args.quant,
        allow_t4_experimental=True if args.allow_t4_experimental else None,
    )
    if args.step_down:
        profile = step_down_llama_profile(profile)

    if args.detect_gpu:
        print(json.dumps(profile, indent=2) if args.json else profile["reason"])
        return 0 if profile["supported"] else 2

    if args.build_cmd:
        if not args.model_path:
            print("--model-path is required with --build-cmd", file=sys.stderr)
            return 2
        if profile["engine"] == "vllm":
            cmd = build_vllm_serve_cmd(
                vllm_bin=args.engine_bin,
                model_path=args.model_path,
                profile=profile,
                host=args.host,
                port=args.port,
                served_model_name=args.repo_id,
            )
        else:
            cmd = build_llama_server_cmd(
                llama_server_bin=args.engine_bin,
                model_path=args.model_path,
                profile=profile,
                host=args.host,
                port=args.port,
            )
        print(json.dumps(cmd))
        return 0

    if not profile["supported"]:
        print(profile["reason"], file=sys.stderr)
        return 2

    result = stage_qwen4_weights(
        profile=profile,
        repo_id=args.repo_id,
        local_root=args.local_root,
        drive_root=args.drive_root,
        direct_nvme=args.direct_nvme,
    )
    if args.json:
        print(json.dumps(result))
    else:
        print(result["model_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
