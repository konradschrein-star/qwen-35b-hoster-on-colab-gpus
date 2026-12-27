"""Unit tests for GPU tier profiling, GGUF/safetensors integrity, selective staging & engine argv builders."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "services" / "qwen-colab-worker"))

from qwen_weights import (  # noqa: E402
    DEFAULT_MODEL_REPO_ID,
    PLE_CPU_OVERRIDE,
    build_llama_server_cmd,
    build_vllm_serve_cmd,
    detect_qwen4_gpu_profile,
    gguf_file_problem,
    safetensors_file_problem,
    stage_qwen4_weights,
    step_down_llama_profile,
    verify_bf16_dir,
)


def _write_valid_gguf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # GGUF v3 header: magic, version, n_tensors=882, n_kv=60 + padding
    hdr = struct.pack("<4sIQQ", b"GGUF", 3, 882, 60) + b"\x00" * 64
    path.write_bytes(hdr)


def _write_valid_safetensors(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 8)


def test_gpu_profiles_cover_every_colab_tier() -> None:
    g4 = detect_qwen4_gpu_profile(gpu_name="NVIDIA RTX PRO 6000 Blackwell", vram_gb=95.5, compute_capability=(12, 0), host_ram_gb=170.0, free_disk_gb=190.0)
    assert g4["supported"] is True
    assert g4["tier_id"] == "g4_blackwell_96gb"
    assert g4["engine"] == "llama_cpp"
    assert g4["quant"] == "Q8_0"
    assert g4["llama_cpp"]["ncmoe"] == 0
    assert g4["llama_cpp"]["ctx_size"] == 262144
    assert g4["vllm"]["supported"] is True

    g4_vllm = detect_qwen4_gpu_profile(requested_engine="vllm", gpu_name="NVIDIA RTX PRO 6000 Blackwell", vram_gb=95.5, compute_capability=(12, 0), host_ram_gb=170.0, free_disk_gb=190.0)
    assert g4_vllm["supported"] is True
    assert g4_vllm["engine"] == "vllm"
    assert g4_vllm["quant"] == "BF16"
    assert g4_vllm["vllm"]["kv_cache_dtype"] == "nvfp4"
    assert g4_vllm["vllm"]["indexer_kv_dtype"] == "fp8"

    h100 = detect_qwen4_gpu_profile(gpu_name="NVIDIA H100 80GB HBM3", vram_gb=79.2, compute_capability=(9, 0), host_ram_gb=167.0, free_disk_gb=190.0)
    assert h100["supported"] is True
    assert h100["tier_id"] == "h100_80gb"
    assert h100["quant"] == "Q8_0"

    a100_80_vllm = detect_qwen4_gpu_profile(requested_engine="vllm", gpu_name="NVIDIA A100-SXM4-80GB", vram_gb=79.2, compute_capability=(8, 0), host_ram_gb=167.0, free_disk_gb=190.0)
    assert a100_80_vllm["supported"] is True
    assert a100_80_vllm["vllm"]["kv_cache_dtype"] == "auto"  # Ampere does not support nvfp4 KV

    a100_40 = detect_qwen4_gpu_profile(gpu_name="NVIDIA A100-SXM4-40GB", vram_gb=39.56, compute_capability=(8, 0), host_ram_gb=83.5, free_disk_gb=160.0)
    assert a100_40["supported"] is True
    assert a100_40["tier_id"] == "a100_40gb"
    assert a100_40["quant"] == "Q4_K_M"
    assert a100_40["llama_cpp"]["ncmoe"] == 0
    assert a100_40["llama_cpp"]["ctx_size"] == 131072

    l4 = detect_qwen4_gpu_profile(gpu_name="NVIDIA L4", vram_gb=22.03, compute_capability=(8, 9), host_ram_gb=53.0, free_disk_gb=100.0)
    assert l4["supported"] is True
    assert l4["tier_id"] == "l4_24gb"
    assert l4["quant"] == "Q4_K_M"
    assert l4["llama_cpp"]["ncmoe"] == 16
    assert l4["llama_cpp"]["lazy_mode"] == "on"
    assert l4["llama_cpp"]["offload_ple_cpu"] is True

    # vLLM rejected on L4 with helpful message
    l4_vllm = detect_qwen4_gpu_profile(requested_engine="vllm", gpu_name="NVIDIA L4", vram_gb=22.03, compute_capability=(8, 9))
    assert l4_vllm["supported"] is False
    assert "llama_cpp" in l4_vllm["reason"]

    # T4 refused by default, allowed with ALLOW_T4_EXPERIMENTAL=1 on High-RAM T4, refused on 12GB RAM T4
    t4_default = detect_qwen4_gpu_profile(gpu_name="Tesla T4", vram_gb=15.0, compute_capability=(7, 5), host_ram_gb=51.0, allow_t4_experimental=False)
    assert t4_default["supported"] is False

    t4_low_ram = detect_qwen4_gpu_profile(gpu_name="Tesla T4", vram_gb=15.0, compute_capability=(7, 5), host_ram_gb=12.7, allow_t4_experimental=True)
    assert t4_low_ram["supported"] is False

    t4_high_ram = detect_qwen4_gpu_profile(gpu_name="Tesla T4", vram_gb=15.0, compute_capability=(7, 5), host_ram_gb=51.0, allow_t4_experimental=True)
    assert t4_high_ram["supported"] is True
    assert t4_high_ram["tier_id"] == "t4_experimental"
    assert t4_high_ram["llama_cpp"]["ncmoe"] == 24
    assert t4_high_ram["llama_cpp"]["ctx_size"] == 131072


def test_step_down_llama_profile_escalates_ncmoe_and_cuts_ctx() -> None:
    l4 = detect_qwen4_gpu_profile(gpu_name="NVIDIA L4", vram_gb=22.03, compute_capability=(8, 9), host_ram_gb=53.0)
    stepped = step_down_llama_profile(l4)
    assert stepped["llama_cpp"]["ncmoe"] == l4["llama_cpp"]["ncmoe"] + 8
    assert stepped["llama_cpp"]["ctx_size"] == l4["llama_cpp"]["ctx_size"] // 2
    assert stepped["llama_cpp"]["enable_mtp"] is False


def test_gguf_and_safetensors_integrity_validation(tmp_path: Path) -> None:
    good_gguf = tmp_path / "good.gguf"
    _write_valid_gguf(good_gguf)
    assert gguf_file_problem(good_gguf) is None

    bad_gguf = tmp_path / "bad.gguf"
    bad_gguf.write_bytes(b"NOPE" + b"\x00" * 30)
    assert "Invalid GGUF magic" in (gguf_file_problem(bad_gguf) or "")

    good_st = tmp_path / "model-00001-of-00001.safetensors"
    _write_valid_safetensors(good_st)
    assert safetensors_file_problem(good_st) is None

    # Truncated safetensors tensor bounds caught
    trunc_st = tmp_path / "trunc.safetensors"
    header = {"w": {"dtype": "BF16", "shape": [100], "data_offsets": [0, 9999]}}
    raw = json.dumps(header).encode("utf-8")
    trunc_st.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 4)
    assert "Out-of-bounds" in (safetensors_file_problem(trunc_st) or "")

    # verify_bf16_dir checks config + index + shards
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text("{}", encoding="utf-8")
    (bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "shard1.safetensors"}}), encoding="utf-8"
    )
    _write_valid_safetensors(bf16_dir / "shard1.safetensors")
    assert verify_bf16_dir(bf16_dir) == []


def test_selective_staging_downloads_only_single_gguf_or_ignores_ggufs_for_vllm(tmp_path: Path) -> None:
    # 1. llama_cpp downloads ONLY Q4_K_M GGUF
    dl_calls: list[dict] = []

    def fake_hf_dl(**kwargs):
        dl_calls.append(kwargs)
        dest = Path(kwargs["local_dir"]) / kwargs["filename"]
        _write_valid_gguf(dest)
        return str(dest)

    l4 = detect_qwen4_gpu_profile(gpu_name="NVIDIA L4", vram_gb=22.03, compute_capability=(8, 9), host_ram_gb=53.0)
    res = stage_qwen4_weights(
        profile=l4,
        local_root=tmp_path / "models",
        direct_nvme=True,
        enforce_min_bytes=False,
        hf_hub_download_fn=fake_hf_dl,
    )
    assert res["engine"] == "llama_cpp"
    assert res["quant"] == "Q4_K_M"
    assert len(dl_calls) == 1
    assert dl_calls[0]["filename"] == "gguf/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"

    # 2. vLLM ignores gguf/* so it never downloads 206 GB
    snap_calls: list[dict] = []

    def fake_snap(**kwargs):
        snap_calls.append(kwargs)
        d = Path(kwargs["local_dir"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
        )
        _write_valid_safetensors(d / "model-00001-of-00001.safetensors")
        return str(d)

    g4_vllm = detect_qwen4_gpu_profile(
        requested_engine="vllm",
        gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        vram_gb=95.5,
        compute_capability=(12, 0),
        host_ram_gb=170.0,
        free_disk_gb=200.0,
    )
    # Ensure free_disk check passes in temp dir if small disk by monkeypatching or asserting on mock
    import qwen_weights

    orig_probe_disk = qwen_weights.probe_free_disk_gb
    qwen_weights.probe_free_disk_gb = lambda _p=Path("/content"): 200.0
    try:
        res_vllm = stage_qwen4_weights(
            profile=g4_vllm,
            local_root=tmp_path / "models_vllm",
            direct_nvme=True,
            snapshot_download_fn=fake_snap,
        )
    finally:
        qwen_weights.probe_free_disk_gb = orig_probe_disk

    assert res_vllm["engine"] == "vllm"
    assert len(snap_calls) == 1
    assert "gguf/*" in snap_calls[0]["ignore_patterns"]

    # 3. vLLM stages from pre-cached Google Drive BF16 directory with zero HF download
    drive_root = tmp_path / "drive_models"
    drive_bf16 = drive_root / "Qwen4-35B-A3B-OBLITERATED-BF16"
    drive_bf16.mkdir(parents=True)
    (drive_bf16 / "config.json").write_text("{}", encoding="utf-8")
    (drive_bf16 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    _write_valid_safetensors(drive_bf16 / "model-00001-of-00001.safetensors")

    qwen_weights.probe_free_disk_gb = lambda _p=Path("/content"): 200.0
    try:
        res_drive = stage_qwen4_weights(
            profile=g4_vllm,
            local_root=tmp_path / "nvme_from_drive",
            drive_root=drive_root,
            direct_nvme=False,
            snapshot_download_fn=lambda **_: (_ for _ in ()).throw(AssertionError("Should not download from HF")),
        )
    finally:
        qwen_weights.probe_free_disk_gb = orig_probe_disk

    assert res_drive["source"] == "drive_staged_to_nvme"
    assert Path(res_drive["model_path"], "model-00001-of-00001.safetensors").is_file()


def test_engine_command_builders_emit_exact_verified_flags_and_zero_secrets() -> None:
    l4 = detect_qwen4_gpu_profile(gpu_name="NVIDIA L4", vram_gb=22.03, compute_capability=(8, 9), host_ram_gb=53.0)
    cmd = build_llama_server_cmd(llama_server_bin="/opt/llama-cpp/llama-server", model_path="/content/m.gguf", profile=l4)
    assert "-ot" in cmd and PLE_CPU_OVERRIDE in cmd
    assert "-ncmoe" in cmd and "16" in cmd
    assert "--flash-attn" in cmd and "on" in cmd
    assert "--jinja" in cmd
    assert "--reasoning-format" in cmd and "deepseek" in cmd
    assert "--temp" in cmd and "0.6" in cmd
    assert "--min-p" in cmd and "0.05" in cmd
    assert "--top-k" in cmd and "20" in cmd
    assert "--repeat-penalty" in cmd and "1.05" in cmd
    assert "--repeat-last-n" in cmd and "128" in cmd
    assert "--presence-penalty" in cmd and "0.25" in cmd
    assert "--dry-multiplier" in cmd and "0.5" in cmd
    assert "--dry-base" in cmd and "1.75" in cmd
    assert "--dry-allowed-length" in cmd and "4" in cmd
    assert "--dry-penalty-last-n" in cmd and "2048" in cmd
    assert "--api-key" not in cmd  # API key passed strictly via LLAMA_API_KEY env var

    g4_vllm = detect_qwen4_gpu_profile(
        requested_engine="vllm",
        gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        vram_gb=95.5,
        compute_capability=(12, 0),
        host_ram_gb=170.0,
        free_disk_gb=200.0,
    )
    vcmd = build_vllm_serve_cmd(vllm_bin="/opt/qwen4-vllm-venv/bin/vllm", model_path="/content/bf16", profile=g4_vllm)
    assert vcmd[:3] == ["/opt/qwen4-vllm-venv/bin/vllm", "serve", "/content/bf16"]
    assert "--tool-call-parser" in vcmd and "qwen4" in vcmd
    assert "--reasoning-parser" in vcmd and "qwen4" in vcmd
    assert "--kv-cache-dtype" in vcmd and "nvfp4" in vcmd
    assert "--attention-config.indexer_kv_dtype" in vcmd and "fp8" in vcmd
    assert "--speculative-config" in vcmd
    assert DEFAULT_MODEL_REPO_ID in vcmd
    assert "--api-key" not in vcmd  # API key passed strictly via VLLM_API_KEY env var
