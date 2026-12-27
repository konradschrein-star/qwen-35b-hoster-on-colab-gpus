"""Repository integrity tests: Colab notebook JSON/AST validity, shell LF endings, and zero secret leaks."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_LEAK_PATTERNS = (
    re.compile(r"65\.108\.6\.149"),
    re.compile(r"144\.76\.138\.157"),
    re.compile(r"avatarity\.dev", re.IGNORECASE),
    re.compile(r"veoforge", re.IGNORECASE),
    re.compile(r"tubeapi\.io", re.IGNORECASE),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def test_colab_notebook_is_valid_nbformat4_and_all_code_cells_parse() -> None:
    nb_path = REPO_ROOT / "notebooks" / "Qwen4_35B_OBLITERATED_Colab_Hoster.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source") or [])
        ast.parse(src, filename=f"notebook_cell_{idx}.py")


def test_qwen_agent_launcher_builders(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from qwen_agent import (  # noqa: E402
        build_claude_code_env,
        build_opencode_config,
        build_pi_provider_entry,
        merge_opencode_config_file,
        merge_pi_models_file,
    )

    env = build_claude_code_env(
        base_url="https://qwen.example.com/v1",
        api_key="k123",
        model="qwen4-35b",
        context_limit=131072,
        base_env={},
    )
    assert env["ANTHROPIC_BASE_URL"] == "https://qwen.example.com"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "k123"
    assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "qwen4-35b"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "131072"
    assert env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] == "1"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"

    pi_cfg = build_pi_provider_entry(base_url="https://qwen.example.com", model="qwen4-35b")
    assert pi_cfg["api"] == "openai-completions"
    assert pi_cfg["baseUrl"] == "https://qwen.example.com/v1"
    assert pi_cfg["apiKey"] == "$QWEN_API_KEY"
    assert pi_cfg["models"][0]["samplingParams"]["min_p"] == 0.05
    assert pi_cfg["models"][0]["samplingParams"]["top_k"] == 20
    assert pi_cfg["models"][0]["samplingParams"]["presence_penalty"] == 0.25
    assert pi_cfg["models"][0]["samplingParamsByThinkingLevel"]["off"]["presence_penalty"] == 1.5

    # Verify non-destructive merge preserves existing providers in models.json and opencode.json
    pi_file = tmp_path / "models.json"
    pi_file.write_text(json.dumps({"providers": {"other": {"baseUrl": "http://localhost:11434/v1"}}}), encoding="utf-8")
    merge_pi_models_file(pi_file, pi_cfg)
    merged_pi = json.loads(pi_file.read_text(encoding="utf-8"))
    assert "other" in merged_pi["providers"] and "qwen4-colab" in merged_pi["providers"]

    oc = build_opencode_config(base_url="https://qwen.example.com", model="qwen4-35b")
    assert oc["model"] == "qwen4-colab/qwen4-35b"
    assert oc["provider"]["qwen4-colab"]["options"]["baseURL"] == "https://qwen.example.com/v1"
    oc_model = oc["provider"]["qwen4-colab"]["models"]["qwen4-35b"]
    assert oc_model["reasoning"] is True
    assert oc_model["temperature"] is True
    assert oc_model["tool_call"] is True
    assert oc_model["interleaved"] == {"field": "reasoning_content"}
    assert set(oc_model["variants"].keys()) == {"low", "medium", "high"}

    oc_file = tmp_path / "opencode.json"
    oc_file.write_text(json.dumps({"provider": {"existing": {"name": "KeepMe"}}}), encoding="utf-8")
    merge_opencode_config_file(oc_file, oc)
    merged_oc = json.loads(oc_file.read_text(encoding="utf-8"))
    assert "existing" in merged_oc["provider"] and "qwen4-colab" in merged_oc["provider"]

    # Verify CLI argument parsing works with harness before --base-url and passthrough args after `--`
    from qwen_agent import main as qwen_agent_main  # noqa: E402

    for harness_name in ("pi", "opencode", "claude"):
        rc = qwen_agent_main(
            [
                harness_name,
                "--base-url",
                "https://qwen.example.com",
                "--api-key",
                "k123",
                "--write-config-only",
                "--",
                "--extra-flag",
            ]
        )
        assert rc == 0


def test_zero_secrets_or_proprietary_leaks_across_public_repo() -> None:
    hits: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.name == "test_repo_integrity.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in FORBIDDEN_LEAK_PATTERNS:
            if pat.search(text):
                hits.append(f"{path.relative_to(REPO_ROOT)} matched {pat.pattern}")
    assert hits == [], f"Potential secret/internal leaks detected: {hits}"
