#!/usr/bin/env python3
"""
1-Command Coding Agent Harness Launcher for Qwen4-35B-A3B-OBLITERATED on Colab (`qwen_agent.py`).

Makes all three coding-agent CLIs work seamlessly against your headless Google Colab Qwen4-35B
endpoint (shared `router.py` URL, Cloudflare tunnel URL, or auto-discovered from `--session`):

  1. Pi (`@earendil-works/pi-coding-agent`) — <1K prompt, OBLITERATUS per-thinking sampling, fastest
  2. OpenCode (`opencode-ai`)               — batteries-included open-weight agent (TUI + headless)
  3. Claude Code (`@anthropic-ai/claude-code`) — native `/v1/messages` + `/v1/messages/count_tokens`

Examples:
  # Check all 3 installed harnesses (+ optionally probe live Qwen4 endpoint):
  python scripts/qwen_agent.py doctor --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"

  # Configure Pi (~/.pi/agent/models.json) & OpenCode (~/.config/opencode/opencode.json) at once:
  python scripts/qwen_agent.py setup-all --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"

  # Launch interactive or headless (--prompt) coding agent:
  python scripts/qwen_agent.py pi       --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"
  python scripts/qwen_agent.py opencode --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"
  python scripts/qwen_agent.py claude   --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MODEL = "qwen4-35b"
REPO_ROOT = Path(__file__).resolve().parents[1]

HARNESS_INSTALL_HINTS: Dict[str, str] = {
    "pi": "npm install -g @earendil-works/pi-coding-agent",
    "opencode": "npm install -g opencode-ai",
    "claude": "npm install -g @anthropic-ai/claude-code",
}


def resolve_pi_models_path() -> Path:
    agent_dir = (os.environ.get("PI_CODING_AGENT_DIR") or "").strip()
    if agent_dir:
        return Path(agent_dir) / "models.json"
    return Path.home() / ".pi" / "agent" / "models.json"


def resolve_opencode_config_path() -> Path:
    explicit = (os.environ.get("OPENCODE_CONFIG") or "").strip()
    if explicit:
        return Path(explicit)
    return Path.home() / ".config" / "opencode" / "opencode.json"


def build_claude_code_env(
    *,
    base_url: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    context_limit: int = 131072,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build environment variables routing Claude Code + subagents/compaction to Qwen4-35B."""
    clean_url = base_url.strip().rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3]
    ctx = max(8192, int(context_limit))
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        {
            "ANTHROPIC_BASE_URL": clean_url,
            "ANTHROPIC_AUTH_TOKEN": api_key,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx),
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(ctx),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }
    )
    if ctx < 1_000_000:
        env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] = "1"
    return env


def build_pi_provider_entry(
    *,
    base_url: str,
    model: str = DEFAULT_MODEL,
    context_limit: int = 131072,
    output_limit: int = 16384,
    multimodal: bool = False,
) -> Dict[str, Any]:
    """Build a Pi 1.9+ `~/.pi/agent/models.json` provider block with verified OBLITERATUS sampling."""
    clean_url = base_url.strip().rstrip("/")
    if not clean_url.endswith("/v1"):
        clean_url = f"{clean_url}/v1"
    return {
        "baseUrl": clean_url,
        "api": "openai-completions",
        "apiKey": "$QWEN_API_KEY",
        "models": [
            {
                "id": model,
                "name": "Qwen4-35B-A3B-OBLITERATED (Colab)",
                "reasoning": True,
                "input": ["text", "image"] if multimodal else ["text"],
                "contextWindow": int(context_limit),
                "maxTokens": int(output_limit),
                "thinkingLevelMap": {
                    "minimal": None,
                    "low": "low",
                    "medium": "high",
                    "high": "high",
                    "xhigh": "xhigh",
                },
                "samplingParams": {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "min_p": 0.05,
                    "top_k": 20,
                    "presence_penalty": 0.25,
                },
                "samplingParamsByThinkingLevel": {
                    "off": {
                        "temperature": 0.7,
                        "top_p": 0.80,
                        "top_k": 20,
                        "min_p": 0.0,
                        "presence_penalty": 1.5,
                    }
                },
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            }
        ],
    }


def build_opencode_config(
    *,
    base_url: str,
    model: str = DEFAULT_MODEL,
    context_limit: int = 131072,
    output_limit: int = 16384,
    multimodal: bool = False,
) -> Dict[str, Any]:
    """Build an OpenCode `opencode.json` pointing at your Qwen4-35B Colab endpoint."""
    clean_url = base_url.strip().rstrip("/")
    if not clean_url.endswith("/v1"):
        clean_url = f"{clean_url}/v1"
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "qwen4-colab": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Qwen4-35B-OBLITERATED (Colab)",
                "options": {
                    "baseURL": clean_url,
                    "apiKey": "{env:QWEN_API_KEY}",
                },
                "models": {
                    model: {
                        "name": "Qwen4-35B-A3B-OBLITERATED",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": True,
                        "interleaved": {"field": "reasoning_content"},
                        "modalities": {
                            "input": ["text", "image"] if multimodal else ["text"],
                            "output": ["text"],
                        },
                        "limit": {
                            "context": int(context_limit),
                            "output": int(output_limit),
                        },
                        "options": {
                            "temperature": 0.7,
                            "top_p": 0.95,
                        },
                        "variants": {
                            "low": {"reasoningEffort": "low"},
                            "medium": {"reasoningEffort": "medium"},
                            "high": {"reasoningEffort": "high"},
                        },
                    }
                },
            }
        },
        "model": f"qwen4-colab/{model}",
        "small_model": f"qwen4-colab/{model}",
    }


def merge_pi_models_file(models_path: Path, provider_entry: Dict[str, Any]) -> Path:
    """Safely upsert `providers.qwen4-colab` into `~/.pi/agent/models.json` preserving other providers."""
    models_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    if models_path.is_file():
        try:
            loaded = json.loads(models_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    existing.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
    providers = existing.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    providers["qwen4-colab"] = provider_entry
    existing["providers"] = providers
    models_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return models_path


def merge_opencode_config_file(config_path: Path, opencode_cfg: Dict[str, Any]) -> Path:
    """Safely upsert `provider.qwen4-colab` into an OpenCode config file preserving other providers."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    existing.setdefault("$schema", opencode_cfg["$schema"])
    providers = existing.get("provider")
    if not isinstance(providers, dict):
        providers = {}
    providers["qwen4-colab"] = opencode_cfg["provider"]["qwen4-colab"]
    existing["provider"] = providers
    existing["model"] = opencode_cfg["model"]
    existing["small_model"] = opencode_cfg["small_model"]
    config_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return config_path


def resolve_session_url(
    session: str,
    *,
    account: Optional[str] = None,
    egress_file: Optional[Path] = None,
    colab_home_root: Optional[Path] = None,
    colab_bin: Optional[str] = None,
) -> str:
    """Resolve the live public HTTPS URL of a running headless Colab session via `QwenColabFleetManager`."""
    colab_dir = REPO_ROOT / "scripts" / "colab"
    if str(colab_dir) not in sys.path:
        sys.path.insert(0, str(colab_dir))
    from qwen_colab_fleet import QwenColabFleetManager  # noqa: E402

    mgr = QwenColabFleetManager(
        colab_bin=colab_bin,
        account=account,
        egress_file=egress_file,
        colab_home_root=colab_home_root,
    )
    st = mgr.get_status(session)
    bridge = (st.get("remote") or {}).get("bridge") or {}
    url = str(bridge.get("public_url") or "").strip()
    if not url:
        raise RuntimeError(
            f"Colab session '{session}' has no active public_url yet (status={st.get('colab_status_rc')})."
        )
    return url


def probe_harness_binary(name: str) -> Dict[str, Any]:
    exe = shutil.which(name)
    if not exe:
        return {"installed": False, "path": None, "version": None, "install": HARNESS_INSTALL_HINTS[name]}
    ver = None
    try:
        res = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10, check=False)
        out = (res.stdout or res.stderr or "").strip().splitlines()
        ver = out[0].strip() if out else None
    except Exception as exc:
        ver = f"probe_error: {exc}"
    return {"installed": True, "path": exe, "version": ver}


def probe_endpoint(base_url: str, api_key: str) -> Tuple[bool, Dict[str, Any]]:
    clean = base_url.strip().rstrip("/")
    root = clean[:-3] if clean.endswith("/v1") else clean
    headers: Dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    result: Dict[str, Any] = {"base_url": root}
    try:
        req = urllib.request.Request(f"{root}/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [str(m.get("id")) for m in (body.get("data") or []) if isinstance(m, dict) and m.get("id")]
            result["models_http"] = int(resp.status)
            result["models"] = models
            return True, result
    except urllib.error.HTTPError as he:
        result["models_http"] = int(he.code)
        result["error"] = he.read().decode("utf-8", errors="replace")[:200]
        return False, result
    except Exception as exc:
        result["error"] = str(exc)
        return False, result


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Launch Pi, OpenCode, or Claude Code backed by Colab Qwen4-35B")
    p.add_argument(
        "harness",
        choices=("pi", "opencode", "claude", "setup-all", "doctor"),
        help="Harness to launch (`pi`, `opencode`, `claude`), or `setup-all` / `doctor`.",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("QWEN_ROUTER_URL") or os.environ.get("QWEN_PUBLIC_URL") or "",
        help="Router or Cloudflare tunnel URL (e.g. https://qwen.yourdomain.com).",
    )
    p.add_argument(
        "--session",
        default="",
        help="Optional running Colab session name (e.g. qwen4-01) to auto-resolve --base-url.",
    )
    p.add_argument("--account", default=os.environ.get("COLAB_ACCOUNT", ""))
    p.add_argument("--egress-file", type=Path, default=None)
    p.add_argument("--colab-home-root", type=Path, default=None)
    p.add_argument("--colab-bin", default=None)
    p.add_argument(
        "--api-key",
        default=os.environ.get("QWEN_API_KEY") or os.environ.get("QWEN_CLIENT_API_KEY", "").split(",")[0].strip(),
        help="API key for the Qwen4 endpoint.",
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default="", help="Optional one-shot headless coding prompt.")
    p.add_argument("--thinking", default="", help="Optional thinking effort (off/low/medium/high/xhigh).")
    p.add_argument("--bare", action="store_true", help="Claude Code only: skip keychain OAuth/hooks (`--bare`).")
    p.add_argument(
        "--project-config",
        action="store_true",
        help="OpenCode only: write `./opencode.json` in --cwd instead of global ~/.config/opencode/opencode.json.",
    )
    p.add_argument("--multimodal", action="store_true", help="Enable image input (for vLLM BF16 nodes).")
    p.add_argument("--context-limit", type=int, default=131072)
    p.add_argument("--output-limit", type=int, default=16384)
    p.add_argument("--write-config-only", action="store_true", help="Print config JSON without executing harness.")
    p.add_argument("--cwd", type=Path, default=Path.cwd())

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        known_argv = raw_argv[:sep_idx]
        extra_args: List[str] = raw_argv[sep_idx + 1 :]
    else:
        known_argv = raw_argv
        extra_args = []
    args = p.parse_args(known_argv)

    base_url = str(args.base_url or "").strip()
    if not base_url and args.session:
        base_url = resolve_session_url(
            args.session,
            account=args.account or None,
            egress_file=args.egress_file,
            colab_home_root=args.colab_home_root,
            colab_bin=args.colab_bin,
        )

    pi_models_file = resolve_pi_models_path()
    opencode_global_file = resolve_opencode_config_path()

    if args.harness == "doctor":
        report: Dict[str, Any] = {
            "harnesses": {name: probe_harness_binary(name) for name in ("pi", "opencode", "claude")},
            "pi_models_file": str(pi_models_file),
            "pi_models_configured": pi_models_file.is_file(),
            "opencode_global_config": str(opencode_global_file),
            "opencode_global_configured": opencode_global_file.is_file(),
        }
        if base_url:
            ok, ep = probe_endpoint(base_url, args.api_key)
            report["endpoint"] = {"ok": ok, **ep}
        all_installed = all(v["installed"] for v in report["harnesses"].values())
        report["all_harnesses_installed"] = all_installed
        print(json.dumps(report, indent=2))
        return 0 if all_installed else 1

    if not base_url:
        print("ERROR: pass --base-url, --session <name>, or set QWEN_ROUTER_URL / QWEN_PUBLIC_URL.", file=sys.stderr)
        return 2
    if not args.api_key and args.harness != "setup-all":
        print("ERROR: pass --api-key (or set QWEN_API_KEY).", file=sys.stderr)
        return 2

    if args.harness == "setup-all":
        pi_entry = build_pi_provider_entry(
            base_url=base_url,
            model=args.model,
            context_limit=args.context_limit,
            output_limit=args.output_limit,
            multimodal=args.multimodal,
        )
        oc_cfg = build_opencode_config(
            base_url=base_url,
            model=args.model,
            context_limit=args.context_limit,
            output_limit=args.output_limit,
            multimodal=args.multimodal,
        )
        pi_path = merge_pi_models_file(pi_models_file, pi_entry)
        oc_path = merge_opencode_config_file(opencode_global_file, oc_cfg)
        claude_env = build_claude_code_env(
            base_url=base_url,
            api_key=args.api_key or "$QWEN_API_KEY",
            model=args.model,
            context_limit=args.context_limit,
            base_env={},
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "pi_models_json": str(pi_path),
                    "opencode_json": str(oc_path),
                    "claude_env": claude_env,
                    "commands": {
                        "pi": f"pi --provider qwen4-colab --model {args.model}",
                        "opencode": f"opencode -m qwen4-colab/{args.model}",
                        "claude": f"python scripts/qwen_agent.py claude --base-url {base_url}",
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.harness == "claude":
        env = build_claude_code_env(
            base_url=base_url,
            api_key=args.api_key,
            model=args.model,
            context_limit=args.context_limit,
        )
        thinking = (args.thinking or "").strip().lower()
        if thinking == "off":
            env["MAX_THINKING_TOKENS"] = "0"
        if args.write_config_only:
            shown = {k: v for k, v in env.items() if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "MAX_THINKING_"))}
            print(json.dumps(shown, indent=2))
            return 0
        exe = shutil.which("claude")
        if not exe:
            print(f"ERROR: `claude` CLI not found. Install: {HARNESS_INSTALL_HINTS['claude']}", file=sys.stderr)
            return 1
        cmd = [exe, "--exclude-dynamic-system-prompt-sections", "--model", args.model]
        if args.bare:
            cmd.append("--bare")
        if thinking in ("low", "medium", "high", "xhigh", "max"):
            cmd.extend(["--effort", thinking])
        elif thinking == "minimal":
            cmd.extend(["--effort", "low"])
        if args.prompt:
            cmd.extend(["-p", args.prompt])
        cmd.extend(extra_args)
        return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)

    if args.harness == "pi":
        provider_entry = build_pi_provider_entry(
            base_url=base_url,
            model=args.model,
            context_limit=args.context_limit,
            output_limit=args.output_limit,
            multimodal=args.multimodal,
        )
        if args.write_config_only:
            print(json.dumps({"$schema": "https://pi.dev/schemas/models.schema.json", "providers": {"qwen4-colab": provider_entry}}, indent=2))
            return 0
        models_path = merge_pi_models_file(pi_models_file, provider_entry)
        exe = shutil.which("pi")
        if not exe:
            print(f"Updated {models_path}. Install Pi: {HARNESS_INSTALL_HINTS['pi']}", file=sys.stderr)
            return 1
        env = dict(os.environ)
        env["QWEN_API_KEY"] = args.api_key
        cmd = [exe, "--provider", "qwen4-colab", "--model", args.model]
        if args.thinking:
            cmd.extend(["--thinking", args.thinking])
        if args.prompt:
            cmd.extend(["-p", args.prompt])
        cmd.extend(extra_args)
        return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)

    # OpenCode path
    cfg = build_opencode_config(
        base_url=base_url,
        model=args.model,
        context_limit=args.context_limit,
        output_limit=args.output_limit,
        multimodal=args.multimodal,
    )
    if args.write_config_only:
        print(json.dumps(cfg, indent=2))
        return 0
    target_oc_path = (Path(args.cwd) / "opencode.json") if args.project_config else opencode_global_file
    cfg_path = merge_opencode_config_file(target_oc_path, cfg)
    exe = shutil.which("opencode")
    if not exe:
        print(f"Wrote {cfg_path}. Install OpenCode: {HARNESS_INSTALL_HINTS['opencode']}", file=sys.stderr)
        return 1
    env = dict(os.environ)
    env["QWEN_API_KEY"] = args.api_key
    thinking = (args.thinking or "").strip().lower()
    if args.prompt:
        cmd = [exe, "run", "-m", f"qwen4-colab/{args.model}"]
        if thinking in ("low", "medium", "high"):
            cmd.extend(["--variant", thinking])
        elif thinking in ("xhigh", "max"):
            cmd.extend(["--variant", "high"])
        if thinking != "off":
            cmd.append("--thinking")
        cmd.append(args.prompt)
    else:
        cmd = [exe, "-m", f"qwen4-colab/{args.model}"]
    cmd.extend(extra_args)
    return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
