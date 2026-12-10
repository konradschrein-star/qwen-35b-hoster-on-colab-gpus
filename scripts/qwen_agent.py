#!/usr/bin/env python3
"""
1-Command Coding Agent Harness Launcher for Qwen4-35B-A3B-OBLITERATED on Colab (`qwen_agent.py`).

Connects proper full-tool coding agent CLIs (**Pi**, **OpenCode**, or **Claude Code**) straight
to your headless Google Colab Qwen4-35B endpoint (either a shared `router.py` URL or a direct
Cloudflare tunnel URL) with zero manual environment variable juggling.

Examples:
  # Launch Pi coding agent (minimalist <1K prompt, fastest with Qwen4-35B):
  python scripts/qwen_agent.py pi --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"

  # Launch OpenCode (batteries-included model-agnostic coding agent):
  python scripts/qwen_agent.py opencode --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"

  # Launch Claude Code backed by Qwen4-35B (native /v1/messages, zero proxy):
  python scripts/qwen_agent.py claude --base-url https://your-qwen-url --api-key "$QWEN_API_KEY"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

DEFAULT_MODEL = "qwen4-35b"


def build_claude_code_env(
    *,
    base_url: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build environment variables routing Claude Code + all subagents/compaction to Qwen4-35B."""
    clean_url = base_url.strip().rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3]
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
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }
    )
    return env


def build_pi_provider_entry(
    *,
    base_url: str,
    model: str = DEFAULT_MODEL,
    context_limit: int = 131072,
    output_limit: int = 16384,
) -> Dict[str, object]:
    """Build a `~/.pi/agent/models.json` provider block for Pi coding agent (`openai-completions`)."""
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
                "input": ["text"],
                "contextWindow": int(context_limit),
                "maxTokens": int(output_limit),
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
) -> Dict[str, object]:
    """Build a ready-to-use `opencode.json` pointing OpenCode at your Qwen4-35B Colab endpoint."""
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
                        "limit": {
                            "context": int(context_limit),
                            "output": int(output_limit),
                        },
                    }
                },
            }
        },
        "model": f"qwen4-colab/{model}",
        "small_model": f"qwen4-colab/{model}",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Launch Pi, OpenCode, or Claude Code backed by Colab Qwen4-35B")
    p.add_argument("harness", choices=("pi", "opencode", "claude"), help="Coding agent harness to launch.")
    p.add_argument(
        "--base-url",
        default=os.environ.get("QWEN_ROUTER_URL") or os.environ.get("QWEN_PUBLIC_URL") or "",
        help="Router or Cloudflare tunnel URL (e.g. https://qwen.yourdomain.com).",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("QWEN_API_KEY") or os.environ.get("QWEN_CLIENT_API_KEY", "").split(",")[0].strip(),
        help="API key for the Qwen4 endpoint.",
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default="", help="Optional one-shot headless coding prompt.")
    p.add_argument("--context-limit", type=int, default=131072)
    p.add_argument("--output-limit", type=int, default=16384)
    p.add_argument("--write-config-only", action="store_true", help="Print env/config without executing harness.")
    p.add_argument("--cwd", type=Path, default=Path.cwd())
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Extra flags passed through to the harness after `--`.")
    args = p.parse_args(argv)

    if not args.base_url:
        print("ERROR: pass --base-url (or set QWEN_ROUTER_URL / QWEN_PUBLIC_URL).", file=sys.stderr)
        return 2
    if not args.api_key:
        print("ERROR: pass --api-key (or set QWEN_API_KEY).", file=sys.stderr)
        return 2

    extra_args: List[str] = [a for a in (args.extra or []) if a != "--"]

    if args.harness == "claude":
        env = build_claude_code_env(base_url=args.base_url, api_key=args.api_key, model=args.model)
        if args.write_config_only:
            shown = {k: v for k, v in env.items() if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))}
            print(json.dumps(shown, indent=2))
            return 0
        exe = shutil.which("claude")
        if not exe:
            print("ERROR: `claude` CLI not found in PATH. Install: npm install -g @anthropic-ai/claude-code", file=sys.stderr)
            return 1
        cmd = [exe]
        if args.prompt:
            cmd.extend(["-p", args.prompt])
        cmd.extend(extra_args)
        return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)

    if args.harness == "pi":
        provider_entry = build_pi_provider_entry(
            base_url=args.base_url,
            model=args.model,
            context_limit=args.context_limit,
            output_limit=args.output_limit,
        )
        if args.write_config_only:
            print(json.dumps({"providers": {"qwen4-colab": provider_entry}}, indent=2))
            return 0
        models_path = Path.home() / ".pi" / "agent" / "models.json"
        models_path.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, object] = {}
        if models_path.is_file():
            try:
                loaded = json.loads(models_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        providers = existing.get("providers")
        if not isinstance(providers, dict):
            providers = {}
        providers["qwen4-colab"] = provider_entry
        existing["providers"] = providers
        models_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        exe = shutil.which("pi")
        if not exe:
            print(
                f"Updated {models_path} with provider `qwen4-colab`. Install Pi (`npm install -g @mariozechner/pi-coding-agent`) then run `pi --provider qwen4-colab --model {args.model}`.",
                file=sys.stderr,
            )
            return 1
        env = dict(os.environ)
        env["QWEN_API_KEY"] = args.api_key
        cmd = [exe, "--provider", "qwen4-colab", "--model", args.model]
        if args.prompt:
            cmd.extend(["-p", args.prompt])
        cmd.extend(extra_args)
        return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)

    # OpenCode path
    cfg = build_opencode_config(
        base_url=args.base_url,
        model=args.model,
        context_limit=args.context_limit,
        output_limit=args.output_limit,
    )
    cfg_path = Path(args.cwd) / "opencode.json"
    if args.write_config_only:
        print(json.dumps(cfg, indent=2))
        return 0
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    exe = shutil.which("opencode")
    if not exe:
        print(
            f"Wrote {cfg_path}. Install OpenCode (`npm install -g opencode-ai` or `curl -fsSL https://opencode.ai/install | bash`) then run `opencode`.",
            file=sys.stderr,
        )
        return 1
    env = dict(os.environ)
    env["QWEN_API_KEY"] = args.api_key
    cmd = [exe]
    if args.prompt:
        cmd.extend(["run", args.prompt])
    cmd.extend(extra_args)
    return int(subprocess.run(cmd, cwd=str(args.cwd), env=env).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
