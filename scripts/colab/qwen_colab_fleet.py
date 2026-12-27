"""
Headless `google-colab-cli` Fleet Orchestrator for `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`
(`qwen_colab_fleet.py`).

Provisions, monitors, smoke-tests, and cleanly tears down headless Google Colab
`G4` (RTX PRO 6000 Blackwell 96 GB), `H100` (80 GB), `A100` (80 GB / 40 GB), and
`L4` (24 GB) GPU nodes running `llama-server` (or `vLLM`) + `qwen_bridge.py`.

Works seamlessly in BOTH setups:
  1. Single-user / friend laptop or VPS (no egress proxy file required — uses standard
     `colab auth login` credentials cleanly).
  2. Multi-account fixed-ISP proxy fleet (pass `--account <id>` + `--egress-file <path>`,
     compatible with existing LongCat 1.6 Google Colab Ultra accounts; uses `qwen4-*`
     session prefixes so Qwen4 and LongCat sessions NEVER interfere).

Subcommands:
  * `start`        — `colab new` + bundle upload + bootstrap + launch engine & Cloudflare bridge
  * `status`       — `colab status` + live remote `/tmp/qwen_bridge_status.json`, GPU VRAM, & URL
  * `smoke-chat`   — Send a live OpenAI `/v1/chat/completions` probe on the remote Colab GPU
  * `stop`         — Graceful process shutdown + `colab stop -s <session>` (stops CU burn immediately)
  * `fleet-health` — Structured tier, VRAM, live URL, active slots, and TTL across active sessions
  * `reap`         — Terminate stale, idle, unhealthy, or over-TTL sessions (dry-run supported)
  * `usage`        — Check Colab compute-unit balance & burn rate
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("qwen4.colab_cli_fleet")

_resolved_self = Path(__file__).resolve()
REPO_ROOT = _resolved_self.parents[2] if len(_resolved_self.parents) > 2 else _resolved_self.parent
DEFAULT_WORKER_DIR = REPO_ROOT / "services" / "qwen-colab-worker"
DEFAULT_BOOTSTRAP_SH = REPO_ROOT / "scripts" / "colab" / "bootstrap_colab_qwen4_35b.sh"
DEFAULT_VPS_COLAB_BIN = "/opt/colab-venv/bin/colab"
DEFAULT_SHARED_EGRESS_FILE = Path(
    os.environ.get("GOOGLE_ACCOUNT_EGRESS_FILE", "")
) if os.environ.get("GOOGLE_ACCOUNT_EGRESS_FILE", "").strip() else None
DEFAULT_COLAB_HOME_ROOT = Path(
    os.environ.get("QWEN_COLAB_HOME_ROOT", str(Path.home() / ".config" / "qwen-colab" / "accounts"))
)
DEFAULT_FLEET_STATE_FILE = Path.home() / ".config" / "qwen-colab" / "fleet_state.json"

DEFAULT_MAX_SESSION_TTL_SECONDS = 14400
DEFAULT_UNHEALTHY_UNASSIGN_SECONDS = 600
DEFAULT_MODEL_ID = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

# G4 = RTX PRO 6000 Blackwell (96 GB). L4, H100, G4 are single-shape machines; never send --high-mem for them.
SUPPORTED_COLAB_GPUS = ("G4", "H100", "A100", "L4", "T4")
SINGLE_SHAPE_GPUS = ("L4", "H100", "G4")
DEFAULT_GPU_FALLBACK_ORDER = ("H100", "A100", "L4")

COLAB_LS_LINE_RE = re.compile(r"^\s*\[(?P<session>[A-Za-z0-9._-]+)\]\s+(?P<detail>.+?)\s*$")
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ACCOUNT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]
ProxyProbeFn = Callable[[str, Optional[str]], str]

DEFAULT_PROXY_VERIFY_CACHE_TTL_SECONDS = 300.0
_PROXY_VERIFY_CACHE_LOCK = threading.Lock()
_PROXY_VERIFY_CACHE: Dict[Tuple[str, str, Optional[str], int], Tuple[float, str]] = {}


def clear_proxy_verify_cache() -> None:
    """Clear the process-wide proxy egress verification TTL cache."""
    with _PROXY_VERIFY_CACHE_LOCK:
        _PROXY_VERIFY_CACHE.clear()


def _validate_session_name(session: str) -> str:
    cleaned = (session or "").strip()
    if not SESSION_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid Colab session name '{session}'. Must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$."
        )
    return cleaned


def _safe_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return parsed


def redact_proxy_url(url: str) -> str:
    raw = str(url or "").strip()
    if "@" not in raw or "://" not in raw:
        return raw
    scheme, rest = raw.split("://", 1)
    return f"{scheme}://{rest.rsplit('@', 1)[1]}"


def resolve_account_egress(account: str, egress_file: Optional[Path]) -> Dict[str, Any]:
    """Read an account's optional fixed proxy & expected IP from a shared egress JSON file."""
    cleaned = (account or "").strip()
    if not ACCOUNT_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid Google account id '{account}'.")
    if egress_file is None or not Path(egress_file).is_file():
        return {"account": cleaned, "proxy_url": None, "ip": None}
    path = Path(egress_file)
    data = json.loads(path.read_text(encoding="utf-8"))
    accounts = data.get("accounts") if isinstance(data, dict) else None
    if not isinstance(accounts, dict) or cleaned not in accounts:
        raise KeyError(f"Account '{cleaned}' is not registered in egress file {path}.")
    entry = dict(accounts[cleaned])
    proxy_url = str(entry.get("proxy_url") or entry.get("egress") or "").strip() or None
    entry["account"] = cleaned
    entry["proxy_url"] = proxy_url
    return entry


def parse_colab_usage_output(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "balance_cu": None,
        "usage_rate_cu_hr": None,
        "active_assignments": None,
    }
    if not text:
        return out
    m_bal = re.search(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s+compute\s+units", text, re.IGNORECASE)
    if m_bal:
        out["balance_cu"] = float(m_bal.group(1))
    m_rate = re.search(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", text, re.IGNORECASE)
    if m_rate:
        out["usage_rate_cu_hr"] = float(m_rate.group(1))
    m_ass = re.search(r"Active\s+assignments:\s*(\d+)", text, re.IGNORECASE)
    if m_ass:
        out["active_assignments"] = int(m_ass.group(1))
    return out


def default_colab_bin() -> str:
    env_bin = os.environ.get("COLAB_CLI_BIN", "").strip()
    if env_bin:
        return env_bin
    if os.path.isfile(DEFAULT_VPS_COLAB_BIN) and os.access(DEFAULT_VPS_COLAB_BIN, os.X_OK):
        return DEFAULT_VPS_COLAB_BIN
    found = shutil.which("colab")
    return found or "colab"


def _default_runner(
    cmd: List[str],
    timeout: float,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        start_new_session=hasattr(os, "setsid"),
        check=False,
    )


def _default_proxy_probe(proxy_url: str, expected_ip: Optional[str] = None) -> str:
    res = subprocess.run(
        ["curl", "-fsS", "--max-time", "10", "-x", proxy_url, "https://api.ipify.org"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Proxy check failed via {redact_proxy_url(proxy_url)} "
            f"(curl rc={res.returncode}): {(res.stderr or '').strip()[:160]}"
        )
    ip = (res.stdout or "").strip()
    if not ip:
        raise RuntimeError(f"Proxy probe via {redact_proxy_url(proxy_url)} returned empty IP.")
    if expected_ip and ip != expected_ip:
        raise RuntimeError(
            f"Proxy exit IP mismatch for {redact_proxy_url(proxy_url)}: expected {expected_ip}, got {ip}."
        )
    return ip


def build_worker_bundle_bytes(
    worker_dir: Path = DEFAULT_WORKER_DIR,
    bootstrap_sh: Path = DEFAULT_BOOTSTRAP_SH,
) -> bytes:
    """Create an in-memory `.tar.gz` containing `services/qwen-colab-worker/*.py` and `bootstrap_colab_qwen4_35b.sh`."""
    if not worker_dir.is_dir():
        raise FileNotFoundError(f"Worker directory not found: {worker_dir}")
    if not bootstrap_sh.is_file():
        raise FileNotFoundError(f"Bootstrap script not found: {bootstrap_sh}")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in sorted(worker_dir.iterdir()):
            if item.is_file() and (item.suffix == ".py" or item.name == "requirements.txt"):
                data = item.read_bytes()
                info = tarfile.TarInfo(name=f"services/qwen-colab-worker/{item.name}")
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))

        sh_bytes = bootstrap_sh.read_bytes().replace(b"\r\n", b"\n")
        sh_info = tarfile.TarInfo(name="scripts/colab/bootstrap_colab_qwen4_35b.sh")
        sh_info.size = len(sh_bytes)
        sh_info.mode = 0o755
        tar.addfile(sh_info, io.BytesIO(sh_bytes))

    return buf.getvalue()


@dataclass
class QwenSessionSpec:
    session: str
    gpu: str = "A100"
    high_mem: bool = True
    fallback_gpus: Tuple[str, ...] = DEFAULT_GPU_FALLBACK_ORDER
    gpu_max_rounds: int = 3
    gpu_backoff_base: float = 20.0
    gpu_backoff_max: float = 120.0
    engine: str = "auto"
    quant: str = "auto"
    model_id: str = DEFAULT_MODEL_ID
    api_key: str = ""
    router_url: str = ""
    worker_key: str = ""
    hf_token: Optional[str] = None
    colab_account: Optional[str] = None
    colab_balance_cu: Optional[float] = None
    colab_usage_rate_cu_hr: Optional[float] = None
    enable_cloudflared: bool = True
    cloudflared_token: Optional[str] = None
    public_url: Optional[str] = None
    idle_unassign_seconds: int = 900
    max_session_ttl_seconds: int = DEFAULT_MAX_SESSION_TTL_SECONDS
    unhealthy_unassign_seconds: int = DEFAULT_UNHEALTHY_UNASSIGN_SECONDS
    rclone_models_src: Optional[str] = None
    wait_ready: bool = False
    ready_timeout_seconds: int = 1200

    def __post_init__(self) -> None:
        self.session = _validate_session_name(self.session)
        gpu_norm = self.gpu.strip().upper()
        if gpu_norm not in SUPPORTED_COLAB_GPUS:
            raise ValueError(f"Unsupported GPU '{self.gpu}'. Choose from {SUPPORTED_COLAB_GPUS}")
        self.gpu = gpu_norm
        cleaned_fallbacks: List[str] = []
        for fb in self.fallback_gpus:
            g = fb.strip().upper()
            if g not in SUPPORTED_COLAB_GPUS:
                raise ValueError(f"Unsupported fallback GPU '{fb}'. Choose from {SUPPORTED_COLAB_GPUS}")
            if g != gpu_norm and g not in cleaned_fallbacks:
                cleaned_fallbacks.append(g)
        self.fallback_gpus = tuple(cleaned_fallbacks)
        if self.gpu_max_rounds < 1:
            raise ValueError("gpu_max_rounds must be >= 1")
        if self.gpu_backoff_base < 0 or self.gpu_backoff_max < 0:
            raise ValueError("gpu_backoff_base and gpu_backoff_max must be >= 0")
        if self.idle_unassign_seconds < 0:
            raise ValueError("idle_unassign_seconds must be >= 0")
        if self.max_session_ttl_seconds < 0:
            raise ValueError("max_session_ttl_seconds must be >= 0")
        if self.unhealthy_unassign_seconds < 0:
            raise ValueError("unhealthy_unassign_seconds must be >= 0")
        if self.ready_timeout_seconds < 1:
            raise ValueError("ready_timeout_seconds must be >= 1")
        rurl = (self.router_url or "").strip().rstrip("/")
        if rurl and not rurl.startswith(("http://", "https://")):
            raise ValueError(f"router_url must start with http:// or https:// (got '{rurl}')")
        self.router_url = rurl
        if not self.api_key:
            self.api_key = f"qwen4_{secrets.token_urlsafe(24)}"


class QwenColabFleetManager:
    """Typed orchestrator around `google-colab-cli` for hosting Qwen4-35B on Colab GPUs."""

    def __init__(
        self,
        colab_bin: Optional[str] = None,
        *,
        runner: Optional[SubprocessRunner] = None,
        worker_dir: Path = DEFAULT_WORKER_DIR,
        bootstrap_sh: Path = DEFAULT_BOOTSTRAP_SH,
        state_file: Optional[Path] = None,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        account: Optional[str] = None,
        egress_file: Optional[Path] = None,
        colab_home_root: Optional[Path] = None,
        proxy_probe_fn: Optional[ProxyProbeFn] = None,
        verify_proxy: bool = True,
        proxy_verify_cache_ttl_seconds: float = DEFAULT_PROXY_VERIFY_CACHE_TTL_SECONDS,
    ) -> None:
        self.colab_bin = colab_bin or default_colab_bin()
        self.runner: SubprocessRunner = runner or _default_runner
        self.worker_dir = worker_dir
        self.bootstrap_sh = bootstrap_sh
        self.time_fn = time_fn
        self.sleep_fn = sleep_fn
        self.account = account.strip() if isinstance(account, str) and account.strip() else None
        self.egress_file = Path(egress_file) if egress_file is not None else DEFAULT_SHARED_EGRESS_FILE
        self.colab_home_root = Path(colab_home_root) if colab_home_root is not None else DEFAULT_COLAB_HOME_ROOT
        self.proxy_probe_fn: ProxyProbeFn = proxy_probe_fn or _default_proxy_probe
        self.verify_proxy = verify_proxy
        self.proxy_verify_cache_ttl_seconds = max(0.0, float(proxy_verify_cache_ttl_seconds))
        self.isolated_home: Optional[Path] = None
        self.proxy_url: Optional[str] = None
        self.expected_exit_ip: Optional[str] = None
        self._proxy_verified = False

        if self.account is not None:
            eg = resolve_account_egress(self.account, self.egress_file)
            self.proxy_url = str(eg["proxy_url"]) if eg.get("proxy_url") else None
            raw_ip = eg.get("ip") or eg.get("expected_exit_ip")
            self.expected_exit_ip = str(raw_ip).strip() if raw_ip else None
            custom_home = eg.get("colab_home")
            self.isolated_home = Path(custom_home) if custom_home else (self.colab_home_root / self.account)
            self.isolated_home.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "chmod"):
                try:
                    os.chmod(self.isolated_home, 0o700)
                except OSError:
                    pass
            (self.isolated_home / ".config" / "colab-cli").mkdir(parents=True, exist_ok=True)
            default_acct_state = self.isolated_home / ".config" / "qwen-colab" / "fleet_state.json"
            self.state_file = Path(state_file) if state_file is not None else default_acct_state
        else:
            self.state_file = Path(state_file) if state_file is not None else DEFAULT_FLEET_STATE_FILE

    def _quarantine_corrupt_state(self, reason: str) -> None:
        try:
            if not self.state_file.is_file():
                return
            backup = self.state_file.with_name(f"{self.state_file.name}.corrupt-{int(self.time_fn())}")
            os.replace(self.state_file, backup)
            logger.warning("Quarantined corrupt fleet state (%s): %s -> %s", reason, self.state_file, backup)
        except OSError as exc:
            logger.warning("Failed to quarantine corrupt fleet state %s: %s", self.state_file, exc)

    def _load_state(self) -> Dict[str, Dict[str, Any]]:
        try:
            if not self.state_file.is_file():
                return {}
            text = self.state_file.read_text(encoding="utf-8")
            if not text.strip():
                self._quarantine_corrupt_state("empty file")
                return {}
            raw = json.loads(text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._quarantine_corrupt_state(f"{type(exc).__name__}: {exc}")
            return {}
        if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), dict):
            self._quarantine_corrupt_state("invalid schema")
            return {}
        return {k: dict(v) for k, v in raw["sessions"].items() if isinstance(k, str) and isinstance(v, dict)}

    def _save_state(self, sessions: Dict[str, Dict[str, Any]]) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(f".{self.state_file.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps({"sessions": sessions}, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            logger.debug("Unable to save fleet state %s: %s", self.state_file, exc)

    def _record_session(self, session: str, meta: Dict[str, Any]) -> None:
        state = self._load_state()
        existing = dict(state.get(session) or {})
        now = float(self.time_fn())
        existing.setdefault("created_at", now)
        existing.update(meta)
        existing["updated_at"] = now
        state[session] = existing
        self._save_state(state)

    def _remove_session_record(self, session: str) -> None:
        state = self._load_state()
        if session in state:
            del state[session]
            self._save_state(state)

    def _build_subprocess_env(self) -> Optional[Dict[str, str]]:
        if self.account is None and self.proxy_url is None and self.isolated_home is None:
            return None
        env = dict(os.environ)
        if self.isolated_home is not None:
            env["HOME"] = str(self.isolated_home)
            env["XDG_CONFIG_HOME"] = str(self.isolated_home / ".config")
            env["XDG_CACHE_HOME"] = str(self.isolated_home / ".cache")
        if self.proxy_url:
            for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
                env[k] = self.proxy_url
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
        return env

    def ensure_proxy_egress_verified(self) -> Optional[str]:
        if not self.proxy_url:
            return None
        if self._proxy_verified or not self.verify_proxy:
            return self.expected_exit_ip
        now = float(self.time_fn())
        cache_key = (self.account or "", self.proxy_url, self.expected_exit_ip, id(self.proxy_probe_fn))
        if self.proxy_verify_cache_ttl_seconds > 0.0:
            with _PROXY_VERIFY_CACHE_LOCK:
                cached = _PROXY_VERIFY_CACHE.get(cache_key)
                if cached is not None and cached[0] > now:
                    self._proxy_verified = True
                    return cached[1]
        observed = self.proxy_probe_fn(self.proxy_url, self.expected_exit_ip)
        self._proxy_verified = True
        if self.proxy_verify_cache_ttl_seconds > 0.0:
            with _PROXY_VERIFY_CACHE_LOCK:
                _PROXY_VERIFY_CACHE[cache_key] = (now + self.proxy_verify_cache_ttl_seconds, observed)
        logger.info("Verified account '%s' egress IP %s via %s", self.account, observed, redact_proxy_url(self.proxy_url))
        return observed

    def _run_colab(
        self, args: Sequence[str], *, timeout: float = 300.0, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        self.ensure_proxy_egress_verified()
        cmd = [self.colab_bin, *args]
        env = self._build_subprocess_env()
        try:
            res = self.runner(cmd, timeout, env) if env is not None else self.runner(cmd, timeout)
        except TypeError:
            res = self.runner(cmd, timeout)
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            tail = " ".join(detail[-1200:].split())
            raise RuntimeError(f"colab {' '.join(args[:2])} failed ({res.returncode}): {tail}")
        return res

    def get_usage(self) -> Dict[str, Any]:
        res = self._run_colab(["usage"], timeout=30.0, check=True)
        parsed = parse_colab_usage_output((res.stdout or "") + "\n" + (res.stderr or ""))
        return {
            "account": self.account,
            "proxy": redact_proxy_url(self.proxy_url or ""),
            "home": str(self.isolated_home or Path.home()),
            **parsed,
            "raw": (res.stdout or "").strip(),
        }

    def exec_python(self, session: str, code: str, *, timeout: float = 600.0) -> str:
        fd, tmp_path = tempfile.mkstemp(prefix="qwen4_colab_exec_", suffix=".py")
        cli_timeout = int(max(30, math.ceil(timeout)))
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(code)
            res = self._run_colab(
                ["exec", "-s", session, "--timeout", str(cli_timeout), "-f", tmp_path],
                timeout=float(cli_timeout + 20),
                check=True,
            )
            return (res.stdout or "").strip()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def upload_file(self, session: str, local_path: Path, remote_path: str, *, timeout: float = 300.0) -> None:
        res = self._run_colab(
            ["upload", "-s", session, str(local_path), remote_path], timeout=timeout, check=False
        )
        if res.returncode == 0:
            return
        raw_b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
        script = textwrap.dedent(
            f"""\
            import base64, pathlib
            dst = pathlib.Path({remote_path!r})
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode({raw_b64!r}))
            print("UPLOADED_OK", dst.stat().st_size)
            """
        )
        self.exec_python(session, script, timeout=timeout)

    def start_session(
        self,
        spec: QwenSessionSpec,
        *,
        reuse_existing: bool = True,
        rollback_on_failure: bool = True,
    ) -> Dict[str, Any]:
        """Provision a headless Colab GPU session, upload Qwen4 worker bundle, and launch engine + bridge."""
        already_active = False
        if reuse_existing:
            probe = self._run_colab(["status", "-s", spec.session], timeout=30.0, check=False)
            if probe.returncode == 0 and "not found" not in (probe.stdout + probe.stderr).lower():
                already_active = True
                logger.info("Reusing existing Colab session '%s'", spec.session)

        if self.account and not spec.colab_account:
            spec.colab_account = self.account
        if spec.colab_account and spec.colab_balance_cu is None:
            try:
                usage_info = self.get_usage()
                spec.colab_balance_cu = usage_info.get("balance_cu")
                spec.colab_usage_rate_cu_hr = usage_info.get("usage_rate_cu_hr")
            except Exception as exc:
                logger.debug("Skipping pre-start usage probe: %s", exc)

        active_gpu = spec.gpu
        if not already_active:
            candidates = [spec.gpu, *spec.fallback_gpus]
            last_exc: Optional[Exception] = None
            allocated = False
            for round_idx in range(spec.gpu_max_rounds):
                for idx, candidate_gpu in enumerate(candidates):
                    new_args = ["new", "-s", spec.session, "--gpu", candidate_gpu]
                    if spec.high_mem and candidate_gpu not in SINGLE_SHAPE_GPUS:
                        new_args.append("--high-mem")
                    try:
                        self._run_colab(new_args, timeout=300.0, check=True)
                        active_gpu = candidate_gpu
                        last_exc = None
                        allocated = True
                        break
                    except Exception as exc:
                        last_exc = exc
                        if idx + 1 < len(candidates):
                            logger.warning(
                                "GPU tier '%s' unavailable (round %d/%d: %s); falling back to '%s'...",
                                candidate_gpu,
                                round_idx + 1,
                                spec.gpu_max_rounds,
                                exc,
                                candidates[idx + 1],
                            )
                if allocated:
                    break
                if round_idx + 1 < spec.gpu_max_rounds:
                    delay_s = min(spec.gpu_backoff_max, spec.gpu_backoff_base * (2 ** round_idx))
                    if delay_s > 0:
                        self.sleep_fn(delay_s)
            if last_exc is not None:
                raise last_exc
            spec.gpu = active_gpu

        self._record_session(
            spec.session,
            {
                "gpu": spec.gpu,
                "engine": spec.engine,
                "quant": spec.quant,
                "model_id": spec.model_id,
                "router_url": spec.router_url,
                "idle_unassign_seconds": spec.idle_unassign_seconds,
                "max_session_ttl_seconds": spec.max_session_ttl_seconds,
                "unhealthy_unassign_seconds": spec.unhealthy_unassign_seconds,
                "last_active_at": float(self.time_fn()),
            },
        )

        try:
            bundle_bytes = build_worker_bundle_bytes(self.worker_dir, self.bootstrap_sh)
            with tempfile.NamedTemporaryFile(prefix="qwen4_worker_", suffix=".tar.gz", delete=False) as tf:
                tf.write(bundle_bytes)
                bundle_tmp = Path(tf.name)
            try:
                self.upload_file(spec.session, bundle_tmp, "/content/qwen4_worker.tar.gz", timeout=180.0)
            finally:
                bundle_tmp.unlink(missing_ok=True)

            launch_code = self._build_remote_launch_script(spec)
            # Launch script only extracts the tarball and spawns the detached bootstrap daemon,
            # so keeping timeout <= 180s prevents a wedged Colab kernel from blocking supervisor
            # keepalives (480s) on healthy sibling GPUs.
            launch_out = self.exec_python(spec.session, launch_code, timeout=180.0)

            ready_payload: Dict[str, Any] = {}
            if spec.wait_ready:
                ready_payload = self.wait_remote_ready(
                    spec.session, timeout_seconds=spec.ready_timeout_seconds
                )
        except Exception:
            if not already_active and rollback_on_failure:
                logger.warning(
                    "Session '%s' failed during bootstrap/readiness; rolling back via `colab stop` to avoid CU burn.",
                    spec.session,
                )
                try:
                    self.stop_session(spec.session)
                except Exception as stop_exc:
                    logger.warning("Rollback stop failed for '%s': %s", spec.session, stop_exc)
            raise

        self._record_session(
            spec.session,
            {
                "last_healthy_at": float(self.time_fn()),
                "public_url": ready_payload.get("public_url"),
            },
        )
        return {
            "ok": True,
            "session": spec.session,
            "gpu": spec.gpu,
            "engine": spec.engine,
            "quant": spec.quant,
            "model_id": spec.model_id,
            "api_key": spec.api_key,
            "public_url": ready_payload.get("public_url"),
            "openai_base_url": ready_payload.get("openai_base_url"),
            "reused_session": already_active,
            "launch_output": launch_out,
            "ready": ready_payload,
        }

    @staticmethod
    def _build_remote_launch_script(spec: QwenSessionSpec) -> str:
        allow_t4 = "1" if spec.gpu == "T4" else "0"
        cloudflared_flag = "1" if spec.enable_cloudflared else "0"
        return textwrap.dedent(
            f"""\
            import os, subprocess, tarfile
            from pathlib import Path

            root = Path("/content/qwen4-colab-hoster")
            root.mkdir(parents=True, exist_ok=True)
            with tarfile.open("/content/qwen4_worker.tar.gz", "r:gz") as tar:
                tar.extractall(path=str(root))

            bootstrap = root / "scripts" / "colab" / "bootstrap_colab_qwen4_35b.sh"
            bootstrap.chmod(0o755)

            env = dict(os.environ)
            env.update({{
                "QWEN_MODEL_ID": {spec.model_id!r},
                "QWEN_ENGINE": {spec.engine!r},
                "QWEN_QUANT": {spec.quant!r},
                "QWEN_API_KEY": {spec.api_key!r},
                "QWEN_WORKER_KEY": {spec.worker_key or spec.api_key!r},
                "QWEN_ROUTER_URL": {spec.router_url!r},
                "QWEN_NODE_ID": {spec.session!r},
                "ENABLE_CLOUDFLARED": {cloudflared_flag!r},
                "IDLE_UNASSIGN_SECONDS": {str(spec.idle_unassign_seconds)!r},
                "MAX_SESSION_TTL_SECONDS": {str(spec.max_session_ttl_seconds)!r},
                "UNHEALTHY_UNASSIGN_SECONDS": {str(spec.unhealthy_unassign_seconds)!r},
                "ALLOW_T4_EXPERIMENTAL": {allow_t4!r},
                **({{"QWEN_COLAB_ACCOUNT": {spec.colab_account!r}}} if {bool(spec.colab_account)!r} else {{}}),
                **({{"QWEN_COLAB_BALANCE_CU": {str(spec.colab_balance_cu)!r}}} if {spec.colab_balance_cu is not None!r} else {{}}),
                **({{"QWEN_COLAB_USAGE_RATE_CU_HR": {str(spec.colab_usage_rate_cu_hr)!r}}} if {spec.colab_usage_rate_cu_hr is not None!r} else {{}}),
            }})
            if {spec.hf_token!r}:
                env["HF_TOKEN"] = {spec.hf_token!r}
            if {spec.cloudflared_token!r}:
                env["CLOUDFLARE_TUNNEL_TOKEN"] = {spec.cloudflared_token!r}
            if {spec.public_url!r}:
                env["QWEN_PUBLIC_URL"] = {spec.public_url!r}

            rclone_src = {spec.rclone_models_src!r}
            if rclone_src:
                subprocess.run(
                    ["bash", "-lc", f"command -v rclone >/dev/null || (curl -fsSL https://rclone.org/install.sh | bash); rclone copy --transfers=8 {{rclone_src}} /content/models"],
                    env=env,
                    check=True,
                )

            # Launch detached daemon directly: bootstrap_colab_qwen4_35b.sh is fully idempotent
            # and performs engine setup, selective weights, llama-server/vLLM, and router bridge
            # without blocking `colab exec` (which would otherwise starve sibling GPU keepalives).
            cmd = [
                "bash",
                str(bootstrap),
                "--direct-nvme",
                "--engine", {spec.engine!r},
                "--quant", {spec.quant!r},
                "--idle-unassign-seconds", {str(spec.idle_unassign_seconds)!r},
                "--max-session-ttl-seconds", {str(spec.max_session_ttl_seconds)!r},
                "--unhealthy-unassign-seconds", {str(spec.unhealthy_unassign_seconds)!r},
            ]
            if {spec.router_url!r}:
                cmd.extend(["--router-url", {spec.router_url!r}])
            if not {bool(spec.enable_cloudflared)!r}:
                cmd.append("--no-cloudflared")
            if {spec.gpu == 'T4'!r}:
                cmd.append("--allow-t4-experimental")

            log_file = open("/tmp/qwen4_daemon.log", "ab")
            proc = subprocess.Popen(
                cmd,
                cwd=str(root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            Path("/tmp/qwen4_daemon.pid").write_text(str(proc.pid), encoding="utf-8")
            print(f"DAEMON_STARTED pid={{proc.pid}}")
            """
        )

    def get_status(self, session: str) -> Dict[str, Any]:
        cli_res = self._run_colab(["status", "-s", session], timeout=30.0, check=False)
        probe_code = textwrap.dedent(
            """\
            import json, pathlib, subprocess, urllib.request
            out = {"cli_reachable": True}
            try:
                smi = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10,
                )
                out["nvidia_smi"] = smi.stdout.strip()
            except Exception as exc:
                out["nvidia_smi_error"] = str(exc)

            st_path = pathlib.Path("/tmp/qwen_bridge_status.json")
            if st_path.is_file():
                try:
                    out["bridge"] = json.loads(st_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    out["bridge_error"] = str(exc)

            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                    out["health_http"] = r.status
                    out["health"] = json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as he:
                out["health_http"] = he.code
            except Exception as exc:
                out["health_http"] = 0
                out["health_error"] = str(exc)

            log_p = pathlib.Path("/tmp/qwen4_daemon.log")
            if log_p.is_file():
                out["daemon_log_tail"] = log_p.read_text(encoding="utf-8", errors="replace")[-1200:]
            print("STATUS_JSON:" + json.dumps(out))
            """
        )
        remote_info: Dict[str, Any] = {}
        if cli_res.returncode == 0:
            try:
                raw_out = self.exec_python(session, probe_code, timeout=45.0)
                if "STATUS_JSON:" in raw_out:
                    remote_info = json.loads(raw_out.split("STATUS_JSON:", 1)[1].strip())
            except Exception as exc:
                remote_info = {"probe_error": str(exc)}

        return {
            "session": session,
            "colab_status_rc": cli_res.returncode,
            "colab_status_stdout": (cli_res.stdout or "").strip(),
            "remote": remote_info,
        }

    def wait_remote_ready(self, session: str, *, timeout_seconds: int = 1200) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        last_log = 0.0
        while time.monotonic() < deadline:
            st = self.get_status(session)
            remote = st.get("remote") or {}
            bridge = remote.get("bridge") or {}
            if bridge.get("ready") is True and (bridge.get("state") == "online" or bridge.get("public_url")):
                return dict(bridge)
            if remote.get("health_http") == 200 and bridge.get("ready") is True:
                return dict(bridge)
            now = time.monotonic()
            if now - last_log >= 20.0:
                last_log = now
                tail = (remote.get("daemon_log_tail") or "").strip().splitlines()
                last_line = tail[-1] if tail else (remote.get("health_error") or "warming")
                logger.info(
                    "Session '%s' warming up (health_http=%s state=%s): %s",
                    session,
                    remote.get("health_http"),
                    bridge.get("state"),
                    last_line[-140:],
                )
            self.sleep_fn(5.0)
        raise TimeoutError(f"Colab session '{session}' did not become ready within {timeout_seconds}s")

    def smoke_chat(
        self,
        session: str,
        *,
        api_key: str = "",
        prompt: str = "Reply with exactly the single word READY and nothing else.",
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Run a live OpenAI `/v1/chat/completions` probe inside the remote Colab session."""
        probe_code = textwrap.dedent(
            f"""\
            import json, pathlib, time, urllib.request
            key = {api_key!r}
            if not key:
                kp = pathlib.Path("/tmp/qwen_api_key.txt")
                if kp.is_file():
                    key = kp.read_text(encoding="utf-8").strip()
            headers = {{"Content-Type": "application/json"}}
            if key:
                headers["Authorization"] = f"Bearer {{key}}"
            payload = {{
                "model": {DEFAULT_MODEL_ID!r},
                "messages": [{{"role": "user", "content": {prompt!r}}}],
                "max_tokens": {int(max_tokens)},
                "temperature": 0.7,
                "top_p": 0.95,
            }}
            t0 = time.monotonic()
            req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
            elapsed = round(time.monotonic() - t0, 2)
            msg = ((resp.get("choices") or [{{}}])[0]).get("message") or {{}}
            print("SMOKE_CHAT:" + json.dumps({{
                "ok": True,
                "elapsed_seconds": elapsed,
                "model": resp.get("model"),
                "content": msg.get("content"),
                "reasoning_content": (msg.get("reasoning_content") or "")[:400],
                "usage": resp.get("usage"),
            }}))
            """
        )
        out = self.exec_python(session, probe_code, timeout=240.0)
        if "SMOKE_CHAT:" not in out:
            raise RuntimeError(f"Smoke chat failed on session '{session}': {out[:600]}")
        return json.loads(out.split("SMOKE_CHAT:", 1)[1].splitlines()[0].strip())

    def stop_session(self, session: str) -> Dict[str, Any]:
        graceful_code = textwrap.dedent(
            """\
            import os, pathlib, signal
            pid_file = pathlib.Path("/tmp/qwen4_daemon.pid")
            if pid_file.is_file():
                try:
                    os.killpg(int(pid_file.read_text().strip()), signal.SIGTERM)
                except Exception:
                    pass
            """
        )
        try:
            self.exec_python(session, graceful_code, timeout=15.0)
        except Exception:
            pass

        res = self._run_colab(["stop", "-s", session], timeout=60.0, check=True)
        self._remove_session_record(session)
        return {"ok": True, "session": session, "stdout": (res.stdout or "").strip()}

    @staticmethod
    def parse_colab_ls_output(stdout: str) -> List[Dict[str, str]]:
        sessions: List[Dict[str, str]] = []
        seen: set[str] = set()
        for line in (stdout or "").splitlines():
            m = COLAB_LS_LINE_RE.match(line)
            if not m:
                continue
            name = m.group("session").strip()
            if name.lower() in ("colab", "error", "warning", "usage") or name in seen:
                continue
            seen.add(name)
            sessions.append({"session": name, "raw": m.group("detail").strip()})
        return sessions

    def list_sessions(self, *, prefix: Optional[str] = None) -> List[Dict[str, Any]]:
        res = self._run_colab(["sessions"], timeout=30.0, check=False)
        parsed = self.parse_colab_ls_output(res.stdout or "")
        state = self._load_state()
        now = float(self.time_fn())
        entries: List[Dict[str, Any]] = []
        for row in parsed:
            name = row["session"]
            if prefix and not name.startswith(prefix):
                continue
            rec = dict(state.get(name) or {})
            created_at = _safe_float(rec.get("created_at"), now)
            last_active_at = _safe_float(rec.get("last_active_at"), created_at)
            max_ttl = _safe_float(rec.get("max_session_ttl_seconds"), float(DEFAULT_MAX_SESSION_TTL_SECONDS))
            idle_limit = _safe_float(rec.get("idle_unassign_seconds"), 900.0)
            unhealthy_limit = _safe_float(
                rec.get("unhealthy_unassign_seconds"), float(DEFAULT_UNHEALTHY_UNASSIGN_SECONDS)
            )
            entries.append(
                {
                    "session": name,
                    "raw": row["raw"],
                    "gpu": rec.get("gpu") if isinstance(rec.get("gpu"), str) else None,
                    "created_at": created_at,
                    "age_seconds": round(max(0.0, now - created_at), 1),
                    "idle_hint_seconds": round(max(0.0, now - last_active_at), 1),
                    "max_session_ttl_seconds": max_ttl,
                    "ttl_remaining_seconds": round(max(0.0, max_ttl - (now - created_at)), 1) if max_ttl > 0 else None,
                    "idle_unassign_seconds": int(idle_limit),
                    "unhealthy_unassign_seconds": int(unhealthy_limit),
                    "last_healthy_at": _safe_float(rec.get("last_healthy_at"), created_at)
                    if rec.get("last_healthy_at") is not None
                    else None,
                }
            )
        return entries

    def fleet_health(self, *, prefix: Optional[str] = "qwen4-") -> Dict[str, Any]:
        active = self.list_sessions(prefix=prefix)
        nodes: List[Dict[str, Any]] = []
        now = float(self.time_fn())
        for entry in active:
            name = entry["session"]
            st = self.get_status(name)
            remote = st.get("remote") or {}
            bridge = remote.get("bridge") or {}
            in_flight = int(bridge.get("in_flight") or 0)
            healthy = remote.get("health_http") == 200 or bridge.get("ready") is True
            if in_flight > 0:
                self._record_session(name, {"last_active_at": now, "last_healthy_at": now})
            elif healthy:
                self._record_session(name, {"last_healthy_at": now})
            nodes.append(
                {
                    "session": name,
                    "healthy": healthy,
                    "age_seconds": entry["age_seconds"],
                    "ttl_remaining_seconds": entry["ttl_remaining_seconds"],
                    "gpu_name": bridge.get("gpu_name") or entry.get("gpu"),
                    "tier_id": bridge.get("tier_id"),
                    "engine": bridge.get("engine"),
                    "quant": bridge.get("quant"),
                    "public_url": bridge.get("public_url"),
                    "openai_base_url": bridge.get("openai_base_url"),
                    "vram_used_gb": bridge.get("vram_used_gb"),
                    "vram_total_gb": bridge.get("vram_total_gb"),
                    "in_flight": in_flight,
                    "health_http": remote.get("health_http"),
                }
            )
        return {
            "ok": True,
            "checked_at": int(now),
            "active_count": len(nodes),
            "healthy_count": sum(1 for n in nodes if n["healthy"]),
            "sessions": nodes,
        }

    def reap_stale_sessions(
        self,
        *,
        max_age_seconds: Optional[float] = None,
        idle_seconds: Optional[float] = None,
        unhealthy_seconds: Optional[float] = None,
        prefix: Optional[str] = "qwen4-",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Stop Colab sessions matching `prefix` that violate max TTL, unhealthy grace, or idle timeout."""
        now = float(self.time_fn())
        state = self._load_state()
        active = self.list_sessions(prefix=prefix)
        reaped: List[Dict[str, Any]] = []
        kept: List[Dict[str, Any]] = []

        for entry in active:
            name = entry["session"]
            rec = dict(state.get(name) or {})
            st = self.get_status(name)
            remote = st.get("remote") or {}
            bridge = remote.get("bridge") or {}
            in_flight = int(bridge.get("in_flight") or 0)
            busy = in_flight > 0
            healthy = remote.get("health_http") == 200 or bridge.get("ready") is True

            age = float(entry["age_seconds"])
            eff_ttl = (
                float(max_age_seconds)
                if max_age_seconds is not None
                else _safe_float(rec.get("max_session_ttl_seconds"), float(DEFAULT_MAX_SESSION_TTL_SECONDS))
            )
            eff_idle = (
                float(idle_seconds)
                if idle_seconds is not None
                else _safe_float(rec.get("idle_unassign_seconds"), 900.0)
            )
            eff_unhealthy = (
                float(unhealthy_seconds)
                if unhealthy_seconds is not None
                else _safe_float(rec.get("unhealthy_unassign_seconds"), float(DEFAULT_UNHEALTHY_UNASSIGN_SECONDS))
            )

            created_at = float(entry["created_at"])
            last_active_at = _safe_float(rec.get("last_active_at"), created_at)
            if busy:
                last_active_at = now
                self._record_session(name, {"last_active_at": now})
            idle_elapsed = max(0.0, now - last_active_at)

            last_healthy_at = _safe_float(rec.get("last_healthy_at"), created_at)
            if healthy:
                last_healthy_at = now
                self._record_session(name, {"last_healthy_at": now})
            unhealthy_elapsed = max(0.0, now - last_healthy_at)

            reason: Optional[str] = None
            if eff_ttl > 0 and age >= eff_ttl and (not busy or age >= eff_ttl + 300.0):
                reason = "ttl_exceeded"
            elif not healthy and eff_unhealthy > 0 and unhealthy_elapsed >= eff_unhealthy:
                reason = "worker_unhealthy"
            elif not busy and eff_idle > 0 and idle_elapsed >= eff_idle:
                reason = "idle_timeout"

            if reason is not None:
                action = {
                    "session": name,
                    "reason": reason,
                    "age_seconds": round(age, 1),
                    "idle_seconds": round(idle_elapsed, 1),
                    "unhealthy_seconds": round(unhealthy_elapsed, 1),
                    "dry_run": dry_run,
                    "stopped": False,
                }
                if not dry_run:
                    self.stop_session(name)
                    action["stopped"] = True
                reaped.append(action)
            else:
                kept.append(
                    {
                        "session": name,
                        "healthy": healthy,
                        "busy": busy,
                        "age_seconds": round(age, 1),
                        "idle_seconds": round(idle_elapsed, 1),
                    }
                )

        return {
            "ok": True,
            "dry_run": dry_run,
            "reaped_count": len(reaped),
            "kept_count": len(kept),
            "reaped": reaped,
            "kept": kept,
        }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless google-colab-cli Fleet Orchestrator for OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
    )
    p.add_argument("--colab-bin", default=default_colab_bin())
    p.add_argument("--state-file", type=Path, default=None)
    p.add_argument("--account", default=os.environ.get("COLAB_ACCOUNT", ""))
    p.add_argument("--egress-file", type=Path, default=DEFAULT_SHARED_EGRESS_FILE)
    p.add_argument("--colab-home-root", type=Path, default=DEFAULT_COLAB_HOME_ROOT)
    p.add_argument("--skip-proxy-verify", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Provision headless Colab GPU session and host Qwen4-35B.")
    p_start.add_argument("-s", "--session", required=True, help="Session name (recommended prefix: qwen4-01).")
    p_start.add_argument("--gpu", default="A100", choices=SUPPORTED_COLAB_GPUS)
    p_start.add_argument("--fallback-gpus", default="H100,A100,L4", help="Comma-separated fallback GPUs or 'none'.")
    p_start.add_argument("--gpu-max-rounds", type=int, default=3)
    p_start.add_argument("--gpu-backoff-base", type=float, default=20.0)
    p_start.add_argument("--gpu-backoff-max", type=float, default=120.0)
    p_start.add_argument("--no-high-mem", action="store_true")
    p_start.add_argument("--engine", default=os.environ.get("QWEN_ENGINE", "auto"), choices=("auto", "llama_cpp", "vllm"))
    p_start.add_argument("--quant", default=os.environ.get("QWEN_QUANT", "auto"), choices=("auto", "Q4_K_M", "Q8_0", "BF16"))
    p_start.add_argument("--model-id", default=os.environ.get("QWEN_MODEL_ID", DEFAULT_MODEL_ID))
    p_start.add_argument("--router-url", default=os.environ.get("QWEN_ROUTER_URL", ""))
    p_start.add_argument("--no-cloudflared", action="store_true")
    p_start.add_argument("--cloudflared-token", default=os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", ""))
    p_start.add_argument("--public-url", default=os.environ.get("QWEN_PUBLIC_URL", ""))
    p_start.add_argument("--idle-unassign-seconds", type=int, default=900)
    p_start.add_argument("--max-session-ttl-seconds", type=int, default=DEFAULT_MAX_SESSION_TTL_SECONDS)
    p_start.add_argument("--unhealthy-unassign-seconds", type=int, default=DEFAULT_UNHEALTHY_UNASSIGN_SECONDS)
    p_start.add_argument("--rclone-models-src", default=None)
    p_start.add_argument("--wait-ready", action="store_true")
    p_start.add_argument("--ready-timeout", type=int, default=1200)
    p_start.add_argument("--no-reuse", action="store_true")

    p_status = sub.add_parser("status", help="Inspect Colab session & live Qwen4 endpoint telemetry.")
    p_status.add_argument("-s", "--session", required=True)

    p_smoke = sub.add_parser("smoke-chat", help="Send a live chat completion smoke prompt on the remote Colab GPU.")
    p_smoke.add_argument("-s", "--session", required=True)
    p_smoke.add_argument("--prompt", default="Reply with exactly the single word READY and nothing else.")
    p_smoke.add_argument("--max-tokens", type=int, default=256)

    p_stop = sub.add_parser("stop", help="Stop remote engine and release Colab GPU runtime.")
    p_stop.add_argument("-s", "--session", required=True)

    p_health = sub.add_parser("fleet-health", help="Collect structured health & public URLs across Qwen4 sessions.")
    p_health.add_argument("--prefix", default="qwen4-")

    p_reap = sub.add_parser("reap", help="Sweep and stop stale/idle/unhealthy/over-TTL Qwen4 sessions.")
    p_reap.add_argument("--max-age-seconds", type=float, default=None)
    p_reap.add_argument("--idle-seconds", type=float, default=None)
    p_reap.add_argument("--unhealthy-seconds", type=float, default=None)
    p_reap.add_argument("--prefix", default="qwen4-")
    p_reap.add_argument("--dry-run", action="store_true")

    sub.add_parser("usage", help="Check Colab compute-unit balance & burn rate.")
    return p


def main(argv: Optional[Sequence[str]] = None, *, manager: Optional[QwenColabFleetManager] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = _build_parser().parse_args(argv)
    account_name = str(args.account or "").strip() or None
    if (
        manager is None
        and account_name is None
        and args.egress_file is not None
        and Path(args.egress_file).is_file()
    ):
        logger.error(
            "Shared egress registry %s is configured; pass --account <google_account_id> to isolate HOME and proxy.",
            args.egress_file,
        )
        return 2

    mgr = manager or QwenColabFleetManager(
        colab_bin=args.colab_bin,
        state_file=args.state_file,
        account=account_name,
        egress_file=args.egress_file,
        colab_home_root=args.colab_home_root,
        verify_proxy=not args.skip_proxy_verify,
    )
    api_key = (os.environ.get("QWEN_API_KEY") or "").strip()
    worker_key = (os.environ.get("QWEN_WORKER_KEY") or api_key).strip()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None

    try:
        if args.command == "start":
            if args.router_url and not worker_key:
                logger.error("Set QWEN_WORKER_KEY before starting with --router-url.")
                return 2
            raw_fb = str(args.fallback_gpus or "").strip()
            fallbacks = () if raw_fb.lower() == "none" else tuple(g.strip() for g in raw_fb.split(",") if g.strip())
            spec = QwenSessionSpec(
                session=args.session,
                gpu=args.gpu,
                high_mem=not args.no_high_mem,
                fallback_gpus=fallbacks,
                gpu_max_rounds=args.gpu_max_rounds,
                gpu_backoff_base=args.gpu_backoff_base,
                gpu_backoff_max=args.gpu_backoff_max,
                engine=args.engine,
                quant=args.quant,
                model_id=args.model_id,
                api_key=api_key,
                router_url=args.router_url,
                worker_key=worker_key,
                hf_token=hf_token,
                colab_account=account_name,
                enable_cloudflared=not args.no_cloudflared,
                cloudflared_token=args.cloudflared_token or None,
                public_url=args.public_url or None,
                idle_unassign_seconds=args.idle_unassign_seconds,
                max_session_ttl_seconds=args.max_session_ttl_seconds,
                unhealthy_unassign_seconds=args.unhealthy_unassign_seconds,
                rclone_models_src=args.rclone_models_src,
                wait_ready=args.wait_ready,
                ready_timeout_seconds=args.ready_timeout,
            )
            res = mgr.start_session(spec, reuse_existing=not args.no_reuse)
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "status":
            print(json.dumps(mgr.get_status(_validate_session_name(args.session)), indent=2))
            return 0

        if args.command == "smoke-chat":
            res = mgr.smoke_chat(
                _validate_session_name(args.session),
                api_key=api_key,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "stop":
            print(json.dumps(mgr.stop_session(_validate_session_name(args.session)), indent=2))
            return 0

        if args.command == "fleet-health":
            print(json.dumps(mgr.fleet_health(prefix=args.prefix), indent=2))
            return 0

        if args.command == "reap":
            for flag, val in (
                ("--max-age-seconds", args.max_age_seconds),
                ("--idle-seconds", args.idle_seconds),
                ("--unhealthy-seconds", args.unhealthy_seconds),
            ):
                if val is not None and (not math.isfinite(val) or val < 0):
                    raise ValueError(f"{flag} must be a finite number >= 0")
            print(
                json.dumps(
                    mgr.reap_stale_sessions(
                        max_age_seconds=args.max_age_seconds,
                        idle_seconds=args.idle_seconds,
                        unhealthy_seconds=args.unhealthy_seconds,
                        prefix=args.prefix,
                        dry_run=args.dry_run,
                    ),
                    indent=2,
                )
            )
            return 0

        if args.command == "usage":
            print(json.dumps(mgr.get_usage(), indent=2))
            return 0
    except ValueError as exc:
        logger.error("Invalid argument: %s", exc)
        return 2
    except Exception as exc:
        logger.error("Command '%s' failed: %s", args.command, exc)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
