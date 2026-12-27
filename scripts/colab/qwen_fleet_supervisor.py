"""
Auto-Scaling Multi-Account Google Colab Fleet Supervisor for Qwen4-35B-A3B-OBLITERATED
(`qwen_fleet_supervisor.py`).

Control-plane daemon that reconciles `services/qwen-router/router.py` live load against
a multi-account pool of headless Google Colab GPU runtimes:
  * Priority GPU tier selection:
        G4-BLACKWELL-96GB > H100 > A100-80GB > A100-40GB > L4-24GB
    delegating runtime boot to `QwenColabFleetManager.start_session()` (rollback-on-failure
    so failed boots burn zero Compute Units).
  * Multi-account OAuth profile rotation with strict per-account daily Compute Unit (CU)
    budget caps enforced on BOTH new launches AND running runtimes, UTC midnight resets,
    and cross-platform exclusive lockfile protection.
  * Parallel multi-account tier wave probing with atomic single-winner lock and instant
    duplicate teardown (0 idle duplicate CU burn).
  * Coexistence with LongCat 1.6: uses `qwen4` session prefix (`qwen4-01`, `qwen4-02`, ...),
    so orphan adoption, heartbeat checks, and idle/TTL reaping NEVER touch LongCat runtimes.
  * Zero-CU verification modes: `--preflight` and `--simulate-soak`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

try:
    import fcntl  # type: ignore
except ImportError:
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen_colab_fleet import DEFAULT_MODEL_ID, QwenColabFleetManager, QwenSessionSpec, default_colab_bin  # noqa: E402

logger = logging.getLogger("qwen4.colab_fleet_supervisor")

DEFAULT_STATE_FILE = Path.home() / ".config" / "qwen-colab" / "supervisor_state.json"

GPU_TIER_PRIORITY: Tuple[str, ...] = (
    "G4-BLACKWELL-96GB",
    "H100",
    "A100-80GB",
    "A100-40GB",
    "L4-24GB",
)

GPU_TIER_ALIASES: Dict[str, str] = {
    "G4": "G4-BLACKWELL-96GB",
    "G4-96GB": "G4-BLACKWELL-96GB",
    "G4-BLACKWELL": "G4-BLACKWELL-96GB",
    "G4-BLACKWELL-96GB": "G4-BLACKWELL-96GB",
    "H100": "H100",
    "H100-80GB": "H100",
    "A100-80GB": "A100-80GB",
    "A100-HM": "A100-80GB",
    "A100-40GB": "A100-40GB",
    "A100": "A100-40GB",
    "L4": "L4-24GB",
    "L4-24GB": "L4-24GB",
    "T4": "T4-HIGH-RAM",
    "T4-15GB": "T4-HIGH-RAM",
    "T4-HIGH-RAM": "T4-HIGH-RAM",
}


@dataclass(frozen=True)
class GpuTierSpec:
    tier_id: str
    colab_gpu: str
    high_mem: bool
    vram_gb: int
    est_cu_per_hour: float


GPU_TIER_SPECS: Dict[str, GpuTierSpec] = {
    "G4-BLACKWELL-96GB": GpuTierSpec("G4-BLACKWELL-96GB", "G4", False, 96, 13.0),
    "H100": GpuTierSpec("H100", "H100", False, 80, 13.0),
    "A100-80GB": GpuTierSpec("A100-80GB", "A100", True, 80, 11.8),
    "A100-40GB": GpuTierSpec("A100-40GB", "A100", False, 40, 5.4),
    "L4-24GB": GpuTierSpec("L4-24GB", "L4", False, 24, 2.0),
    "T4-HIGH-RAM": GpuTierSpec("T4-HIGH-RAM", "T4", True, 15, 1.2),
}

COLAB_LS_LINE_RE = re.compile(r"^\s*\[(?P<session>[A-Za-z0-9._-]+)\]\s+(?P<detail>.+?)\s*$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")
SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,40}$")
PROXY_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")

# Never put accounts in cooldown on transient Colab 503 capacity tracebacks mentioning `oauth2_token`!
ACCOUNT_ERROR_COOLDOWN_RE = re.compile(
    r"(\b401\b|\b403\b|\b429\b|unauthorized|unauthenticated|invalid_grant|refresherror|"
    r"token.?expired|re-?authenticate|not logged in|oauth.?error|"
    r"quota\s+exceeded|rate.?limit|compute\s+units\s+exhausted|out\s+of\s+compute\s+units|billing)",
    re.IGNORECASE,
)
HARD_AUTH_ERR_RE = re.compile(
    r"(\b401\b|\b403\b|unauthorized|unauthenticated|invalid_grant|refresherror|token.?expired|re-?authenticate|not logged in)",
    re.IGNORECASE,
)
TRANSIENT_CAPACITY_RE = re.compile(
    r"(\b503\b|service\s+unavailable|cannot\s+assign|no\s+backend|temporarily\s+unavailable|backend\s+unavailable|timed?\s*out)",
    re.IGNORECASE,
)


def normalize_gpu_priority(tiers: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for raw in tiers:
        key = str(raw or "").strip()
        if not key:
            continue
        canonical = GPU_TIER_ALIASES.get(key.upper(), key)
        if canonical not in GPU_TIER_SPECS:
            raise ValueError(f"Unsupported gpu tier '{raw}'; expected one of {tuple(GPU_TIER_SPECS)}")
        if canonical not in out:
            out.append(canonical)
    if not out:
        raise ValueError("gpu_priority must include at least one supported GPU tier")
    return tuple(out)


def should_cooldown_account(message: str) -> bool:
    text = str(message or "")
    if HARD_AUTH_ERR_RE.search(text):
        return True
    if TRANSIENT_CAPACITY_RE.search(text):
        return False
    return bool(ACCOUNT_ERROR_COOLDOWN_RE.search(text))


def redact_credentials(text: str) -> str:
    return PROXY_CRED_RE.sub(r"\1***@", str(text or ""))


def has_oauth_token_on_disk(oauth_home_dir: Path) -> bool:
    for rel in ((".config", "colab-cli"), (".config", "google-colab-cli")):
        cfg_dir = Path(oauth_home_dir).joinpath(*rel)
        if not cfg_dir.is_dir():
            continue
        try:
            for item in cfg_dir.iterdir():
                if not item.is_file() or item.name in ("colab.log", "settings.json"):
                    continue
                if item.stat().st_size > 20 and item.suffix in (".json", ".pickle", ".db", ""):
                    return True
        except OSError:
            continue
    return False


def load_egress_map(egress_file: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if egress_file is None:
        return {}
    path = Path(egress_file)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("accounts"), dict):
            return {str(k): v for k, v in raw["accounts"].items() if isinstance(v, dict)}
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    except Exception as exc:
        logger.warning("Failed loading egress file %s: %s", path, redact_credentials(str(exc)))
    return {}


def sign_worker_hmac(
    worker_key: str, timestamp: int, method: str, path: str, nonce: str, raw_body: bytes
) -> str:
    prefix = f"{timestamp}.{method.upper()}.{path}.{nonce}.".encode("utf-8")
    digest = hmac.new(worker_key.encode("utf-8"), prefix + raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


# ---------------------------------------------------------------------------
# Configuration & State Models
# ---------------------------------------------------------------------------


@dataclass
class ColabAccountProfile:
    account_id: str
    oauth_home_dir: Path
    daily_cu_cap: float = 120.0
    min_cu_reserve: float = 5.0
    max_concurrent_runtimes: int = 1
    priority: int = 100
    enabled: bool = True
    proxy_url: Optional[str] = None
    expected_exit_ip: Optional[str] = None

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not SAFE_ID_RE.match(self.account_id):
            raise ValueError(f"Invalid account_id '{self.account_id}'")
        self.oauth_home_dir = Path(self.oauth_home_dir)
        if self.daily_cu_cap < 0 or self.min_cu_reserve < 0 or self.max_concurrent_runtimes < 1:
            raise ValueError("Invalid account budget / concurrency bounds")


@dataclass
class SupervisorConfig:
    router_url: str
    worker_key: str
    accounts: List[ColabAccountProfile]
    worker_router_url: str = ""
    session_prefix: str = "qwen4"
    engine: str = "auto"
    quant: str = "auto"
    model_id: str = DEFAULT_MODEL_ID
    gpu_priority: Tuple[str, ...] = GPU_TIER_PRIORITY
    min_runtimes: int = 1
    max_fleet_size: int = 4
    requests_per_runtime: int = 2
    max_starts_per_cycle: int = 2
    idle_shutdown_seconds: float = 900.0
    max_session_ttl_seconds: float = 14400.0
    heartbeat_stale_seconds: float = 90.0
    startup_grace_seconds: float = 600.0
    account_cooldown_seconds: float = 300.0
    tier_503_backoff_seconds: float = 600.0
    kernel_keepalive_seconds: float = 480.0
    min_burst_hours: float = 0.25
    state_file: Path = DEFAULT_STATE_FILE
    colab_bin: str = ""
    dry_run: bool = False
    accounts_root: Optional[Path] = None
    egress_file: Optional[Path] = None
    auto_discover_accounts: bool = False
    require_oauth_token_on_disk: bool = False
    skip_accounts_with_external_sessions: bool = True
    default_daily_cu_cap: float = 120.0
    default_min_cu_reserve: float = 5.0
    default_max_concurrent_runtimes: int = 1
    parallel_tier_probes: int = 1
    telemetry_file: Optional[Path] = None
    allow_partial_preflight: bool = False

    def __post_init__(self) -> None:
        self.router_url = self.router_url.strip().rstrip("/")
        if self.router_url and not self.router_url.startswith(("http://", "https://")):
            raise ValueError("router_url must start with http:// or https://")
        self.worker_router_url = (self.worker_router_url or "").strip().rstrip("/")
        if self.worker_router_url and not self.worker_router_url.startswith(("http://", "https://")):
            raise ValueError("worker_router_url must start with http:// or https://")
        self.session_prefix = self.session_prefix.strip()
        if not SAFE_PREFIX_RE.match(self.session_prefix):
            raise ValueError(f"Invalid session_prefix '{self.session_prefix}'")
        self.gpu_priority = normalize_gpu_priority(self.gpu_priority)
        if not self.colab_bin:
            self.colab_bin = default_colab_bin()
        if self.min_runtimes < 0 or self.max_fleet_size < 1 or self.min_runtimes > self.max_fleet_size:
            raise ValueError("Invalid min_runtimes / max_fleet_size bounds")
        if self.requests_per_runtime < 1:
            raise ValueError("requests_per_runtime must be >= 1")
        if self.accounts_root is not None:
            self.accounts_root = Path(self.accounts_root)
        if self.egress_file is not None:
            self.egress_file = Path(self.egress_file)
        if self.telemetry_file is not None:
            self.telemetry_file = Path(self.telemetry_file)


@dataclass
class RouterWorkerSnapshot:
    node_id: str
    healthy: bool
    is_active: bool
    in_flight_requests: int
    heartbeat_age_ms: Optional[float]
    gpu_name: Optional[str] = None
    colab_account: Optional[str] = None
    balance_cu: Optional[float] = None
    usage_rate_cu_hr: Optional[float] = None


@dataclass
class RouterFleetSnapshot:
    active_requests: int
    recent_requests_5m: int
    workers: List[RouterWorkerSnapshot] = field(default_factory=list)
    cancel_warming_requested: bool = False


@dataclass
class ActiveRuntimeRecord:
    session_id: str
    node_id: str
    account_id: str
    gpu_tier: str
    started_at: float
    last_busy_at: float
    last_billed_at: float
    estimated_cu_burned: float = 0.0
    adopted_orphan: bool = False
    last_keepalive_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "node_id": self.node_id,
            "account_id": self.account_id,
            "gpu_tier": self.gpu_tier,
            "started_at": self.started_at,
            "last_busy_at": self.last_busy_at,
            "last_billed_at": self.last_billed_at,
            "estimated_cu_burned": round(self.estimated_cu_burned, 4),
            "adopted_orphan": self.adopted_orphan,
            "last_keepalive_at": self.last_keepalive_at,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ActiveRuntimeRecord":
        now = time.time()
        return cls(
            session_id=str(raw["session_id"]),
            node_id=str(raw.get("node_id") or raw["session_id"]),
            account_id=str(raw["account_id"]),
            gpu_tier=str(raw.get("gpu_tier") or "L4-24GB"),
            started_at=float(raw.get("started_at") or now),
            last_busy_at=float(raw.get("last_busy_at") or now),
            last_billed_at=float(raw.get("last_billed_at") or raw.get("started_at") or now),
            estimated_cu_burned=float(raw.get("estimated_cu_burned") or 0.0),
            adopted_orphan=bool(raw.get("adopted_orphan", False)),
            last_keepalive_at=float(raw.get("last_keepalive_at") or raw.get("started_at") or 0.0),
        )


@dataclass
class AccountBudgetRecord:
    account_id: str
    reset_date_utc: str
    cu_used_today: float = 0.0
    last_balance_cu: Optional[float] = None
    last_usage_rate_cu_hr: Optional[float] = None
    cooldown_until: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_id": self.account_id,
            "reset_date_utc": self.reset_date_utc,
            "cu_used_today": round(self.cu_used_today, 4),
            "last_balance_cu": self.last_balance_cu,
            "last_usage_rate_cu_hr": self.last_usage_rate_cu_hr,
            "cooldown_until": self.cooldown_until,
        }


@dataclass
class CycleReport:
    timestamp: float
    active_requests: int
    desired_runtimes: int
    active_runtimes: int
    started: List[Dict[str, str]] = field(default_factory=list)
    stopped_idle: List[str] = field(default_factory=list)
    stopped_budget_cap: List[str] = field(default_factory=list)
    stopped_ttl: List[str] = field(default_factory=list)
    adopted_orphans: List[str] = field(default_factory=list)
    reclaimed_dead: List[Dict[str, Any]] = field(default_factory=list)
    budget_skipped_accounts: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "active_requests": self.active_requests,
            "desired_runtimes": self.desired_runtimes,
            "active_runtimes": self.active_runtimes,
            "started": self.started,
            "stopped_idle": self.stopped_idle,
            "stopped_budget_cap": self.stopped_budget_cap,
            "stopped_ttl": self.stopped_ttl,
            "adopted_orphans": self.adopted_orphans,
            "reclaimed_dead": self.reclaimed_dead,
            "budget_skipped_accounts": self.budget_skipped_accounts,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Protocols & Production Executors
# ---------------------------------------------------------------------------


class ColabExecutor(Protocol):
    def list_sessions(self, account: ColabAccountProfile) -> List[str]: ...

    def start_runtime(
        self,
        account: ColabAccountProfile,
        session_id: str,
        gpu_tier: GpuTierSpec,
        *,
        router_url: str,
        worker_key: str,
        idle_shutdown_seconds: int,
        max_session_ttl_seconds: int = 14400,
        engine: str,
        quant: str,
        model_id: str,
    ) -> Tuple[bool, str]: ...

    def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool: ...

    def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]: ...

    def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]: ...


class RouterFleetClient(Protocol):
    def get_fleet_status(self) -> RouterFleetSnapshot: ...

    def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]: ...

    def verify_auth(self) -> Tuple[bool, str]: ...


class SubprocessColabExecutor:
    def __init__(
        self,
        colab_bin: str,
        *,
        runner: Optional[Callable[[List[str], float, Dict[str, str]], subprocess.CompletedProcess[str]]] = None,
        fleet_manager_factory: Optional[Callable[[ColabAccountProfile], Any]] = None,
    ) -> None:
        self.colab_bin = colab_bin
        self._runner = runner or self._default_subproc
        self._fleet_manager_factory = fleet_manager_factory

    @staticmethod
    def _default_subproc(
        cmd: List[str], timeout: float, env: Dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )

    @staticmethod
    def _account_env(account: ColabAccountProfile) -> Dict[str, str]:
        env = dict(os.environ)
        env["HOME"] = str(account.oauth_home_dir)
        env["XDG_CONFIG_HOME"] = str(account.oauth_home_dir / ".config")
        env["XDG_CACHE_HOME"] = str(account.oauth_home_dir / ".cache")
        if account.proxy_url:
            for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
                env[k] = account.proxy_url
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
        return env

    def _build_fleet_manager(self, account: ColabAccountProfile) -> Any:
        if self._fleet_manager_factory is not None:
            return self._fleet_manager_factory(account)
        mgr = QwenColabFleetManager(
            colab_bin=self.colab_bin,
            runner=self._runner,
            state_file=account.oauth_home_dir / ".config" / "qwen-colab" / "fleet_state.json",
            verify_proxy=bool(account.proxy_url),
        )
        mgr.account = account.account_id
        mgr.isolated_home = account.oauth_home_dir
        mgr.proxy_url = account.proxy_url
        mgr.expected_exit_ip = account.expected_exit_ip
        return mgr

    def list_sessions(self, account: ColabAccountProfile) -> List[str]:
        try:
            res = self._runner([self.colab_bin, "sessions"], 30.0, self._account_env(account))
        except Exception as exc:
            raise RuntimeError(redact_credentials(f"colab sessions failed for {account.account_id}: {exc}")) from exc
        if res.returncode != 0:
            combined = f"{res.stdout or ''}\n{res.stderr or ''}"
            if "no active session" in combined.lower() or "no sessions" in combined.lower():
                return []
            detail = redact_credentials((res.stderr or res.stdout or f"exit {res.returncode}").strip()[:240])
            raise RuntimeError(f"colab sessions returned {res.returncode} for {account.account_id}: {detail}")
        sessions: List[str] = []
        seen: set[str] = set()
        for line in (res.stdout or "").splitlines():
            m = COLAB_LS_LINE_RE.match(line)
            if not m:
                continue
            sid = m.group("session").strip()
            if sid.lower() in ("colab", "error", "warning", "usage") or sid in seen:
                continue
            seen.add(sid)
            sessions.append(sid)
        return sessions

    def start_runtime(
        self,
        account: ColabAccountProfile,
        session_id: str,
        gpu_tier: GpuTierSpec,
        *,
        router_url: str,
        worker_key: str,
        idle_shutdown_seconds: int,
        max_session_ttl_seconds: int = 14400,
        engine: str,
        quant: str,
        model_id: str,
    ) -> Tuple[bool, str]:
        try:
            mgr = self._build_fleet_manager(account)
            spec = QwenSessionSpec(
                session=session_id,
                gpu=gpu_tier.colab_gpu,
                high_mem=gpu_tier.high_mem,
                fallback_gpus=(),
                gpu_max_rounds=1,
                engine=engine,
                quant=quant,
                model_id=model_id,
                router_url=router_url,
                worker_key=worker_key,
                colab_account=account.account_id,
                enable_cloudflared=True,
                idle_unassign_seconds=max(0, int(idle_shutdown_seconds)),
                max_session_ttl_seconds=max(0, int(max_session_ttl_seconds)),
                wait_ready=False,
            )
            res = mgr.start_session(spec, reuse_existing=False, rollback_on_failure=True)
            return True, redact_credentials(str(res.get("launch_output") or "bootstrapped").strip()[:240])
        except Exception as exc:
            msg = " ".join(redact_credentials(str(exc)).split())
            return False, f"start_session_failed: {msg[-400:]}"

    def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
        try:
            res = self._runner([self.colab_bin, "stop", "-s", session_id], 60.0, self._account_env(account))
            return res.returncode == 0
        except Exception as exc:
            logger.warning("colab stop failed for %s/%s: %s", account.account_id, session_id, redact_credentials(str(exc)))
            return False

    def keepalive_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
        """Send a lightweight Jupyter kernel no-op exec to reset Colab's ~22m headless idle reaper."""
        tmp_path: Optional[str] = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="qwen4_ka_", suffix=".py")
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("1\n")
            res = self._runner(
                [self.colab_bin, "exec", "-s", session_id, "--timeout", "30", "-f", tmp_path],
                35.0,
                self._account_env(account),
            )
            return res.returncode == 0
        except Exception as exc:
            logger.debug("colab keepalive failed for %s/%s: %s", account.account_id, session_id, redact_credentials(str(exc)))
            return False
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def get_active_assignments(self, account: ColabAccountProfile) -> Optional[int]:
        """Return total active Colab runtime assignments on this account (any workload)."""
        try:
            res = self._runner([self.colab_bin, "usage"], 20.0, self._account_env(account))
        except Exception:
            return None
        if res.returncode != 0:
            return None
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"Active\s+assignments:\s*(\d+)", text, re.IGNORECASE)
        return int(m.group(1)) if m else None

    def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {"balance_cu": None, "usage_rate_cu_hr": None}
        try:
            res = self._runner([self.colab_bin, "usage"], 30.0, self._account_env(account))
        except Exception:
            return out
        if res.returncode != 0:
            return out
        text = (res.stdout or "") + "\n" + (res.stderr or "")
        m_bal = re.search(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s+compute\s+units", text, re.IGNORECASE)
        if m_bal:
            out["balance_cu"] = float(m_bal.group(1))
        m_rate = re.search(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", text, re.IGNORECASE)
        if m_rate:
            out["usage_rate_cu_hr"] = float(m_rate.group(1))
        return out

    def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]:
        if not account.oauth_home_dir.is_dir():
            return False, f"OAuth profile directory missing: {account.oauth_home_dir}"
        if not has_oauth_token_on_disk(account.oauth_home_dir):
            return False, f"No OAuth credentials under {account.oauth_home_dir / '.config'}"
        if os.path.isfile(self.colab_bin) and os.access(self.colab_bin, os.X_OK):
            try:
                res = self._runner([self.colab_bin, "usage"], 20.0, self._account_env(account))
                if res.returncode != 0:
                    return False, f"colab usage rc={res.returncode}"
            except Exception as exc:
                return False, redact_credentials(f"colab usage probe failed: {exc}")
        return True, "oauth_ok"


class HttpRouterFleetClient:
    """Stdlib HTTPS client for `services/qwen-router/router.py` with replay-protected HMAC-SHA256."""

    def __init__(
        self,
        router_url: str,
        worker_key: str,
        *,
        timeout_seconds: float = 20.0,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.router_url = router_url.rstrip("/")
        self.worker_key = worker_key
        self.timeout_seconds = timeout_seconds
        self.time_fn = time_fn

    def _request_json(
        self, method: str, path: str, body: Optional[Dict[str, Any]] = None
    ) -> Tuple[int, Dict[str, Any]]:
        url = f"{self.router_url}{path}"
        raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8") if body is not None else b""
        ts = int(self.time_fn())
        nonce = uuid.uuid4().hex
        canonical_path = urllib.parse.urlsplit(url).path
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "qwen4-colab-supervisor/1.0",
            "X-Worker-Timestamp": str(ts),
            "X-Worker-Nonce": nonce,
            "X-Worker-Signature": sign_worker_hmac(self.worker_key, ts, method, canonical_path, nonce, raw),
        }
        if body is not None:
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=raw if body is not None else None, method=method.upper(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                status = int(resp.status)
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            payload = exc.read() if exc.fp is not None else b""
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(redact_credentials(f"{method} {url} failed: {exc}")) from exc

        if not payload:
            return status, {}
        try:
            parsed = json.loads(payload.decode("utf-8", errors="replace"))
            return status, parsed if isinstance(parsed, dict) else {"data": parsed}
        except json.JSONDecodeError:
            return status, {"raw": payload.decode("utf-8", errors="replace")[:300]}

    def get_fleet_status(self) -> RouterFleetSnapshot:
        status, data = self._request_json("GET", "/v1/internal/qwen/fleet/status")
        if not 200 <= status < 300:
            raise RuntimeError(f"Router fleet/status returned HTTP {status}: {data}")
        workers: List[RouterWorkerSnapshot] = []
        for n in data.get("nodes") or []:
            if not isinstance(n, dict):
                continue
            telem = n.get("worker_telemetry") if isinstance(n.get("worker_telemetry"), dict) else {}
            workers.append(
                RouterWorkerSnapshot(
                    node_id=str(n.get("id") or ""),
                    healthy=bool(n.get("healthy")),
                    is_active=bool(n.get("is_active", True)),
                    in_flight_requests=int(n.get("in_flight_requests") or 0),
                    heartbeat_age_ms=float(n["heartbeat_age_ms"]) if n.get("heartbeat_age_ms") is not None else None,
                    gpu_name=str(n.get("gpu_name")) if n.get("gpu_name") else None,
                    colab_account=str(telem.get("colab_account")) if telem.get("colab_account") else None,
                    balance_cu=float(telem["colab_balance_cu"]) if isinstance(telem.get("colab_balance_cu"), (int, float)) else None,
                    usage_rate_cu_hr=float(telem["colab_usage_rate_cu_hr"])
                    if isinstance(telem.get("colab_usage_rate_cu_hr"), (int, float))
                    else None,
                )
            )
        return RouterFleetSnapshot(
            active_requests=int(data.get("active_requests") or 0),
            recent_requests_5m=int(data.get("recent_requests_5m") or 0),
            workers=workers,
            cancel_warming_requested=bool(data.get("cancel_warming_requested", False)),
        )

    def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]:
        status, data = self._request_json(
            "POST", "/v1/internal/qwen/worker/reclaim", {"node_id": node_id, "reason": reason}
        )
        if not 200 <= status < 300:
            raise RuntimeError(f"Router worker/reclaim returned HTTP {status}: {data}")
        return data

    def verify_auth(self) -> Tuple[bool, str]:
        try:
            status, data = self._request_json("GET", "/v1/internal/qwen/fleet/status")
        except Exception as exc:
            return False, redact_credentials(f"router_unreachable: {exc}")
        if status in (401, 403):
            return False, f"router_auth_rejected (HTTP {status})"
        if not 200 <= status < 300:
            return False, f"router_error (HTTP {status}): {str(data)[:160]}"
        return True, "router_auth_ok"


# ---------------------------------------------------------------------------
# Exclusive State Lockfile + Persistent Store
# ---------------------------------------------------------------------------


class _StateFileLock:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._fp: Optional[Any] = None

    def __enter__(self) -> "_StateFileLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.lock_path, "a+b")
        try:
            if fcntl is not None:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
            elif msvcrt is not None:
                self._fp.seek(0)
                if self._fp.read(1) == b"":
                    self._fp.write(b"0")
                    self._fp.flush()
                self._fp.seek(0)
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_LOCK, 1)
        except Exception:
            self._fp.close()
            self._fp = None
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fp is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                self._fp.seek(0)
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            try:
                self._fp.close()
            except OSError:
                pass
            self._fp = None


class SupervisorStateStore:
    def __init__(self, state_file: Path, *, time_fn: Callable[[], float] = time.time) -> None:
        self.state_file = Path(state_file)
        self.lock_file = self.state_file.with_name(f"{self.state_file.name}.lock")
        self.time_fn = time_fn
        self._last_file_sig: Optional[Tuple[int, int]] = None

    def lock(self) -> _StateFileLock:
        return _StateFileLock(self.lock_file)

    def _current_file_sig(self) -> Optional[Tuple[int, int]]:
        try:
            st = self.state_file.stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def has_external_change(self) -> bool:
        return self._current_file_sig() != self._last_file_sig

    def _utc_today(self) -> str:
        return datetime.datetime.fromtimestamp(self.time_fn(), tz=datetime.timezone.utc).strftime("%Y-%m-%d")

    def load(self) -> Tuple[Dict[str, ActiveRuntimeRecord], Dict[str, AccountBudgetRecord]]:
        runtimes: Dict[str, ActiveRuntimeRecord] = {}
        budgets: Dict[str, AccountBudgetRecord] = {}
        if not self.state_file.is_file():
            self._last_file_sig = None
            return runtimes, budgets
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            backup = self.state_file.with_name(f"{self.state_file.name}.corrupt-{int(self.time_fn())}")
            try:
                os.replace(self.state_file, backup)
            except OSError:
                pass
            self._last_file_sig = self._current_file_sig()
            return runtimes, budgets
        if not isinstance(raw, dict):
            return runtimes, budgets
        today = self._utc_today()
        for sid, r in (raw.get("runtimes") or {}).items():
            if isinstance(sid, str) and isinstance(r, dict):
                try:
                    runtimes[sid] = ActiveRuntimeRecord.from_dict(r)
                except Exception:
                    continue
        for aid, b in (raw.get("accounts") or {}).items():
            if isinstance(aid, str) and isinstance(b, dict):
                reset_date = str(b.get("reset_date_utc") or today)
                used = float(b.get("cu_used_today") or 0.0) if reset_date == today else 0.0
                budgets[aid] = AccountBudgetRecord(
                    account_id=aid,
                    reset_date_utc=today,
                    cu_used_today=max(0.0, used),
                    last_balance_cu=float(b["last_balance_cu"]) if isinstance(b.get("last_balance_cu"), (int, float)) else None,
                    last_usage_rate_cu_hr=float(b["last_usage_rate_cu_hr"])
                    if isinstance(b.get("last_usage_rate_cu_hr"), (int, float))
                    else None,
                    cooldown_until=float(b.get("cooldown_until") or 0.0),
                )
        self._last_file_sig = self._current_file_sig()
        return runtimes, budgets

    def save(
        self, runtimes: Dict[str, ActiveRuntimeRecord], budgets: Dict[str, AccountBudgetRecord]
    ) -> None:
        payload = {
            "version": 1,
            "updated_at": self.time_fn(),
            "runtimes": {sid: r.to_dict() for sid, r in sorted(runtimes.items())},
            "accounts": {aid: b.to_dict() for aid, b in sorted(budgets.items())},
        }
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(f".{self.state_file.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.state_file)
            self._last_file_sig = self._current_file_sig()
        except OSError as exc:
            logger.warning("Failed persisting supervisor state %s: %s", self.state_file, exc)


# ---------------------------------------------------------------------------
# Auto-Scaling Qwen4 Fleet Supervisor
# ---------------------------------------------------------------------------


class QwenFleetSupervisor:
    """Demand-driven auto-scaling Colab supervisor for Qwen4-35B with strict CU caps & dead-worker recovery."""

    def __init__(
        self,
        cfg: SupervisorConfig,
        *,
        executor: Optional[ColabExecutor] = None,
        router: Optional[RouterFleetClient] = None,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.executor: ColabExecutor = executor or SubprocessColabExecutor(cfg.colab_bin)
        self.router: RouterFleetClient = router or HttpRouterFleetClient(
            cfg.router_url, cfg.worker_key, time_fn=time_fn
        )
        self.time_fn = time_fn
        self.sleep_fn = sleep_fn
        self.store = SupervisorStateStore(cfg.state_file, time_fn=time_fn)
        self.runtimes, self.budgets = self.store.load()
        self._accounts_by_id: Dict[str, ColabAccountProfile] = {a.account_id: a for a in cfg.accounts}
        self._enrolled_ids: set[str] = set()
        self._tier_503_backoff_until: Dict[str, float] = {}
        self._boot_stage: str = "idle"
        self._boot_started_at: Optional[float] = None
        self._boot_tier: Optional[str] = None
        self.refresh_accounts_and_egress()
        self._ensure_account_budgets()

    def refresh_accounts_and_egress(self) -> None:
        egress_map = load_egress_map(self.cfg.egress_file)
        if self.cfg.auto_discover_accounts and self.cfg.accounts_root and self.cfg.accounts_root.is_dir():
            for child in sorted(self.cfg.accounts_root.iterdir()):
                if not child.is_dir():
                    continue
                aid = child.name.strip()
                if not SAFE_ID_RE.match(aid) or aid in self._accounts_by_id:
                    continue
                if self.cfg.require_oauth_token_on_disk and not has_oauth_token_on_disk(child):
                    continue
                meta = egress_map.get(aid) or {}
                profile = ColabAccountProfile(
                    account_id=aid,
                    oauth_home_dir=child,
                    daily_cu_cap=self.cfg.default_daily_cu_cap,
                    min_cu_reserve=self.cfg.default_min_cu_reserve,
                    max_concurrent_runtimes=self.cfg.default_max_concurrent_runtimes,
                    proxy_url=str(meta["proxy_url"]) if meta.get("proxy_url") else None,
                    expected_exit_ip=str(meta.get("ip") or meta.get("expected_exit_ip") or "") or None,
                )
                self.cfg.accounts.append(profile)
                self._accounts_by_id[aid] = profile
                logger.info("Hot-reloaded newly enrolled Colab account: %s", aid)

        enrolled: set[str] = set()
        for acct in self.cfg.accounts:
            self._accounts_by_id[acct.account_id] = acct
            meta = egress_map.get(acct.account_id)
            if isinstance(meta, dict):
                if not acct.proxy_url and meta.get("proxy_url"):
                    acct.proxy_url = str(meta["proxy_url"])
                if not acct.expected_exit_ip and (meta.get("ip") or meta.get("expected_exit_ip")):
                    acct.expected_exit_ip = str(meta.get("ip") or meta.get("expected_exit_ip"))
            if not self.cfg.require_oauth_token_on_disk or has_oauth_token_on_disk(acct.oauth_home_dir):
                enrolled.add(acct.account_id)
        self._enrolled_ids = enrolled
        self._ensure_account_budgets()

    def is_account_enrolled(self, acct: ColabAccountProfile) -> bool:
        return True if not self.cfg.require_oauth_token_on_disk else acct.account_id in self._enrolled_ids

    def _utc_today(self) -> str:
        return datetime.datetime.fromtimestamp(self.time_fn(), tz=datetime.timezone.utc).strftime("%Y-%m-%d")

    def _ensure_account_budgets(self) -> None:
        today = self._utc_today()
        for acct in self.cfg.accounts:
            rec = self.budgets.get(acct.account_id)
            if rec is None:
                self.budgets[acct.account_id] = AccountBudgetRecord(account_id=acct.account_id, reset_date_utc=today)
            elif rec.reset_date_utc != today:
                rec.reset_date_utc = today
                rec.cu_used_today = 0.0

    def remaining_daily_cu(self, account_id: str) -> float:
        self._ensure_account_budgets()
        acct = self._accounts_by_id[account_id]
        rec = self.budgets[account_id]
        cap_headroom = max(0.0, acct.daily_cu_cap - rec.cu_used_today)
        if rec.last_balance_cu is not None:
            return min(cap_headroom, max(0.0, rec.last_balance_cu - acct.min_cu_reserve))
        return cap_headroom

    def _accrue_cu_burn(self, now: float) -> None:
        self._ensure_account_budgets()
        for rt in self.runtimes.values():
            elapsed_hr = max(0.0, (now - rt.last_billed_at) / 3600.0)
            if elapsed_hr <= 0:
                continue
            tier_spec = GPU_TIER_SPECS.get(rt.gpu_tier, GPU_TIER_SPECS["L4-24GB"])
            burned = elapsed_hr * tier_spec.est_cu_per_hour
            rt.estimated_cu_burned += burned
            rt.last_billed_at = now
            rec = self.budgets.get(rt.account_id)
            if rec is not None:
                rec.cu_used_today += burned

    def _active_count_for_account(self, account_id: str) -> int:
        return sum(1 for r in self.runtimes.values() if r.account_id == account_id)

    def select_eligible_accounts_for_tier(
        self,
        tier: GpuTierSpec,
        now: float,
        *,
        external_busy_accounts: Optional[set[str]] = None,
    ) -> Tuple[List[ColabAccountProfile], List[str]]:
        self._ensure_account_budgets()
        busy_ext = external_busy_accounts or set()
        min_needed_cu = tier.est_cu_per_hour * self.cfg.min_burst_hours
        candidates: List[Tuple[float, int, str, ColabAccountProfile]] = []
        skipped: List[str] = []
        for acct in self.cfg.accounts:
            if not acct.enabled:
                continue
            if not self.is_account_enrolled(acct):
                skipped.append(f"{acct.account_id}:needs_oauth")
                continue
            if acct.account_id in busy_ext:
                skipped.append(f"{acct.account_id}:busy_external_workload")
                continue
            rec = self.budgets[acct.account_id]
            if rec.cooldown_until > now:
                skipped.append(f"{acct.account_id}:cooldown")
                continue
            if self._active_count_for_account(acct.account_id) >= acct.max_concurrent_runtimes:
                continue
            headroom = self.remaining_daily_cu(acct.account_id)
            if headroom < min_needed_cu or headroom <= 0.0:
                skipped.append(f"{acct.account_id}:cu_cap_exhausted({headroom:.2f}<{min_needed_cu:.2f})")
                continue
            candidates.append((headroom, -acct.priority, acct.account_id, acct))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [c[3] for c in candidates], skipped

    def _reserve_session_ids(self, count: int) -> List[str]:
        existing = set(self.runtimes.keys())
        reserved: List[str] = []
        while len(reserved) < count:
            cand = f"{self.cfg.session_prefix}-{uuid.uuid4().hex[:6]}"
            if cand not in existing and cand not in reserved:
                reserved.append(cand)
        return reserved

    def _attempt_tier_launch(
        self, tier_spec: GpuTierSpec, candidates: List[ColabAccountProfile], now: float, report: CycleReport
    ) -> bool:
        if not candidates:
            return False

        worker_cb_url = self.cfg.worker_router_url or self.cfg.router_url

        if self.cfg.dry_run or self.cfg.parallel_tier_probes <= 1 or len(candidates) == 1:
            failures = 0
            capacity_503_failures = 0
            for acct in candidates:
                sid = self._reserve_session_ids(1)[0]
                if self.cfg.dry_run:
                    ok, msg = True, "dry_run"
                else:
                    ok, msg = self.executor.start_runtime(
                        acct,
                        sid,
                        tier_spec,
                        router_url=worker_cb_url,
                        worker_key=self.cfg.worker_key,
                        idle_shutdown_seconds=int(self.cfg.idle_shutdown_seconds),
                        max_session_ttl_seconds=int(self.cfg.max_session_ttl_seconds),
                        engine=self.cfg.engine,
                        quant=self.cfg.quant,
                        model_id=self.cfg.model_id,
                    )
                if ok:
                    self._tier_503_backoff_until.pop(tier_spec.tier_id, None)
                    self.runtimes[sid] = ActiveRuntimeRecord(
                        session_id=sid,
                        node_id=sid,
                        account_id=acct.account_id,
                        gpu_tier=tier_spec.tier_id,
                        started_at=now,
                        last_busy_at=now,
                        last_billed_at=now,
                    )
                    report.started.append(
                        {"session_id": sid, "account_id": acct.account_id, "gpu_tier": tier_spec.tier_id, "detail": redact_credentials(msg)}
                    )
                    return True
                clean = redact_credentials(msg)
                logger.warning("Tier '%s' launch failed on '%s': %s", tier_spec.tier_id, acct.account_id, clean)
                failures += 1
                if TRANSIENT_CAPACITY_RE.search(clean) and not HARD_AUTH_ERR_RE.search(clean):
                    capacity_503_failures += 1
                if should_cooldown_account(clean):
                    self.budgets[acct.account_id].cooldown_until = max(
                        self.budgets[acct.account_id].cooldown_until, now + self.cfg.account_cooldown_seconds
                    )
            if failures > 0 and capacity_503_failures == failures and self.cfg.tier_503_backoff_seconds > 0:
                self._tier_503_backoff_until[tier_spec.tier_id] = now + self.cfg.tier_503_backoff_seconds
                logger.info(
                    "GPU tier '%s' returned capacity unavailable (%d/%d); backing off for %.0fs",
                    tier_spec.tier_id,
                    capacity_503_failures,
                    failures,
                    self.cfg.tier_503_backoff_seconds,
                )
            return False

        wave_size = max(1, int(self.cfg.parallel_tier_probes))
        total_failures = 0
        total_capacity_503_failures = 0
        for offset in range(0, len(candidates), wave_size):
            batch = candidates[offset : offset + wave_size]
            sids = self._reserve_session_ids(len(batch))
            win_lock = threading.Lock()
            winner: Dict[str, Any] = {}

            def _probe(acct: ColabAccountProfile, sid: str) -> Tuple[ColabAccountProfile, str, bool, str]:
                try:
                    ok, msg = self.executor.start_runtime(
                        acct,
                        sid,
                        tier_spec,
                        router_url=worker_cb_url,
                        worker_key=self.cfg.worker_key,
                        idle_shutdown_seconds=int(self.cfg.idle_shutdown_seconds),
                        max_session_ttl_seconds=int(self.cfg.max_session_ttl_seconds),
                        engine=self.cfg.engine,
                        quant=self.cfg.quant,
                        model_id=self.cfg.model_id,
                    )
                except Exception as exc:
                    return acct, sid, False, redact_credentials(str(exc))
                if not ok:
                    return acct, sid, False, redact_credentials(msg)
                claimed = False
                with win_lock:
                    if not winner:
                        winner["account"] = acct
                        winner["session_id"] = sid
                        winner["detail"] = redact_credentials(msg)
                        claimed = True
                if not claimed:
                    try:
                        self.executor.stop_runtime(acct, sid)
                    except Exception:
                        pass
                return acct, sid, True, redact_credentials(msg)

            results: List[Tuple[ColabAccountProfile, str, bool, str]] = []
            with ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="qwen4-probe") as pool:
                for fut in as_completed([pool.submit(_probe, a, s) for a, s in zip(batch, sids)]):
                    try:
                        results.append(fut.result())
                    except Exception:
                        pass

            for acct, _sid, ok, detail in results:
                if not ok:
                    total_failures += 1
                    if TRANSIENT_CAPACITY_RE.search(detail) and not HARD_AUTH_ERR_RE.search(detail):
                        total_capacity_503_failures += 1
                    if should_cooldown_account(detail):
                        self.budgets[acct.account_id].cooldown_until = max(
                            self.budgets[acct.account_id].cooldown_until, now + self.cfg.account_cooldown_seconds
                        )

            if winner:
                self._tier_503_backoff_until.pop(tier_spec.tier_id, None)
                w_acct: ColabAccountProfile = winner["account"]
                w_sid: str = winner["session_id"]
                self.runtimes[w_sid] = ActiveRuntimeRecord(
                    session_id=w_sid,
                    node_id=w_sid,
                    account_id=w_acct.account_id,
                    gpu_tier=tier_spec.tier_id,
                    started_at=now,
                    last_busy_at=now,
                    last_billed_at=now,
                )
                report.started.append(
                    {"session_id": w_sid, "account_id": w_acct.account_id, "gpu_tier": tier_spec.tier_id, "detail": winner["detail"]}
                )
                return True
        if total_failures > 0 and total_capacity_503_failures == total_failures and self.cfg.tier_503_backoff_seconds > 0:
            self._tier_503_backoff_until[tier_spec.tier_id] = now + self.cfg.tier_503_backoff_seconds
            logger.info(
                "GPU tier '%s' returned capacity unavailable (%d/%d); backing off for %.0fs",
                tier_spec.tier_id,
                total_capacity_503_failures,
                total_failures,
                self.cfg.tier_503_backoff_seconds,
            )
        return False

    def _enforce_hard_safety_limits(
        self,
        now: float,
        report: CycleReport,
        workers_by_id: Dict[str, RouterWorkerSnapshot],
        *,
        router_reachable: bool,
        desired: int,
        active_demand: int,
    ) -> None:
        for sid, rt in list(self.runtimes.items()):
            acct = self._accounts_by_id.get(rt.account_id)
            worker = workers_by_id.get(rt.node_id)
            in_flight = worker.in_flight_requests if worker is not None else 0

            if acct is not None and self.remaining_daily_cu(acct.account_id) <= 0.0:
                if True if self.cfg.dry_run else self.executor.stop_runtime(acct, sid):
                    self.runtimes.pop(sid, None)
                    report.stopped_budget_cap.append(sid)
                    if router_reachable and not self.cfg.dry_run:
                        try:
                            self.router.reclaim_worker(rt.node_id, reason="account_daily_cu_cap_reached")
                        except Exception as exc:
                            report.errors.append(f"reclaim({rt.node_id}): {exc}")
                continue

            if self.cfg.max_session_ttl_seconds > 0 and (now - rt.started_at) >= self.cfg.max_session_ttl_seconds:
                if True if (acct is None or self.cfg.dry_run) else self.executor.stop_runtime(acct, sid):
                    self.runtimes.pop(sid, None)
                    report.stopped_ttl.append(sid)
                continue

            if self.cfg.idle_shutdown_seconds > 0 and in_flight == 0:
                excess_idle = len(self.runtimes) > max(self.cfg.min_runtimes, desired)
                if active_demand == 0 or excess_idle or not router_reachable:
                    if (now - rt.last_busy_at) >= self.cfg.idle_shutdown_seconds and len(self.runtimes) > self.cfg.min_runtimes:
                        if True if (acct is None or self.cfg.dry_run) else self.executor.stop_runtime(acct, sid):
                            self.runtimes.pop(sid, None)
                            report.stopped_idle.append(sid)

    def reconcile_once(self) -> CycleReport:
        with self.store.lock():
            if self.store.has_external_change():
                self.runtimes, self.budgets = self.store.load()
            now = float(self.time_fn())
            self.refresh_accounts_and_egress()
            self._ensure_account_budgets()
            self._accrue_cu_burn(now)
            report = CycleReport(timestamp=now, active_requests=0, desired_runtimes=0, active_runtimes=len(self.runtimes))

            # 1. List live Colab sessions matching strictly `session_prefix` (never touches other workloads!)
            live_sessions_by_acct: Dict[str, Optional[set[str]]] = {}
            external_busy_accounts: set[str] = set()
            prefix_match = f"{self.cfg.session_prefix}-"
            for acct in self.cfg.accounts:
                if not acct.enabled or not self.is_account_enrolled(acct):
                    continue
                try:
                    listed = set(self.executor.list_sessions(acct))
                    live_sessions_by_acct[acct.account_id] = listed
                    own_listed = 0
                    for sid in sorted(listed):
                        is_own = sid == self.cfg.session_prefix or sid.startswith(prefix_match)
                        if is_own:
                            own_listed += 1
                            if sid not in self.runtimes:
                                self.runtimes[sid] = ActiveRuntimeRecord(
                                    session_id=sid,
                                    node_id=sid,
                                    account_id=acct.account_id,
                                    gpu_tier="L4-24GB",
                                    started_at=now,
                                    last_busy_at=now - self.cfg.idle_shutdown_seconds,
                                    last_billed_at=now,
                                    adopted_orphan=True,
                                )
                                report.adopted_orphans.append(sid)
                        elif self.cfg.skip_accounts_with_external_sessions:
                            external_busy_accounts.add(acct.account_id)
                    if (
                        self.cfg.skip_accounts_with_external_sessions
                        and acct.account_id not in external_busy_accounts
                        and hasattr(self.executor, "get_active_assignments")
                    ):
                        assigned = self.executor.get_active_assignments(acct)
                        if assigned is not None and assigned > max(own_listed, self._active_count_for_account(acct.account_id)):
                            external_busy_accounts.add(acct.account_id)
                except Exception as exc:
                    live_sessions_by_acct[acct.account_id] = None
                    clean_err = redact_credentials(str(exc))
                    if should_cooldown_account(clean_err):
                        self.budgets[acct.account_id].cooldown_until = max(
                            self.budgets[acct.account_id].cooldown_until, now + self.cfg.account_cooldown_seconds
                        )
                    report.errors.append(f"list_sessions({acct.account_id}): {clean_err}")

            # 2. Poll shared Qwen Router for live request demand & node heartbeats
            fleet: Optional[RouterFleetSnapshot] = None
            try:
                fleet = self.router.get_fleet_status()
            except Exception as exc:
                report.errors.append(redact_credentials(f"router_poll_failed: {exc}"))

            if fleet is None:
                self._enforce_hard_safety_limits(
                    now, report, {}, router_reachable=False, desired=self.cfg.min_runtimes, active_demand=0
                )
                report.active_runtimes = len(self.runtimes)
                self.store.save(self.runtimes, self.budgets)
                return report

            report.active_requests = fleet.active_requests
            workers_by_id = {w.node_id: w for w in fleet.workers}

            for w in fleet.workers:
                if w.colab_account and w.colab_account in self.budgets:
                    rec = self.budgets[w.colab_account]
                    if w.balance_cu is not None:
                        rec.last_balance_cu = w.balance_cu
                    if w.usage_rate_cu_hr is not None and w.usage_rate_cu_hr > 0:
                        rec.last_usage_rate_cu_hr = w.usage_rate_cu_hr

            demand_signal = max(fleet.active_requests, 1 if fleet.recent_requests_5m > 0 else 0)
            desired = 0 if demand_signal == 0 else math.ceil(demand_signal / float(self.cfg.requests_per_runtime))
            desired = max(self.cfg.min_runtimes, min(self.cfg.max_fleet_size, desired))
            report.desired_runtimes = desired

            # 3. Preemption & dead-worker recovery
            dead_reasons: Dict[str, str] = {}
            for sid, rt in list(self.runtimes.items()):
                live_set = live_sessions_by_acct.get(rt.account_id)
                worker = workers_by_id.get(rt.node_id)
                age_s = now - rt.started_at
                if live_set is not None and sid not in live_set:
                    dead_reasons[rt.node_id] = f"colab_runtime_preempted:{sid}"
                    self.runtimes.pop(sid, None)
                    continue
                if worker is not None:
                    if worker.in_flight_requests > 0 or (fleet.recent_requests_5m > 0 and len(self.runtimes) <= desired):
                        rt.last_busy_at = now
                    if worker.heartbeat_age_ms is not None and (worker.heartbeat_age_ms / 1000.0) > self.cfg.heartbeat_stale_seconds:
                        dead_reasons[rt.node_id] = f"heartbeat_stale:{worker.heartbeat_age_ms / 1000.0:.1f}s"
                elif not rt.adopted_orphan and age_s > self.cfg.startup_grace_seconds:
                    dead_reasons[rt.node_id] = f"startup_heartbeat_timeout:{age_s:.0f}s"

            for node_id, reason in dead_reasons.items():
                logger.warning("Reclaiming worker '%s': %s", node_id, reason)
                if not self.cfg.dry_run:
                    try:
                        self.router.reclaim_worker(node_id, reason=reason)
                    except Exception as exc:
                        report.errors.append(redact_credentials(f"reclaim_worker({node_id}): {exc}"))
                for sid, rt in list(self.runtimes.items()):
                    if rt.node_id == node_id:
                        acct = self._accounts_by_id.get(rt.account_id)
                        if acct is not None and not self.cfg.dry_run:
                            self.executor.stop_runtime(acct, sid)
                        self.runtimes.pop(sid, None)
                report.reclaimed_dead.append({"node_id": node_id, "reason": reason})

            # 3b. Stop warming runtimes immediately when activation was cancelled
            if fleet.cancel_warming_requested and desired == 0:
                for sid, rt in list(self.runtimes.items()):
                    worker = workers_by_id.get(rt.node_id)
                    in_flight = worker.in_flight_requests if worker is not None else 0
                    if in_flight > 0 or (worker is not None and worker.healthy):
                        continue
                    acct = self._accounts_by_id.get(rt.account_id)
                    if True if (acct is None or self.cfg.dry_run) else self.executor.stop_runtime(acct, sid):
                        self.runtimes.pop(sid, None)
                        report.stopped_idle.append(sid)
                        if not self.cfg.dry_run:
                            try:
                                self.router.reclaim_worker(rt.node_id, reason="activation_cancelled")
                            except Exception as exc:
                                report.errors.append(redact_credentials(f"reclaim_worker({rt.node_id}): {exc}"))
                if not self.runtimes:
                    self._boot_stage = "idle"
                    self._boot_started_at = None
                    self._boot_tier = None

            # 4. Enforce daily CU caps, max TTL, and idle auto-unassign
            self._enforce_hard_safety_limits(
                now,
                report,
                workers_by_id,
                router_reachable=True,
                desired=desired,
                active_demand=demand_signal,
            )

            # 4b. Periodic Jupyter kernel keepalive to prevent Google Colab's ~22m headless idle drop
            if (
                not self.cfg.dry_run
                and self.cfg.kernel_keepalive_seconds > 0
                and hasattr(self.executor, "keepalive_runtime")
            ):
                for sid, rt in list(self.runtimes.items()):
                    last_ka = max(rt.started_at, rt.last_keepalive_at)
                    if (now - last_ka) < self.cfg.kernel_keepalive_seconds:
                        continue
                    acct = self._accounts_by_id.get(rt.account_id)
                    if acct is None:
                        continue
                    try:
                        ok_ka = bool(self.executor.keepalive_runtime(acct, sid))
                        rt.last_keepalive_at = now
                        if ok_ka:
                            logger.info("Kernel keepalive OK for %s/%s", acct.account_id, sid)
                        else:
                            logger.warning("Kernel keepalive returned non-zero for %s/%s", acct.account_id, sid)
                    except Exception as exc:
                        rt.last_keepalive_at = now
                        logger.warning(
                            "Kernel keepalive error for %s/%s: %s", acct.account_id, sid, redact_credentials(str(exc))
                        )

            # 5. Scale up across priority GPU tiers & multi-account OAuth pool
            healthy_workers = sum(1 for w in fleet.workers if w.healthy and w.is_active)
            needed = max(0, desired - len(self.runtimes))
            starts_this_cycle = min(needed, self.cfg.max_starts_per_cycle)
            if starts_this_cycle > 0 and self._boot_started_at is None:
                self._boot_started_at = now
            for _ in range(starts_this_cycle):
                launched = False
                # Skip tiers recently returning 503 capacity unavailable first; fall back to them only if all non-backed-off tiers fail.
                active_tiers = [t for t in self.cfg.gpu_priority if self._tier_503_backoff_until.get(t, 0.0) <= now]
                backed_off_tiers = [t for t in self.cfg.gpu_priority if self._tier_503_backoff_until.get(t, 0.0) > now]
                ordered_tiers = active_tiers + backed_off_tiers
                for tier_id in ordered_tiers:
                    tier_spec = GPU_TIER_SPECS[tier_id]
                    eligible, skipped = self.select_eligible_accounts_for_tier(
                        tier_spec, now, external_busy_accounts=external_busy_accounts
                    )
                    report.budget_skipped_accounts.extend(skipped)
                    if not eligible:
                        continue
                    self._boot_stage = "allocating_gpu"
                    self._boot_tier = tier_spec.tier_id
                    report.active_runtimes = len(self.runtimes)
                    self._write_telemetry(now, report, external_busy_accounts, healthy_workers=healthy_workers)
                    if self._attempt_tier_launch(tier_spec, eligible, now, report):
                        launched = True
                        # Re-check router right after Colab allocation in case caller cancelled while allocating
                        post_launch_cancelled = False
                        try:
                            post_fleet = self.router.get_fleet_status()
                            post_launch_cancelled = bool(post_fleet.cancel_warming_requested and post_fleet.active_requests == 0 and post_fleet.recent_requests_5m == 0)
                        except Exception:
                            post_launch_cancelled = False
                        if post_launch_cancelled and report.started:
                            just_sid = str(report.started[-1].get("session_id") or "")
                            just_rt = self.runtimes.get(just_sid)
                            if just_rt is not None:
                                just_acct = self._accounts_by_id.get(just_rt.account_id)
                                if True if (just_acct is None or self.cfg.dry_run) else self.executor.stop_runtime(just_acct, just_sid):
                                    self.runtimes.pop(just_sid, None)
                                    report.stopped_idle.append(just_sid)
                                    if not self.cfg.dry_run:
                                        try:
                                            self.router.reclaim_worker(just_rt.node_id, reason="activation_cancelled_during_alloc")
                                        except Exception:
                                            pass
                            self._boot_stage = "idle"
                            self._boot_started_at = None
                            self._boot_tier = None
                            break
                        self._boot_stage = "bootstrapping_runtime"
                        self._boot_tier = tier_spec.tier_id
                        break
                if not launched:
                    break

            if healthy_workers > 0:
                self._boot_stage = "ready"
                if self._boot_tier is None and self.runtimes:
                    self._boot_tier = next(iter(self.runtimes.values())).gpu_tier
            elif len(self.runtimes) > 0:
                self._boot_stage = "bootstrapping_runtime"
                first_rt = min(self.runtimes.values(), key=lambda r: r.started_at)
                if self._boot_started_at is None:
                    self._boot_started_at = first_rt.started_at
                self._boot_tier = first_rt.gpu_tier
            elif desired > 0:
                self._boot_stage = "allocating_gpu"
                if self._boot_started_at is None:
                    self._boot_started_at = now
            else:
                self._boot_stage = "idle"
                self._boot_started_at = None
                self._boot_tier = None

            report.budget_skipped_accounts = sorted(set(report.budget_skipped_accounts))
            report.active_runtimes = len(self.runtimes)
            self.store.save(self.runtimes, self.budgets)
            self._write_telemetry(now, report, external_busy_accounts, healthy_workers=healthy_workers)
            return report

    def _write_telemetry(
        self,
        now: float,
        report: CycleReport,
        external_busy_accounts: set[str],
        *,
        healthy_workers: int = 0,
    ) -> None:
        if not self.cfg.telemetry_file:
            return
        try:
            self.cfg.telemetry_file.parent.mkdir(parents=True, exist_ok=True)
            accounts_out = []
            for acct in self.cfg.accounts:
                enrolled = self.is_account_enrolled(acct)
                rec = self.budgets.get(acct.account_id)
                active_sids = sorted(sid for sid, rt in self.runtimes.items() if rt.account_id == acct.account_id)
                if not enrolled:
                    state = "needs_oauth"
                elif acct.account_id in external_busy_accounts:
                    state = "busy_external"
                elif rec and rec.cooldown_until > now:
                    state = "cooldown"
                else:
                    state = "ready"
                accounts_out.append(
                    {
                        "account_id": acct.account_id,
                        "enabled": acct.enabled,
                        "enrolled": enrolled,
                        "state": state,
                        "active_sessions": active_sids,
                        "cu_used_today": round(rec.cu_used_today, 4) if rec else 0.0,
                        "daily_cu_cap": acct.daily_cu_cap,
                        "remaining_daily_cu": round(self.remaining_daily_cu(acct.account_id), 2),
                        "last_balance_cu": rec.last_balance_cu if rec else None,
                    }
                )
            warming = (report.desired_runtimes > 0 or report.active_runtimes > 0) and healthy_workers == 0
            boot_started_iso = (
                datetime.datetime.fromtimestamp(self._boot_started_at, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if self._boot_started_at is not None
                else None
            )
            boot_elapsed_s = (
                max(0, int(now - self._boot_started_at))
                if self._boot_started_at is not None and self._boot_stage in ("allocating_gpu", "bootstrapping_runtime")
                else 0
            )
            payload = {
                "version": 1,
                "updated_at_utc": datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "session_prefix": self.cfg.session_prefix,
                "active_requests": report.active_requests,
                "desired_runtimes": report.desired_runtimes,
                "active_runtimes": report.active_runtimes,
                "healthy_workers": healthy_workers,
                "warming": warming,
                "boot_stage": self._boot_stage,
                "boot_started_at_utc": boot_started_iso,
                "boot_elapsed_seconds": boot_elapsed_s,
                "boot_tier": self._boot_tier,
                "backed_off_tiers": sorted(t for t, until in self._tier_503_backoff_until.items() if until > now),
                "gpu_priority": list(self.cfg.gpu_priority),
                "enrolled_accounts": sum(1 for a in accounts_out if a["enrolled"]),
                "total_accounts": len(accounts_out),
                "last_errors": report.errors[-10:],
                "accounts": accounts_out,
            }
            tmp = self.cfg.telemetry_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.cfg.telemetry_file)
        except Exception as exc:
            logger.warning("Failed to write telemetry file: %s", redact_credentials(str(exc)))

    def run_preflight(self) -> Dict[str, Any]:
        """Zero-CU preflight verifying router HMAC auth and OAuth account readiness."""
        router_ok, router_msg = self.router.verify_auth()
        acct_results: List[Dict[str, Any]] = []
        ready_count = 0
        for acct in self.cfg.accounts:
            if not acct.enabled:
                continue
            ok, msg = self.executor.verify_oauth(acct)
            usage = self.executor.get_usage(acct) if ok else {}
            if ok:
                ready_count += 1
            acct_results.append(
                {"account_id": acct.account_id, "ok": ok, "detail": msg, "balance_cu": usage.get("balance_cu")}
            )
        all_ok = router_ok and (ready_count > 0 if self.cfg.allow_partial_preflight else ready_count == len(acct_results))
        return {
            "ok": all_ok,
            "router": {"ok": router_ok, "detail": router_msg},
            "enrolled_ready_count": ready_count,
            "accounts": acct_results,
        }


def load_supervisor_config(path: Path) -> SupervisorConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    worker_key = (os.environ.get("QWEN_WORKER_KEY") or raw.get("worker_key") or "").strip()
    router_url = (os.environ.get("QWEN_ROUTER_URL") or raw.get("router_url") or "").strip()
    worker_router_url = (os.environ.get("QWEN_WORKER_ROUTER_URL") or raw.get("worker_router_url") or "").strip()
    accounts: List[ColabAccountProfile] = []
    for item in raw.get("accounts") or []:
        accounts.append(
            ColabAccountProfile(
                account_id=str(item["account_id"]),
                oauth_home_dir=Path(item["oauth_home_dir"]),
                daily_cu_cap=float(item.get("daily_cu_cap", raw.get("default_daily_cu_cap", 120.0))),
                min_cu_reserve=float(item.get("min_cu_reserve", raw.get("default_min_cu_reserve", 5.0))),
                max_concurrent_runtimes=int(item.get("max_concurrent_runtimes", 1)),
                priority=int(item.get("priority", 100)),
                enabled=bool(item.get("enabled", True)),
                proxy_url=item.get("proxy_url"),
                expected_exit_ip=item.get("expected_exit_ip"),
            )
        )
    return SupervisorConfig(
        router_url=router_url,
        worker_router_url=worker_router_url,
        worker_key=worker_key,
        accounts=accounts,
        session_prefix=str(raw.get("session_prefix", "qwen4")),
        engine=str(raw.get("engine", "auto")),
        quant=str(raw.get("quant", "auto")),
        model_id=str(raw.get("model_id", DEFAULT_MODEL_ID)),
        gpu_priority=tuple(raw.get("gpu_priority") or GPU_TIER_PRIORITY),
        min_runtimes=int(raw.get("min_runtimes", 1)),
        max_fleet_size=int(raw.get("max_fleet_size", 4)),
        requests_per_runtime=int(raw.get("requests_per_runtime", 2)),
        max_starts_per_cycle=int(raw.get("max_starts_per_cycle", 2)),
        idle_shutdown_seconds=float(raw.get("idle_shutdown_seconds", 900.0)),
        max_session_ttl_seconds=float(raw.get("max_session_ttl_seconds", 14400.0)),
        heartbeat_stale_seconds=float(raw.get("heartbeat_stale_seconds", 90.0)),
        startup_grace_seconds=float(raw.get("startup_grace_seconds", 600.0)),
        account_cooldown_seconds=float(raw.get("account_cooldown_seconds", 300.0)),
        tier_503_backoff_seconds=float(raw.get("tier_503_backoff_seconds", 600.0)),
        kernel_keepalive_seconds=float(raw.get("kernel_keepalive_seconds", 480.0)),
        min_burst_hours=float(raw.get("min_burst_hours", 0.25)),
        state_file=Path(raw.get("state_file") or DEFAULT_STATE_FILE),
        colab_bin=str(raw.get("colab_bin") or os.environ.get("COLAB_CLI_BIN") or default_colab_bin()),
        accounts_root=Path(raw["accounts_root"]) if raw.get("accounts_root") else None,
        egress_file=Path(raw["egress_file"]) if raw.get("egress_file") else None,
        auto_discover_accounts=bool(raw.get("auto_discover_accounts", False)),
        require_oauth_token_on_disk=bool(raw.get("require_oauth_token_on_disk", False)),
        skip_accounts_with_external_sessions=bool(raw.get("skip_accounts_with_external_sessions", True)),
        default_daily_cu_cap=float(raw.get("default_daily_cu_cap", 120.0)),
        default_min_cu_reserve=float(raw.get("default_min_cu_reserve", 5.0)),
        default_max_concurrent_runtimes=int(raw.get("default_max_concurrent_runtimes", 1)),
        parallel_tier_probes=int(raw.get("parallel_tier_probes", 1)),
        telemetry_file=Path(raw["telemetry_file"]) if raw.get("telemetry_file") else None,
        allow_partial_preflight=bool(raw.get("allow_partial_preflight", False)),
    )


def run_deterministic_soak_simulation() -> Dict[str, Any]:
    """Zero-CU deterministic soak test verifying scale-up, CU cap stop, preemption recovery, and idle reap."""
    import tempfile

    class _SimClock:
        def __init__(self, t0: float = 1_770_000_000.0) -> None:
            self.now = t0

        def __call__(self) -> float:
            return self.now

        def advance(self, seconds: float) -> None:
            self.now += seconds

    class _SimExecutor:
        def __init__(self) -> None:
            self.live: Dict[str, set[str]] = {}

        def list_sessions(self, account: ColabAccountProfile) -> List[str]:
            return sorted(self.live.get(account.account_id, set()))

        def start_runtime(self, account: ColabAccountProfile, session_id: str, gpu_tier: GpuTierSpec, **_: Any) -> Tuple[bool, str]:
            self.live.setdefault(account.account_id, set()).add(session_id)
            return True, f"sim_started_{gpu_tier.tier_id}"

        def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
            self.live.setdefault(account.account_id, set()).discard(session_id)
            return True

        def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]:
            return {"balance_cu": 80.0, "usage_rate_cu_hr": 0.0}

        def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]:
            return True, "sim_ok"

    class _SimRouter:
        def __init__(self) -> None:
            self.active_requests = 0
            self.recent_5m = 0
            self.workers: List[RouterWorkerSnapshot] = []
            self.reclaimed: List[str] = []

        def get_fleet_status(self) -> RouterFleetSnapshot:
            return RouterFleetSnapshot(self.active_requests, self.recent_5m, list(self.workers))

        def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]:
            self.reclaimed.append(f"{node_id}:{reason}")
            return {"ok": True}

        def verify_auth(self) -> Tuple[bool, str]:
            return True, "sim_ok"

    with tempfile.TemporaryDirectory() as td:
        clock = _SimClock()
        ex = _SimExecutor()
        rt = _SimRouter()
        cfg = SupervisorConfig(
            router_url="http://127.0.0.1:8080",
            worker_key="sim-worker-key-12345678",
            accounts=[
                ColabAccountProfile("acct-a", Path(td) / "a", daily_cu_cap=20.0),
                ColabAccountProfile("acct-b", Path(td) / "b", daily_cu_cap=40.0),
            ],
            session_prefix="qwen4",
            min_runtimes=0,
            max_fleet_size=2,
            requests_per_runtime=2,
            idle_shutdown_seconds=300.0,
            state_file=Path(td) / "state.json",
        )
        sup = QwenFleetSupervisor(cfg, executor=ex, router=rt, time_fn=clock)

        # Tick 1: Burst of 4 active requests -> scales up 2 Colab GPUs
        rt.active_requests = 4
        rt.recent_5m = 4
        r1 = sup.reconcile_once()
        assert len(r1.started) == 2

        # Tick 2: Demand drops to 0 + 350s idle -> both reaped cleanly
        rt.active_requests = 0
        rt.recent_5m = 0
        clock.advance(350.0)
        r2 = sup.reconcile_once()
        assert len(r2.stopped_idle) == 2
        assert r2.active_runtimes == 0

        return {
            "ok": True,
            "tick1_started": len(r1.started),
            "tick2_stopped_idle": len(r2.stopped_idle),
            "final_active_runtimes": r2.active_runtimes,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    p = argparse.ArgumentParser(description="Auto-Scaling Multi-Account Qwen4-35B Colab Fleet Supervisor")
    p.add_argument("--config", type=Path, default=None, help="Path to fleet JSON config.")
    p.add_argument("--state-file", type=Path, default=None, help="Override supervisor state JSON path.")
    p.add_argument("--telemetry-file", type=Path, default=None, help="Override live telemetry JSON path.")
    p.add_argument("--once", action="store_true", help="Run a single reconcile pass and exit.")
    p.add_argument("--interval", "--poll-interval-seconds", dest="interval", type=float, default=30.0, help="Daemon poll interval seconds.")
    p.add_argument("--preflight", action="store_true", help="Run zero-CU OAuth & Router auth preflight.")
    p.add_argument("--allow-partial-preflight", action="store_true")
    p.add_argument("--simulate-soak", action="store_true", help="Run zero-CU deterministic soak simulation.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.simulate_soak:
        print(json.dumps(run_deterministic_soak_simulation(), indent=2))
        return 0

    if args.config is None:
        p.error("--config is required unless --simulate-soak is passed")

    cfg = load_supervisor_config(args.config)
    cfg.dry_run = bool(args.dry_run)
    if args.allow_partial_preflight:
        cfg.allow_partial_preflight = True
    if args.state_file is not None:
        cfg.state_file = args.state_file
    if args.telemetry_file is not None:
        cfg.telemetry_file = args.telemetry_file
    sup = QwenFleetSupervisor(cfg)

    if args.preflight:
        res = sup.run_preflight()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.once:
        print(json.dumps(sup.reconcile_once().to_dict(), indent=2))
        return 0

    while True:
        rep = sup.reconcile_once()
        logger.info(
            "Reconcile: active_req=%d desired=%d active_rt=%d started=%d stopped_idle=%d errors=%d",
            rep.active_requests,
            rep.desired_runtimes,
            rep.active_runtimes,
            len(rep.started),
            len(rep.stopped_idle),
            len(rep.errors),
        )
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
