"""
Shared Multi-Colab OpenAI & Anthropic Reverse Proxy + Fleet Control Plane (`router.py`).

Gives you and your friend ONE permanent API endpoint (`/v1/chat/completions`, `/v1/completions`,
`/v1/messages`, `/v1/models`) backed by 1..N elastic Google Colab GPUs hosting
`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`.

Key guarantees:
  - Zero-buffering async SSE streaming passthrough (`httpx` + FastAPI `StreamingResponse`).
  - Least-loaded healthy node selection with automatic pre-first-byte failover across live Colab GPUs.
  - Replay-protected HMAC-SHA256 (or constant-time Bearer) auth on `/v1/internal/qwen/*`.
  - Multi-user constant-time API key auth (`QWEN_CLIENT_API_KEY="konrad-key,friend-key"`) accepting
    both `Authorization: Bearer ...` (OpenAI SDK / Open WebUI / Cursor) and `x-api-key: ...` (Claude Code).
  - Live `/v1/internal/qwen/fleet/status` telemetry consumed by `qwen_fleet_supervisor.py` for
    demand-driven auto-scaling and dead/preempted runtime replacement.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import threading
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

logger = logging.getLogger("qwen4.router")

DEFAULT_MODEL_ID = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
DEFAULT_ALIASES = (
    "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    "qwen4-35b-obliterated",
    "qwen4-35b",
)

# Code- and tool-calling-safe anti-loop defaults applied to OpenAI completion requests when
# callers omit repetition guards or send disabled zero values (e.g., presence_penalty=0, top_k=0).
ANTI_LOOP_SAMPLING_DEFAULTS: Dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "min_p": 0.05,
    "top_k": 20,
    "presence_penalty": 0.25,
    "repeat_penalty": 1.05,
    "repeat_last_n": 128,
    "dry_multiplier": 0.5,
    "dry_base": 1.75,
    "dry_allowed_length": 4,
    "dry_penalty_last_n": 2048,
}


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _apply_anti_loop_sampling_defaults(
    body_bytes: bytes,
    upstream_path: str,
    config: "RouterConfig",
    *,
    engine: str = "llama_cpp",
) -> bytes:
    """Inject code-safe anti-loop sampling defaults on OpenAI endpoints without breaking callers.

    - Only touches `/v1/chat/completions` and `/v1/completions` (Anthropic `/v1/messages` untouched).
    - Supports explicit per-request opt-out via `"disable_anti_loop": true` (stripped before forward).
    - Upgrades missing or zero-protection fields (`presence_penalty <= 0`, `top_k == 0`,
      `repeat_penalty == 1.0`, missing `dry_*`) while preserving intentional caller overrides.
    """
    if not config.enable_anti_loop_defaults:
        return body_bytes
    if upstream_path.rstrip("/") not in ("/v1/chat/completions", "/v1/completions"):
        return body_bytes
    try:
        payload = json.loads(body_bytes)
    except Exception:
        return body_bytes
    if not isinstance(payload, dict):
        return body_bytes

    had_opt_out = "disable_anti_loop" in payload
    opt_out = bool(payload.pop("disable_anti_loop", False))
    if opt_out:
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    changed = had_opt_out

    def _set_if_missing(key: str, default_val: Any) -> None:
        nonlocal changed
        if key not in payload or payload[key] is None:
            payload[key] = default_val
            changed = True

    _set_if_missing("temperature", ANTI_LOOP_SAMPLING_DEFAULTS["temperature"])
    _set_if_missing("top_p", ANTI_LOOP_SAMPLING_DEFAULTS["top_p"])
    _set_if_missing("min_p", ANTI_LOOP_SAMPLING_DEFAULTS["min_p"])

    top_k_val = payload.get("top_k")
    if top_k_val is None or (_is_numeric(top_k_val) and float(top_k_val) == 0.0):
        payload["top_k"] = ANTI_LOOP_SAMPLING_DEFAULTS["top_k"]
        changed = True

    pres_val = payload.get("presence_penalty")
    if pres_val is None or (_is_numeric(pres_val) and float(pres_val) <= 0.0):
        payload["presence_penalty"] = ANTI_LOOP_SAMPLING_DEFAULTS["presence_penalty"]
        changed = True

    if engine == "vllm":
        rep_val = payload.get("repetition_penalty")
        if rep_val is None or (_is_numeric(rep_val) and float(rep_val) == 1.0):
            payload["repetition_penalty"] = ANTI_LOOP_SAMPLING_DEFAULTS["repeat_penalty"]
            changed = True
    else:
        rep_val = payload.get("repeat_penalty")
        if rep_val is None or (_is_numeric(rep_val) and float(rep_val) == 1.0):
            payload["repeat_penalty"] = ANTI_LOOP_SAMPLING_DEFAULTS["repeat_penalty"]
            changed = True

        rep_last_n = payload.get("repeat_last_n")
        if rep_last_n is None or (_is_numeric(rep_last_n) and int(rep_last_n) == 0):
            payload["repeat_last_n"] = ANTI_LOOP_SAMPLING_DEFAULTS["repeat_last_n"]
            changed = True

        _set_if_missing("dry_multiplier", ANTI_LOOP_SAMPLING_DEFAULTS["dry_multiplier"])
        _set_if_missing("dry_base", ANTI_LOOP_SAMPLING_DEFAULTS["dry_base"])
        _set_if_missing("dry_allowed_length", ANTI_LOOP_SAMPLING_DEFAULTS["dry_allowed_length"])
        _set_if_missing("dry_penalty_last_n", ANTI_LOOP_SAMPLING_DEFAULTS["dry_penalty_last_n"])

    if not changed:
        return body_bytes
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def compute_worker_hmac(
    worker_key: str,
    timestamp: int,
    method: str,
    path: str,
    nonce: str,
    raw_body: bytes,
) -> str:
    prefix = f"{timestamp}.{method.upper()}.{path}.{nonce}.".encode("utf-8")
    digest = hmac.new(worker_key.encode("utf-8"), prefix + raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _parse_csv_keys(raw: Optional[str]) -> Tuple[str, ...]:
    if not raw:
        return ()
    return tuple(k.strip() for k in raw.split(",") if k.strip())


def _is_valid_worker_url(url: str, *, allow_private: bool = True) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "reverse-ws":
        return bool(parsed.netloc and len(parsed.netloc) <= 80)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if allow_private:
        return True
    host = parsed.hostname.strip("[]").lower()
    if host in ("localhost",):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


class ReverseTunnelSession:
    """Single authenticated worker WebSocket multiplexing concurrent streaming HTTP requests."""

    def __init__(self, node_id: str, websocket: WebSocket) -> None:
        self.node_id = node_id
        self.websocket = websocket
        self._send_lock = asyncio.Lock()
        self._pending: Dict[str, asyncio.Queue[Dict[str, Any]]] = {}
        self.closed = False

    async def send_json(self, payload: Dict[str, Any]) -> None:
        async with self._send_lock:
            await self.websocket.send_text(json.dumps(payload, separators=(",", ":")))

    def open_request(self, req_id: str) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=512)
        self._pending[req_id] = q
        return q

    def close_request(self, req_id: str) -> None:
        self._pending.pop(req_id, None)

    async def dispatch_incoming(self, msg: Dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "ping":
            await self.send_json({"type": "pong", "ts": msg.get("ts")})
            return
        if mtype == "pong":
            return
        req_id = str(msg.get("req_id") or "")
        if not req_id:
            return
        q = self._pending.get(req_id)
        if q is not None:
            await q.put(msg)

    def fail_all(self, reason: str) -> None:
        self.closed = True
        for q in list(self._pending.values()):
            try:
                q.put_nowait({"type": "http_res_err", "status": 502, "error": reason})
            except asyncio.QueueFull:
                pass
        self._pending.clear()


class ReverseTunnelHub:
    """Registry of active outbound-from-Colab reverse WebSocket tunnels."""

    def __init__(self) -> None:
        self._sessions: Dict[str, ReverseTunnelSession] = {}

    def register(self, session: ReverseTunnelSession) -> None:
        old = self._sessions.get(session.node_id)
        if old is not None and old is not session:
            old.fail_all("superseded by reconnect")
        self._sessions[session.node_id] = session

    def unregister(self, session: ReverseTunnelSession) -> None:
        cur = self._sessions.get(session.node_id)
        if cur is session:
            del self._sessions[session.node_id]
        session.fail_all("worker tunnel disconnected")

    def get(self, node_id: str) -> Optional[ReverseTunnelSession]:
        sess = self._sessions.get(node_id)
        if sess is None or sess.closed:
            return None
        return sess

    def has_live(self, node_id: str) -> bool:
        return self.get(node_id) is not None


@dataclass
class RouterConfig:
    worker_key: str = ""
    client_api_keys: Tuple[str, ...] = ()
    dev_no_auth: bool = False
    heartbeat_ttl_seconds: float = 75.0
    max_consecutive_failures: int = 3
    request_timeout_seconds: float = 1200.0
    connect_timeout_seconds: float = 15.0
    sse_first_byte_fastpath_seconds: float = 5.0
    sse_keepalive_interval_seconds: float = 15.0
    allow_private_worker_urls: bool = True
    hmac_skew_seconds: int = 300
    require_explicit_activation: bool = False
    activation_lease_seconds: float = 300.0
    enable_anti_loop_defaults: bool = True

    @classmethod
    def from_env(cls) -> "RouterConfig":
        worker_key = (os.environ.get("QWEN_WORKER_KEY") or "").strip()
        client_keys = _parse_csv_keys(os.environ.get("QWEN_CLIENT_API_KEY") or os.environ.get("QWEN_API_KEY"))
        dev_no_auth = os.environ.get("QWEN_ROUTER_DEV_NO_AUTH", "0").strip().lower() in ("1", "true", "yes")
        allow_priv = os.environ.get("ALLOW_PRIVATE_WORKER_URLS", "1").strip().lower() in ("1", "true", "yes")
        require_act = os.environ.get("QWEN_REQUIRE_EXPLICIT_ACTIVATION", "0").strip().lower() in ("1", "true", "yes")
        act_lease = max(60.0, float(os.environ.get("QWEN_ACTIVATION_LEASE_SECONDS", "300")))
        enable_anti_loop = os.environ.get("QWEN_ENABLE_ANTI_LOOP_DEFAULTS", "1").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        return cls(
            worker_key=worker_key,
            client_api_keys=client_keys,
            dev_no_auth=dev_no_auth,
            heartbeat_ttl_seconds=float(os.environ.get("QWEN_HEARTBEAT_TTL_SECONDS", "75")),
            allow_private_worker_urls=allow_priv,
            require_explicit_activation=require_act,
            activation_lease_seconds=act_lease,
            enable_anti_loop_defaults=enable_anti_loop,
        )


@dataclass
class ColabWorkerNode:
    node_id: str
    label: str
    tunnel_url: str
    worker_api_key: str = ""
    provider: str = "colab"
    engine: str = "llama_cpp"
    quant: str = "Q4_K_M"
    model_id: str = DEFAULT_MODEL_ID
    models: List[str] = field(default_factory=lambda: list(DEFAULT_ALIASES))
    tier_id: str = "unknown"
    ctx_size: int = 32768
    max_concurrency: int = 2
    reported_in_flight: int = 0
    router_in_flight: int = 0
    healthy: bool = True
    reclaimed: bool = False
    reclaim_reason: Optional[str] = None
    gpu_name: str = "unknown"
    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    colab_account: Optional[str] = None
    colab_balance_cu: Optional[float] = None
    colab_usage_rate_cu_hr: Optional[float] = None
    guardrails: Dict[str, Any] = field(default_factory=dict)
    registered_at: float = 0.0
    last_heartbeat_at: float = 0.0
    total_requests: int = 0
    failed_requests: int = 0
    consecutive_failures: int = 0

    @property
    def effective_in_flight(self) -> int:
        return max(self.router_in_flight, self.reported_in_flight)

    def is_routable(
        self,
        now: float,
        *,
        heartbeat_ttl: float,
        max_failures: int,
        tunnel_hub: Optional[ReverseTunnelHub] = None,
    ) -> bool:
        if self.reclaimed or not self.healthy:
            return False
        if self.consecutive_failures >= max_failures:
            return False
        if (now - self.last_heartbeat_at) > heartbeat_ttl:
            return False
        if not self.tunnel_url:
            return False
        if self.tunnel_url.startswith("reverse-ws://"):
            return tunnel_hub is not None and tunnel_hub.has_live(self.node_id)
        return True

    def to_public_dict(
        self,
        now: float,
        *,
        heartbeat_ttl: float,
        max_failures: int,
        tunnel_hub: Optional[ReverseTunnelHub] = None,
    ) -> Dict[str, Any]:
        """Sanitized node snapshot — NEVER includes `worker_api_key`."""
        age_ms = round(max(0.0, (now - self.last_heartbeat_at) * 1000.0), 1)
        routable = self.is_routable(
            now,
            heartbeat_ttl=heartbeat_ttl,
            max_failures=max_failures,
            tunnel_hub=tunnel_hub,
        )
        mode = "reverse_ws" if self.tunnel_url.startswith("reverse-ws://") else "tunnel"
        return {
            "id": self.node_id,
            "label": self.label,
            "provider": self.provider,
            "mode": mode,
            "healthy": routable,
            "is_active": not self.reclaimed,
            "in_flight_requests": self.effective_in_flight,
            "max_concurrency": self.max_concurrency,
            "heartbeat_age_ms": age_ms,
            "engine": self.engine,
            "quant": self.quant,
            "model_id": self.model_id,
            "models": list(self.models),
            "tier_id": self.tier_id,
            "ctx_size": self.ctx_size,
            "gpu_name": self.gpu_name,
            "vram_used_gb": self.vram_used_gb,
            "vram_total_gb": self.vram_total_gb,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "consecutive_failures": self.consecutive_failures,
            "reclaim_reason": self.reclaim_reason,
            "worker_telemetry": {
                "colab_account": self.colab_account,
                "colab_balance_cu": self.colab_balance_cu,
                "colab_usage_rate_cu_hr": self.colab_usage_rate_cu_hr,
                "guardrails": dict(self.guardrails),
            },
        }


class FleetRegistry:
    """Thread-safe registry of live Colab GPU workers, active load, and replay nonce protection."""

    def __init__(
        self,
        cfg: RouterConfig,
        *,
        time_fn: Callable[[], float] = time.time,
        tunnel_hub: Optional[ReverseTunnelHub] = None,
    ) -> None:
        self.cfg = cfg
        self.time_fn = time_fn
        self.tunnel_hub = tunnel_hub
        self._lock = threading.Lock()
        self._nodes: Dict[str, ColabWorkerNode] = {}
        self._recent_requests: Deque[float] = collections.deque()
        self._activation_until: float = 0.0
        self._cancel_warming_until: float = 0.0
        self._seen_nonces: Dict[str, float] = {}

    def verify_and_record_nonce(self, nonce: str, now: float) -> bool:
        with self._lock:
            cutoff = now - float(self.cfg.hmac_skew_seconds)
            expired = [k for k, ts in self._seen_nonces.items() if ts < cutoff]
            for k in expired:
                del self._seen_nonces[k]
            if nonce in self._seen_nonces:
                return False
            self._seen_nonces[nonce] = now
            return True

    def register_or_update(self, payload: Dict[str, Any]) -> ColabWorkerNode:
        now = float(self.time_fn())
        node_id = str(payload.get("node_id") or "").strip()
        tunnel_url = str(payload.get("tunnel_url") or payload.get("url") or "").strip().rstrip("/")
        if not node_id or len(node_id) > 80:
            raise ValueError("Invalid or missing node_id")
        if not _is_valid_worker_url(tunnel_url, allow_private=self.cfg.allow_private_worker_urls):
            raise ValueError(f"Invalid or disallowed tunnel_url: '{tunnel_url}'")

        raw_models = payload.get("models")
        models = (
            [str(m).strip() for m in raw_models if str(m).strip()]
            if isinstance(raw_models, list) and raw_models
            else [str(payload.get("model_id") or DEFAULT_MODEL_ID)]
        )

        with self._lock:
            existing = self._nodes.get(node_id)
            if existing is None:
                raw_provider = str(payload.get("provider") or "colab").strip().lower() or "colab"
                node = ColabWorkerNode(
                    node_id=node_id,
                    label=str(payload.get("label") or f"Qwen4 GPU ({node_id})"),
                    tunnel_url=tunnel_url,
                    worker_api_key=str(payload.get("worker_api_key") or ""),
                    provider=raw_provider,
                    engine=str(payload.get("engine") or "llama_cpp"),
                    quant=str(payload.get("quant") or "Q4_K_M"),
                    model_id=str(payload.get("model_id") or DEFAULT_MODEL_ID),
                    models=models,
                    tier_id=str(payload.get("tier_id") or "unknown"),
                    ctx_size=max(1024, int(payload.get("ctx_size") or 32768)),
                    max_concurrency=max(1, int(payload.get("max_concurrency") or 2)),
                    reported_in_flight=max(0, int(payload.get("in_flight") or 0)),
                    healthy=bool(payload.get("healthy", True)),
                    gpu_name=str(payload.get("gpu_name") or "unknown"),
                    vram_used_gb=float(payload["vram_used_gb"]) if isinstance(payload.get("vram_used_gb"), (int, float)) else None,
                    vram_total_gb=float(payload["vram_total_gb"]) if isinstance(payload.get("vram_total_gb"), (int, float)) else None,
                    colab_account=str(payload["colab_account"]) if payload.get("colab_account") else None,
                    colab_balance_cu=float(payload["colab_balance_cu"]) if isinstance(payload.get("colab_balance_cu"), (int, float)) else None,
                    colab_usage_rate_cu_hr=float(payload["colab_usage_rate_cu_hr"])
                    if isinstance(payload.get("colab_usage_rate_cu_hr"), (int, float))
                    else None,
                    guardrails=dict(payload.get("guardrails") or {}),
                    registered_at=now,
                    last_heartbeat_at=now,
                )
                self._nodes[node_id] = node
                return node

            existing.tunnel_url = tunnel_url
            if payload.get("label"):
                existing.label = str(payload["label"])
            if payload.get("provider"):
                existing.provider = str(payload["provider"]).strip().lower() or existing.provider
            if "worker_api_key" in payload and payload["worker_api_key"]:
                existing.worker_api_key = str(payload["worker_api_key"])
            existing.engine = str(payload.get("engine") or existing.engine)
            existing.quant = str(payload.get("quant") or existing.quant)
            existing.model_id = str(payload.get("model_id") or existing.model_id)
            existing.models = models
            existing.tier_id = str(payload.get("tier_id") or existing.tier_id)
            if payload.get("ctx_size"):
                existing.ctx_size = max(1024, int(payload["ctx_size"]))
            if payload.get("max_concurrency"):
                existing.max_concurrency = max(1, int(payload["max_concurrency"]))
            existing.reported_in_flight = max(0, int(payload.get("in_flight") or 0))
            existing.healthy = bool(payload.get("healthy", True))
            existing.reclaimed = False
            existing.reclaim_reason = None
            if existing.healthy:
                existing.consecutive_failures = 0
            if payload.get("gpu_name"):
                existing.gpu_name = str(payload["gpu_name"])
            if isinstance(payload.get("vram_used_gb"), (int, float)):
                existing.vram_used_gb = float(payload["vram_used_gb"])
            if isinstance(payload.get("vram_total_gb"), (int, float)):
                existing.vram_total_gb = float(payload["vram_total_gb"])
            if payload.get("colab_account"):
                existing.colab_account = str(payload["colab_account"])
            if isinstance(payload.get("colab_balance_cu"), (int, float)):
                existing.colab_balance_cu = float(payload["colab_balance_cu"])
            if isinstance(payload.get("colab_usage_rate_cu_hr"), (int, float)):
                existing.colab_usage_rate_cu_hr = float(payload["colab_usage_rate_cu_hr"])
            if isinstance(payload.get("guardrails"), dict):
                existing.guardrails = dict(payload["guardrails"])
            existing.last_heartbeat_at = now
            return existing

    def deregister(self, node_id: str) -> bool:
        with self._lock:
            return self._nodes.pop(node_id, None) is not None

    def reclaim(self, node_id: str, reason: str) -> bool:
        with self._lock:
            node = self._nodes.get(node_id)
            if node is None:
                return False
            node.healthy = False
            node.reclaimed = True
            node.reclaim_reason = reason
            return True

    def record_client_request_arrival(self) -> None:
        now = float(self.time_fn())
        with self._lock:
            self._recent_requests.append(now)
            cutoff = now - 300.0
            while self._recent_requests and self._recent_requests[0] < cutoff:
                self._recent_requests.popleft()

    def record_activation_request(self, duration_seconds: Optional[float] = None) -> None:
        now = float(self.time_fn())
        lease = max(60.0, float(duration_seconds if duration_seconds is not None else self.cfg.activation_lease_seconds))
        with self._lock:
            self._cancel_warming_until = 0.0
            self._activation_until = max(self._activation_until, now + lease)
            self._recent_requests.append(now)
            cutoff = now - 300.0
            while self._recent_requests and self._recent_requests[0] < cutoff:
                self._recent_requests.popleft()

    def cancel_activation(self, *, stop_idle_ready: bool = False) -> Dict[str, Any]:
        now = float(self.time_fn())
        with self._lock:
            nodes_out = [
                n.to_public_dict(
                    now,
                    heartbeat_ttl=self.cfg.heartbeat_ttl_seconds,
                    max_failures=self.cfg.max_consecutive_failures,
                    tunnel_hub=self.tunnel_hub,
                )
                for n in self._nodes.values()
            ]
            healthy_nodes = [n for n in nodes_out if n["healthy"]]
            active_reqs = sum(int(n["in_flight_requests"]) for n in healthy_nodes)
            if active_reqs > 0:
                return {
                    "cancelled": False,
                    "was_warming": False,
                    "reason": "active_requests_in_flight",
                }
            was_warming = len(healthy_nodes) == 0 and self._activation_until > now
            if len(healthy_nodes) > 0 and not stop_idle_ready:
                self._activation_until = 0.0
                return {
                    "cancelled": False,
                    "was_warming": False,
                    "reason": "already_ready",
                }
            self._activation_until = 0.0
            self._recent_requests.clear()
            self._cancel_warming_until = now + 90.0
            return {
                "cancelled": True,
                "was_warming": was_warming,
                "reason": "activation_cancelled" if was_warming else ("idle_shutdown_requested" if len(healthy_nodes) > 0 else "already_cold"),
            }

    def has_active_activation_lease(self) -> bool:
        now = float(self.time_fn())
        with self._lock:
            return self._activation_until > now

    def select_candidates(self, exclude: Optional[Set[str]] = None) -> List[ColabWorkerNode]:
        now = float(self.time_fn())
        excluded = exclude or set()
        with self._lock:
            cands = [
                n
                for n in self._nodes.values()
                if n.node_id not in excluded
                and n.is_routable(
                    now,
                    heartbeat_ttl=self.cfg.heartbeat_ttl_seconds,
                    max_failures=self.cfg.max_consecutive_failures,
                    tunnel_hub=self.tunnel_hub,
                )
            ]
            # Prefer least loaded relative to concurrency, then dedicated/cloud providers over burst Colab,
            # then highest VRAM GPU (G4/H100/A100 before L4).
            cands.sort(
                key=lambda n: (
                    n.effective_in_flight / float(max(1, n.max_concurrency)),
                    0 if n.provider in ("dedicated", "runpod", "cloud", "bare_metal", "vast") else 1,
                    n.effective_in_flight,
                    -(n.vram_total_gb or 0.0),
                    n.node_id,
                )
            )
            return cands

    def acquire_node(self, node_id: str) -> None:
        with self._lock:
            n = self._nodes.get(node_id)
            if n is not None:
                n.router_in_flight += 1
                n.total_requests += 1

    def release_node(self, node_id: str, *, failed: bool = False) -> None:
        with self._lock:
            n = self._nodes.get(node_id)
            if n is not None:
                n.router_in_flight = max(0, n.router_in_flight - 1)
                if failed:
                    n.failed_requests += 1
                    n.consecutive_failures += 1
                else:
                    n.consecutive_failures = 0

    def list_models(self) -> List[Dict[str, Any]]:
        now = float(self.time_fn())
        seen: Set[str] = set()
        out: List[Dict[str, Any]] = []
        with self._lock:
            for n in self._nodes.values():
                if not n.is_routable(
                    now,
                    heartbeat_ttl=self.cfg.heartbeat_ttl_seconds,
                    max_failures=self.cfg.max_consecutive_failures,
                    tunnel_hub=self.tunnel_hub,
                ):
                    continue
                for m in n.models or [n.model_id]:
                    if m not in seen:
                        seen.add(m)
                        out.append(
                            {
                                "id": m,
                                "object": "model",
                                "created": int(n.registered_at or now),
                                "owned_by": "obliteratus-colab-fleet",
                            }
                        )
        if not out:
            for alias in DEFAULT_ALIASES:
                out.append(
                    {
                        "id": alias,
                        "object": "model",
                        "created": int(now),
                        "owned_by": "obliteratus-colab-fleet",
                    }
                )
        return out

    def snapshot_status(self) -> Dict[str, Any]:
        now = float(self.time_fn())
        with self._lock:
            cutoff = now - 300.0
            while self._recent_requests and self._recent_requests[0] < cutoff:
                self._recent_requests.popleft()
            raw_recent_5m = len(self._recent_requests)
            activation_remaining = max(0, int(round(self._activation_until - now)))
            cancel_warming_requested = self._cancel_warming_until > now
            nodes_out = [
                n.to_public_dict(
                    now,
                    heartbeat_ttl=self.cfg.heartbeat_ttl_seconds,
                    max_failures=self.cfg.max_consecutive_failures,
                    tunnel_hub=self.tunnel_hub,
                )
                for n in sorted(self._nodes.values(), key=lambda x: x.node_id)
            ]
        healthy_nodes = [n for n in nodes_out if n["healthy"]]
        active_reqs = sum(int(n["in_flight_requests"]) for n in healthy_nodes)
        total_capacity = sum(int(n["max_concurrency"]) for n in healthy_nodes)
        total_vram = round(sum(float(n["vram_total_gb"] or 0.0) for n in healthy_nodes), 2)
        gpu_tiers = sorted({str(n["tier_id"]) for n in healthy_nodes if n.get("tier_id")})
        warming = len(healthy_nodes) == 0 and (
            activation_remaining > 0 or (not self.cfg.require_explicit_activation and raw_recent_5m > 0)
        )
        effective_recent_5m = (
            raw_recent_5m
            if (len(healthy_nodes) > 0 or not self.cfg.require_explicit_activation)
            else (max(1, raw_recent_5m) if activation_remaining > 0 else 0)
        )
        state = "ready" if len(healthy_nodes) > 0 else ("warming" if warming else "cold")
        return {
            "ok": True,
            "timestamp": int(now),
            "state": state,
            "healthy_nodes": len(healthy_nodes),
            "total_nodes": len(nodes_out),
            "active_requests": active_reqs,
            "recent_requests_5m": effective_recent_5m,
            "total_capacity": total_capacity,
            "total_vram_gb": total_vram,
            "gpu_tiers": gpu_tiers,
            "warming": warming,
            "activation_lease_remaining_seconds": activation_remaining,
            "cancel_warming_requested": cancel_warming_requested,
            "require_explicit_activation": self.cfg.require_explicit_activation,
            "nodes": nodes_out,
        }


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_router_app(
    cfg: Optional[RouterConfig] = None,
    *,
    registry: Optional[FleetRegistry] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    time_fn: Callable[[], float] = time.time,
) -> FastAPI:
    config = cfg or RouterConfig.from_env()
    tunnel_hub = ReverseTunnelHub()
    reg = registry or FleetRegistry(config, time_fn=time_fn, tunnel_hub=tunnel_hub)
    if reg.tunnel_hub is None:
        reg.tunnel_hub = tunnel_hub
    owns_client = http_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owns_client:
            app.state.http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=config.connect_timeout_seconds,
                    read=config.request_timeout_seconds,
                    write=60.0,
                    pool=30.0,
                ),
                follow_redirects=True,
            )
        else:
            app.state.http_client = http_client
        try:
            yield
        finally:
            if owns_client and app.state.http_client is not None:
                await app.state.http_client.aclose()

    app = FastAPI(
        title="Qwen4-35B-OBLITERATED Multi-Colab GPU Router",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.registry = reg
    app.state.config = config
    app.state.tunnel_hub = tunnel_hub

    def _require_client_auth(request: Request) -> None:
        if config.dev_no_auth and not config.client_api_keys:
            return
        if not config.client_api_keys:
            raise HTTPException(
                status_code=503,
                detail="Router misconfigured: set QWEN_CLIENT_API_KEY (or QWEN_ROUTER_DEV_NO_AUTH=1 for local dev).",
            )
        presented = ""
        auth_hdr = request.headers.get("authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            presented = auth_hdr[7:].strip()
        if not presented:
            presented = (request.headers.get("x-api-key") or "").strip()
        if not presented or not any(hmac.compare_digest(presented, k) for k in config.client_api_keys):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    def _verify_worker_headers(headers: Any, method: str, path: str, raw_body: bytes) -> None:
        if config.dev_no_auth and not config.worker_key:
            return
        if not config.worker_key:
            raise HTTPException(status_code=503, detail="Router misconfigured: set QWEN_WORKER_KEY.")

        sig = (headers.get("x-worker-signature") or "").strip()
        ts_raw = (headers.get("x-worker-timestamp") or "").strip()
        nonce = (headers.get("x-worker-nonce") or "").strip()
        if sig and ts_raw and nonce:
            try:
                ts = int(ts_raw)
            except ValueError as exc:
                raise HTTPException(status_code=401, detail="Invalid X-Worker-Timestamp") from exc
            now = float(time_fn())
            if abs(now - ts) > config.hmac_skew_seconds:
                raise HTTPException(status_code=401, detail="Stale worker request timestamp")
            expected = compute_worker_hmac(config.worker_key, ts, method, path, nonce, raw_body)
            if not hmac.compare_digest(sig, expected):
                raise HTTPException(status_code=401, detail="Invalid worker HMAC signature")
            if not reg.verify_and_record_nonce(nonce, now):
                raise HTTPException(status_code=409, detail="Replayed worker request nonce")
            return

        presented = (headers.get("x-worker-key") or "").strip()
        if not presented:
            auth_hdr = headers.get("authorization") or ""
            if auth_hdr.lower().startswith("bearer "):
                presented = auth_hdr[7:].strip()
        if not presented or not hmac.compare_digest(presented, config.worker_key):
            raise HTTPException(status_code=401, detail="Invalid or missing worker credentials.")

    async def _require_worker_auth(request: Request) -> bytes:
        raw_body = await request.body()
        _verify_worker_headers(request.headers, request.method, request.url.path, raw_body)
        return raw_body

    # --- Liveness & Public Fleet Summary ---

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        snap = reg.snapshot_status()
        return {
            "status": "ok",
            "healthy_nodes": snap["healthy_nodes"],
            "total_nodes": snap["total_nodes"],
            "active_requests": snap["active_requests"],
        }

    @app.get("/ready")
    async def ready() -> Response:
        snap = reg.snapshot_status()
        code = 200 if snap["healthy_nodes"] > 0 else 503
        return JSONResponse(
            status_code=code,
            content={"ready": snap["healthy_nodes"] > 0, **snap},
        )

    @app.get("/fleet/summary")
    async def fleet_summary(request: Request) -> Dict[str, Any]:
        _require_client_auth(request)
        return reg.snapshot_status()

    @app.post("/fleet/activate")
    async def fleet_activate(request: Request) -> Dict[str, Any]:
        _require_client_auth(request)
        duration_s: Optional[float] = None
        try:
            raw = await request.body()
            if raw:
                payload = json.loads(raw.decode("utf-8"))
                if isinstance(payload, dict) and payload.get("lease_seconds") is not None:
                    duration_s = float(payload["lease_seconds"])
        except Exception:
            pass
        before = reg.snapshot_status()
        if before["healthy_nodes"] == 0:
            reg.record_activation_request(duration_seconds=duration_s)
        after = reg.snapshot_status()
        return {
            "ok": True,
            "state": after["state"],
            "healthy_nodes": after["healthy_nodes"],
            "warming": after["warming"],
            "already_active": before["healthy_nodes"] > 0,
            "already_warming": before["healthy_nodes"] == 0 and bool(before["warming"]),
            "activation_lease_remaining_seconds": after["activation_lease_remaining_seconds"],
        }

    @app.post("/fleet/deactivate")
    async def fleet_deactivate(request: Request) -> Dict[str, Any]:
        _require_client_auth(request)
        stop_idle_ready = False
        try:
            raw = await request.body()
            if raw:
                payload = json.loads(raw.decode("utf-8"))
                if isinstance(payload, dict) and payload.get("stop_idle_ready") is not None:
                    stop_idle_ready = bool(payload["stop_idle_ready"])
        except Exception:
            pass
        result = reg.cancel_activation(stop_idle_ready=stop_idle_ready)
        after = reg.snapshot_status()
        return {
            "ok": True,
            "cancelled": bool(result["cancelled"]),
            "was_warming": bool(result["was_warming"]),
            "reason": str(result["reason"]),
            "state": after["state"],
            "healthy_nodes": after["healthy_nodes"],
            "warming": after["warming"],
            "cancel_warming_requested": after["cancel_warming_requested"],
            "activation_lease_remaining_seconds": after["activation_lease_remaining_seconds"],
        }

    # --- Internal Worker Control Plane ---

    @app.post("/v1/internal/qwen/worker/register")
    @app.post("/v1/internal/qwen/worker/heartbeat")
    async def worker_register_or_heartbeat(request: Request) -> Dict[str, Any]:
        raw = await _require_worker_auth(request)
        try:
            payload = await request.json() if raw else {}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Payload must be a JSON object")
        try:
            node = reg.register_or_update(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"ok": True, "node_id": node.node_id, "healthy": node.healthy}

    @app.post("/v1/internal/qwen/worker/deregister")
    async def worker_deregister(request: Request) -> Dict[str, Any]:
        raw = await _require_worker_auth(request)
        payload = await request.json() if raw else {}
        node_id = str((payload or {}).get("node_id") or "").strip()
        if not node_id:
            raise HTTPException(status_code=422, detail="Missing node_id")
        removed = reg.deregister(node_id)
        return {"ok": True, "node_id": node_id, "removed": removed}

    @app.post("/v1/internal/qwen/worker/reclaim")
    async def worker_reclaim(request: Request) -> Dict[str, Any]:
        raw = await _require_worker_auth(request)
        payload = await request.json() if raw else {}
        node_id = str((payload or {}).get("node_id") or "").strip()
        reason = str((payload or {}).get("reason") or "reclaimed").strip()
        if not node_id:
            raise HTTPException(status_code=422, detail="Missing node_id")
        reclaimed = reg.reclaim(node_id, reason=reason)
        return {"ok": True, "node_id": node_id, "reclaimed": reclaimed, "reason": reason}

    @app.get("/v1/internal/qwen/fleet/status")
    async def internal_fleet_status(request: Request) -> Dict[str, Any]:
        await _require_worker_auth(request)
        return reg.snapshot_status()

    @app.websocket("/v1/internal/qwen/worker/tunnel")
    async def worker_reverse_tunnel(websocket: WebSocket) -> None:
        node_id = str(websocket.query_params.get("node_id") or "").strip()
        if not node_id or len(node_id) > 80:
            await websocket.close(code=1008, reason="Missing or invalid node_id")
            return
        try:
            _verify_worker_headers(websocket.headers, "GET", websocket.url.path, b"")
        except HTTPException as exc:
            await websocket.close(code=1008, reason=str(exc.detail)[:120])
            return

        await websocket.accept()
        session = ReverseTunnelSession(node_id, websocket)
        tunnel_hub.register(session)
        logger.info("Reverse WebSocket tunnel connected for node '%s'", node_id)
        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict):
                    await session.dispatch_incoming(msg)
        except WebSocketDisconnect:
            logger.info("Reverse WebSocket tunnel disconnected for node '%s'", node_id)
        except Exception as exc:
            logger.warning("Reverse WebSocket tunnel error for node '%s': %s", node_id, exc)
        finally:
            tunnel_hub.unregister(session)

    # --- OpenAI & Anthropic Client API Plane ---

    @app.get("/v1/models")
    async def list_models(request: Request) -> Dict[str, Any]:
        _require_client_auth(request)
        return {"object": "list", "data": reg.list_models()}

    async def _proxy_inference(request: Request, upstream_path: str) -> Response:
        _require_client_auth(request)
        initial_candidates = reg.select_candidates()
        if not initial_candidates and config.require_explicit_activation and not reg.has_active_activation_lease():
            raise HTTPException(
                status_code=503,
                detail="GPU pool is cold. Explicit activation via POST /fleet/activate is required.",
            )
        if initial_candidates or not config.require_explicit_activation:
            reg.record_client_request_arrival()
        body_bytes = await request.body()
        wants_stream = False
        try:
            parsed_req = json.loads(body_bytes)
            if isinstance(parsed_req, dict):
                wants_stream = bool(parsed_req.get("stream"))
        except Exception:
            wants_stream = False

        client: httpx.AsyncClient = app.state.http_client
        excluded: Set[str] = set()
        last_error = "No healthy Qwen4-35B Colab GPU nodes online. Start a Colab worker or wait for auto-scaler."

        while True:
            candidates = reg.select_candidates(exclude=excluded)
            if not candidates:
                raise HTTPException(status_code=503, detail=last_error)

            node = candidates[0]
            excluded.add(node.node_id)
            reg.acquire_node(node.node_id)
            node_body_bytes = _apply_anti_loop_sampling_defaults(
                body_bytes,
                upstream_path,
                config,
                engine=node.engine,
            )

            fwd_headers: Dict[str, str] = {
                "Content-Type": request.headers.get("content-type", "application/json"),
                "Accept": request.headers.get("accept", "*/*"),
            }
            if request.headers.get("anthropic-version"):
                fwd_headers["anthropic-version"] = request.headers["anthropic-version"]
            if request.headers.get("anthropic-beta"):
                fwd_headers["anthropic-beta"] = request.headers["anthropic-beta"]
            if node.worker_api_key:
                fwd_headers["Authorization"] = f"Bearer {node.worker_api_key}"
                fwd_headers["x-api-key"] = node.worker_api_key

            if node.tunnel_url.startswith("reverse-ws://"):
                session = tunnel_hub.get(node.node_id)
                if session is None:
                    reg.release_node(node.node_id, failed=True)
                    last_error = f"Colab node {node.node_id} reverse tunnel disconnected"
                    logger.warning("%s; attempting failover...", last_error)
                    continue

                req_id = uuid.uuid4().hex
                q = session.open_request(req_id)
                fastpath_timeout = (
                    min(config.request_timeout_seconds, max(0.05, float(config.sse_first_byte_fastpath_seconds)))
                    if wants_stream
                    else config.request_timeout_seconds
                )
                deferred_sse_start = False
                first_msg: Optional[Dict[str, Any]] = None
                try:
                    await session.send_json(
                        {
                            "type": "http_req",
                            "req_id": req_id,
                            "method": "POST",
                            "path": upstream_path,
                            "headers": fwd_headers,
                            "body_b64": base64.b64encode(node_body_bytes).decode("ascii"),
                        }
                    )
                    first_msg = await asyncio.wait_for(q.get(), timeout=fastpath_timeout)
                except asyncio.TimeoutError:
                    if wants_stream:
                        # Worker is actively prefilling, queuing, or paging cold mmap.
                        # Return 200 text/event-stream immediately and emit SSE keepalives
                        # so Cloudflare's 120s origin-response timeout (524) can never fire.
                        deferred_sse_start = True
                    else:
                        session.close_request(req_id)
                        reg.release_node(node.node_id, failed=True)
                        last_error = f"Colab node {node.node_id} reverse tunnel timed out waiting for headers"
                        logger.warning("%s; attempting failover...", last_error)
                        continue
                except Exception as exc:
                    session.close_request(req_id)
                    reg.release_node(node.node_id, failed=True)
                    last_error = f"Colab node {node.node_id} reverse tunnel error: {exc}"
                    logger.warning("%s; attempting failover...", last_error)
                    continue

                if deferred_sse_start:
                    resp_headers = {
                        "X-Qwen-Colab-Node": node.node_id,
                        "X-Qwen-Colab-Tier": node.tier_id,
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    }
                    is_anthropic_path = upstream_path.rstrip("/").endswith("/messages")

                    def _format_sse_error(err_status: int, err_msg: str) -> bytes:
                        clean_msg = (err_msg or f"Upstream error (HTTP {err_status})").strip()[:1000]
                        if is_anthropic_path:
                            payload = {
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error" if err_status == 400 else "api_error",
                                    "message": clean_msg,
                                },
                            }
                            return f"event: error\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")
                        payload = {
                            "error": {
                                "message": clean_msg,
                                "type": "invalid_request_error" if err_status == 400 else "server_error",
                                "code": err_status,
                            }
                        }
                        return f"data: {json.dumps(payload, separators=(',', ':'))}\n\ndata: [DONE]\n\n".encode("utf-8")

                    async def _stream_ws_body_deferred(
                        _session: ReverseTunnelSession = session,
                        _req_id: str = req_id,
                        _q: asyncio.Queue[Dict[str, Any]] = q,
                        _node_id: str = node.node_id,
                    ) -> AsyncIterator[bytes]:
                        stream_failed = False
                        finished = False
                        wait_start = time.monotonic()
                        sse_ka_interval = max(0.05, float(config.sse_keepalive_interval_seconds))
                        try:
                            # Immediately flush a keepalive comment so Cloudflare/Nginx see response bytes <120s
                            yield b": keepalive\n\n"
                            start_msg: Optional[Dict[str, Any]] = None
                            while start_msg is None:
                                remaining = config.request_timeout_seconds - (time.monotonic() - wait_start)
                                if remaining <= 0:
                                    raise asyncio.TimeoutError("Reverse tunnel prefill exceeded request_timeout_seconds")
                                step_timeout = min(remaining, sse_ka_interval)
                                try:
                                    start_msg = await asyncio.wait_for(_q.get(), timeout=step_timeout)
                                except asyncio.TimeoutError:
                                    if (config.request_timeout_seconds - (time.monotonic() - wait_start)) > 0:
                                        yield b": keepalive\n\n"
                                        continue
                                    raise

                            if start_msg.get("type") != "http_res_start":
                                stream_failed = True
                                err_txt = str(start_msg.get("error") or start_msg.get("type") or "worker tunnel error")
                                logger.warning("Deferred SSE start failed from node %s: %s", _node_id, err_txt)
                                yield _format_sse_error(502, err_txt)
                                finished = True
                                return

                            up_status = int(start_msg.get("status") or 200)
                            if up_status >= 400:
                                err_chunks: List[bytes] = []
                                err_bytes = 0
                                while err_bytes < 65536:
                                    try:
                                        item = await asyncio.wait_for(_q.get(), timeout=5.0)
                                    except asyncio.TimeoutError:
                                        break
                                    itype = str(item.get("type") or "")
                                    if itype == "http_res_chunk":
                                        raw_chunk = base64.b64decode(str(item.get("data_b64") or ""))
                                        err_chunks.append(raw_chunk)
                                        err_bytes += len(raw_chunk)
                                    elif itype in ("http_res_end", "http_res_err"):
                                        break
                                err_text = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
                                if up_status >= 500:
                                    stream_failed = True
                                yield _format_sse_error(up_status, err_text or f"Upstream returned HTTP {up_status}")
                                finished = True
                                return

                            wait_start = time.monotonic()
                            while True:
                                remaining = config.request_timeout_seconds - (time.monotonic() - wait_start)
                                if remaining <= 0:
                                    raise asyncio.TimeoutError("Reverse tunnel stream exceeded request_timeout_seconds")
                                step_timeout = min(remaining, sse_ka_interval)
                                try:
                                    item = await asyncio.wait_for(_q.get(), timeout=step_timeout)
                                except asyncio.TimeoutError:
                                    if (config.request_timeout_seconds - (time.monotonic() - wait_start)) > 0:
                                        yield b": keepalive\n\n"
                                        continue
                                    raise
                                wait_start = time.monotonic()
                                itype = str(item.get("type") or "")
                                if itype == "http_res_chunk":
                                    data_b64 = str(item.get("data_b64") or "")
                                    if data_b64:
                                        yield base64.b64decode(data_b64)
                                elif itype == "http_res_end":
                                    finished = True
                                    break
                                elif itype == "http_res_err":
                                    stream_failed = True
                                    logger.warning(
                                        "Reverse tunnel stream error from node %s: %s",
                                        _node_id,
                                        item.get("error"),
                                    )
                                    yield _format_sse_error(502, str(item.get("error") or "worker stream interrupted"))
                                    break
                        except Exception as exc:
                            stream_failed = True
                            logger.warning("Deferred SSE stream interrupted from node %s: %s", _node_id, exc)
                            raise
                        finally:
                            _session.close_request(_req_id)
                            if not finished and not _session.closed:
                                try:
                                    await _session.send_json({"type": "http_cancel", "req_id": _req_id})
                                except Exception:
                                    pass
                            reg.release_node(_node_id, failed=stream_failed)

                    return StreamingResponse(
                        _stream_ws_body_deferred(),
                        status_code=200,
                        media_type="text/event-stream",
                        headers=resp_headers,
                    )

                assert first_msg is not None
                if first_msg.get("type") != "http_res_start":
                    session.close_request(req_id)
                    reg.release_node(node.node_id, failed=True)
                    last_error = f"Colab node {node.node_id} tunnel error: {first_msg.get('error') or first_msg.get('type')}"
                    logger.warning("%s; attempting failover...", last_error)
                    continue

                status_code = int(first_msg.get("status") or 200)
                up_hdrs = {str(k).lower(): str(v) for k, v in (first_msg.get("headers") or {}).items()}
                if status_code in (502, 503, 504):
                    session.close_request(req_id)
                    reg.release_node(node.node_id, failed=True)
                    last_error = f"Colab node {node.node_id} returned HTTP {status_code}"
                    logger.warning("%s; attempting failover...", last_error)
                    continue

                content_type = up_hdrs.get("content-type", "application/json")
                resp_headers = {
                    "X-Qwen-Colab-Node": node.node_id,
                    "X-Qwen-Colab-Tier": node.tier_id,
                }
                if "text/event-stream" in content_type.lower():
                    resp_headers["Cache-Control"] = "no-cache"
                    resp_headers["X-Accel-Buffering"] = "no"

                is_sse_stream = "text/event-stream" in content_type.lower()

                async def _stream_ws_body(
                    _session: ReverseTunnelSession = session,
                    _req_id: str = req_id,
                    _q: asyncio.Queue[Dict[str, Any]] = q,
                    _node_id: str = node.node_id,
                    _is_sse: bool = is_sse_stream,
                ) -> AsyncIterator[bytes]:
                    stream_failed = False
                    finished = False
                    wait_start = time.monotonic()
                    sse_ka_interval = max(0.05, float(config.sse_keepalive_interval_seconds))
                    try:
                        while True:
                            remaining = config.request_timeout_seconds - (time.monotonic() - wait_start)
                            if remaining <= 0:
                                raise asyncio.TimeoutError("Reverse tunnel stream exceeded request_timeout_seconds")
                            step_timeout = min(remaining, sse_ka_interval) if _is_sse else remaining
                            try:
                                item = await asyncio.wait_for(_q.get(), timeout=step_timeout)
                            except asyncio.TimeoutError:
                                if _is_sse and (config.request_timeout_seconds - (time.monotonic() - wait_start)) > 0:
                                    # Emit standard SSE comment keepalive during long prompt prefills so Cloudflare/Nginx/undici never drop silent streams
                                    yield b": keepalive\n\n"
                                    continue
                                raise
                            wait_start = time.monotonic()
                            itype = str(item.get("type") or "")
                            if itype == "http_res_chunk":
                                data_b64 = str(item.get("data_b64") or "")
                                if data_b64:
                                    yield base64.b64decode(data_b64)
                            elif itype == "http_res_end":
                                finished = True
                                break
                            elif itype == "http_res_err":
                                stream_failed = True
                                logger.warning(
                                    "Reverse tunnel stream error from node %s: %s",
                                    _node_id,
                                    item.get("error"),
                                )
                                break
                    except Exception as exc:
                        stream_failed = True
                        logger.warning("Reverse tunnel stream interrupted from node %s: %s", _node_id, exc)
                        raise
                    finally:
                        _session.close_request(_req_id)
                        if not finished and not _session.closed:
                            try:
                                await _session.send_json({"type": "http_cancel", "req_id": _req_id})
                            except Exception:
                                pass
                        reg.release_node(_node_id, failed=stream_failed)

                return StreamingResponse(
                    _stream_ws_body(),
                    status_code=status_code,
                    media_type=content_type,
                    headers=resp_headers,
                )

            target_url = f"{node.tunnel_url}{upstream_path}"
            try:
                req = client.build_request("POST", target_url, headers=fwd_headers, content=node_body_bytes)
                upstream_resp = await client.send(req, stream=True)
            except (httpx.HTTPError, OSError) as exc:
                reg.release_node(node.node_id, failed=True)
                last_error = f"Colab node {node.node_id} unreachable: {exc}"
                logger.warning("%s; attempting failover...", last_error)
                continue

            if upstream_resp.status_code in (502, 503, 504):
                err_txt = (await upstream_resp.aread()).decode("utf-8", errors="replace")[:300]
                await upstream_resp.aclose()
                reg.release_node(node.node_id, failed=True)
                last_error = f"Colab node {node.node_id} returned HTTP {upstream_resp.status_code}: {err_txt}"
                logger.warning("%s; attempting failover...", last_error)
                continue

            content_type = upstream_resp.headers.get("content-type", "application/json")
            resp_headers = {
                "X-Qwen-Colab-Node": node.node_id,
                "X-Qwen-Colab-Tier": node.tier_id,
            }
            if "text/event-stream" in content_type.lower():
                resp_headers["Cache-Control"] = "no-cache"
                resp_headers["X-Accel-Buffering"] = "no"

            async def _stream_body() -> AsyncIterator[bytes]:
                stream_failed = False
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                except Exception as exc:
                    stream_failed = True
                    logger.warning("Stream interrupted from node %s: %s", node.node_id, exc)
                    raise
                finally:
                    await upstream_resp.aclose()
                    reg.release_node(node.node_id, failed=stream_failed)

            return StreamingResponse(
                _stream_body(),
                status_code=upstream_resp.status_code,
                media_type=content_type,
                headers=resp_headers,
            )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _proxy_inference(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _proxy_inference(request, "/v1/completions")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        return await _proxy_inference(request, "/v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> Response:
        return await _proxy_inference(request, "/v1/messages/count_tokens")

    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    p = argparse.ArgumentParser(description="Qwen4-35B-OBLITERATED Multi-Colab GPU Router")
    p.add_argument("--host", default=os.environ.get("QWEN_ROUTER_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("QWEN_ROUTER_PORT", "8080")))
    args = p.parse_args(argv)
    app = create_router_app()
    uvicorn.run(app, host=args.host, port=args.port, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
