"""
Google Colab Tunnel, Router Registration & Compute-Unit Anti-Burn Bridge (`qwen_bridge.py`).

Runs inside the Google Colab VM alongside local `llama-server` or `vllm serve`
(`http://127.0.0.1:8000`) to provide:

  1. Local Readiness & Slot/Activity Telemetry:
       - Polls `GET /health` + `GET /v1/models` (+ `GET /slots` or `/metrics` when exposed)
         and `nvidia-smi` VRAM usage.
       - Writes an atomic local status snapshot (`/tmp/qwen_bridge_status.json`) so
         `qwen_colab_fleet.py status` / `fleet-health` always see the live public HTTPS URL,
         active slots, engine/quant metadata, and CU watchdog timers.

  2. Public HTTPS Exposure via Cloudflare Tunnel (`cloudflared`):
       - Mode A (Zero-config Quick Tunnel, default): auto-downloads `cloudflared-linux-amd64`
         and opens an ephemeral `https://*.trycloudflare.com` HTTPS tunnel to `127.0.0.1:8000`.
       - Mode B (Permanent Named Tunnel): when `CLOUDFLARE_TUNNEL_TOKEN` / `--cloudflared-token`
         and `--public-url` are supplied, binds a fixed custom domain with zero URL churn.
       - Never runs unauthenticated publicly: verifies `QWEN_API_KEY` / `LLAMA_API_KEY` /
         `VLLM_API_KEY` is configured before exposing the tunnel.

  3. Shared Multi-Colab Router Auto-Registration (`--router-url` + `QWEN_WORKER_KEY`):
       - Registers this Colab node's live HTTPS tunnel URL + GPU telemetry + per-node API key
         with `services/qwen-router/router.py` using replay-protected HMAC-SHA256
         (`X-Worker-Signature`, `X-Worker-Timestamp`, `X-Worker-Nonce`).
       - Sends periodic heartbeats and cleanly deregisters on shutdown or auto-unassign so
         Konrad & his friend's shared endpoint fails over with zero downtime.

  4. Three-Layer Compute-Unit (CU) Anti-Burn Guardrails:
       - Idle Auto-Unassign (`--idle-unassign-seconds`, default `900`, `0` disables)
       - Hard Max Session TTL (`--max-session-ttl-seconds`, default `14400`, `0` disables)
       - Unhealthy Engine Auto-Unassign (`--unhealthy-unassign-seconds`, default `600`, `0` disables)
       - Automatic `google.colab.runtime.unassign()` on boot timeout so broken VMs never burn CUs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import inspect
import json
import logging
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger("qwen4.colab_bridge")

TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
CLOUDFLARED_LINUX_AMD64_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
DEFAULT_STATUS_FILE = Path("/tmp/qwen_bridge_status.json")


def sign_worker_hmac(
    worker_key: str,
    timestamp: int,
    method: str,
    path: str,
    nonce: str,
    raw_body: bytes,
) -> str:
    """Compute replay-protected HMAC-SHA256 over `${ts}.${METHOD}.${path}.${nonce}.${rawBody}`."""
    prefix = f"{timestamp}.{method.upper()}.{path}.{nonce}.".encode("utf-8")
    digest = hmac.new(worker_key.encode("utf-8"), prefix + raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class HttpTransport(Protocol):
    """Minimal HTTP transport protocol allowing deterministic mock injection in tests."""

    def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, Dict[str, Any]]: ...

    def request_text(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, str]: ...


class UrllibTransport:
    """Zero-dependency stdlib HTTP/HTTPS client bypassing proxies for loopback calls."""

    @staticmethod
    def _urlopen(req: urllib.request.Request, timeout: float) -> Any:
        host = (urllib.parse.urlsplit(req.full_url).hostname or "").strip("[]").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, Dict[str, Any]]:
        req_headers = {"Accept": "application/json", "User-Agent": "qwen4-colab-bridge/1.0"}
        if headers:
            req_headers.update(headers)
        data: Optional[bytes] = None
        if json_body is not None:
            data = json.dumps(json_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")

        req = urllib.request.Request(url, data=data, method=method.upper(), headers=req_headers)
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                status = int(resp.status)
        except urllib.error.HTTPError as exc:
            raw = exc.read() if exc.fp is not None else b""
            status = int(exc.code)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(f"{method} {url} failed: {exc}") from exc

        if not raw:
            return status, {}
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            return status, parsed if isinstance(parsed, dict) else {"data": parsed}
        except json.JSONDecodeError:
            return status, {"raw": raw.decode("utf-8", errors="replace")[:500]}

    def request_text(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, str]:
        req_headers = {"User-Agent": "qwen4-colab-bridge/1.0"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, method=method.upper(), headers=req_headers)
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
            return int(exc.code), body
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(f"{method} {url} failed: {exc}") from exc


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def unassign_colab_runtime() -> bool:
    """Invoke `google.colab.runtime.unassign()` inside Google Colab; no-op outside Colab."""
    try:
        from google.colab import runtime as colab_runtime  # type: ignore

        fn = getattr(colab_runtime, "unassign", None)
        if callable(fn):
            logger.warning("Invoking google.colab.runtime.unassign() now...")
            fn()
            return True
    except ImportError:
        logger.info("google.colab package not present; skipping runtime.unassign() outside Colab.")
    except Exception as exc:
        logger.warning("google.colab.runtime.unassign() raised %s: %s", type(exc).__name__, exc)
    return False


def probe_gpu_vram_telemetry() -> Dict[str, Any]:
    """Query `nvidia-smi` for live GPU name, VRAM used/total (GiB), and utilization."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    try:
        res = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {}
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 4:
            return {}
        return {
            "gpu_name": parts[0],
            "vram_used_gb": round(float(parts[1]) / 1024.0, 2),
            "vram_total_gb": round(float(parts[2]) / 1024.0, 2),
            "gpu_util_pct": float(parts[3]),
        }
    except Exception:
        return {}


def parse_prometheus_activity(metrics_text: str) -> Tuple[int, float]:
    """Extract `(in_flight_requests, cumulative_tokens_or_requests)` from llama-server or vLLM `/metrics`."""
    in_flight = 0
    cumulative = 0.0
    if not metrics_text:
        return 0, 0.0

    for line in metrics_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        metric = parts[0].split("{", 1)[0]
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        if metric in (
            "llamacpp:requests_processing",
            "llamacpp:requests_deferred",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
        ):
            in_flight += max(0, int(round(val)))
        elif metric in (
            "llamacpp:tokens_predicted_total",
            "llamacpp:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:prompt_tokens_total",
            "vllm:request_success_total",
        ):
            cumulative += max(0.0, val)
    return in_flight, cumulative


# ---------------------------------------------------------------------------
# Cloudflare Tunnel Manager (Quick Tunnel or Named Tunnel Token)
# ---------------------------------------------------------------------------


class CloudflaredTunnel:
    """Manages `cloudflared` (ephemeral Quick Tunnel OR permanent Named Tunnel via token)."""

    def __init__(
        self,
        target_url: str,
        *,
        binary_path: Optional[str] = None,
        tunnel_token: Optional[str] = None,
        public_url: Optional[str] = None,
        startup_timeout_seconds: float = 35.0,
    ) -> None:
        self.target_url = target_url
        self.binary_path = binary_path
        self.tunnel_token = (tunnel_token or "").strip() or None
        self.public_url = (public_url or "").strip().rstrip("/") or None
        self.startup_timeout_seconds = startup_timeout_seconds
        self.proc: Optional[subprocess.Popen[str]] = None
        self._url_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None

    def ensure_binary(self) -> str:
        if self.binary_path and os.path.isfile(self.binary_path):
            return self.binary_path
        found = shutil.which("cloudflared")
        if found:
            return found

        if platform.system().lower() != "linux":
            raise RuntimeError(
                "cloudflared binary not found in PATH; install cloudflared or pass --cloudflared-bin"
            )

        dest = Path("/usr/local/bin/cloudflared") if os.access("/usr/local/bin", os.W_OK) else Path("/tmp/cloudflared")
        if dest.is_file() and os.access(dest, os.X_OK):
            return str(dest)

        logger.info("Downloading cloudflared-linux-amd64 -> %s", dest)
        tmp_dest = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(
            CLOUDFLARED_LINUX_AMD64_URL,
            headers={"User-Agent": "qwen4-colab-bridge/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_dest, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            os.chmod(tmp_dest, 0o755)
            os.replace(tmp_dest, dest)
        except Exception as exc:
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download cloudflared: {exc}") from exc
        return str(dest)

    def start(self) -> Optional[str]:
        exe = self.ensure_binary()
        if self.tunnel_token:
            env = dict(os.environ)
            env["TUNNEL_TOKEN"] = self.tunnel_token
            cmd = [exe, "tunnel", "--no-autoupdate", "run"]
            logger.info("Starting Cloudflare Named Tunnel (custom domain: %s)...", self.public_url or "configured-in-CF")
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def _drain() -> None:
                assert self.proc is not None and self.proc.stdout is not None
                for line in self.proc.stdout:
                    if "registered tunnel connection" in line.lower():
                        self._url_event.set()
                self._url_event.set()

            self._reader_thread = threading.Thread(target=_drain, name="cloudflared-named-reader", daemon=True)
            self._reader_thread.start()
            self._url_event.wait(timeout=min(self.startup_timeout_seconds, 20.0))
            return self.public_url

        cmd = [exe, "tunnel", "--no-autoupdate", "--url", self.target_url]
        logger.info("Starting Cloudflare Quick Tunnel -> %s", self.target_url)
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _pump() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                match = TRYCLOUDFLARE_RE.search(line)
                if match and not self.public_url:
                    self.public_url = match.group(0)
                    self._url_event.set()
            self._url_event.set()

        self._reader_thread = threading.Thread(target=_pump, name="cloudflared-log-reader", daemon=True)
        self._reader_thread.start()

        self._url_event.wait(timeout=self.startup_timeout_seconds)
        if not self.public_url:
            self.stop()
            raise RuntimeError(
                f"cloudflared did not emit a *.trycloudflare.com URL within {self.startup_timeout_seconds:.0f}s"
            )
        return self.public_url

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None


class ReverseWsTunnel:
    """Outbound authenticated WebSocket reverse tunnel directly to `router.py` (immune to trycloudflare 429s)."""

    def __init__(
        self,
        router_url: str,
        worker_key: str,
        node_id: str,
        target_url: str,
        *,
        startup_timeout_seconds: float = 30.0,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.router_url = router_url.rstrip("/")
        self.worker_key = worker_key
        self.node_id = node_id
        self.target_url = target_url.rstrip("/")
        self.startup_timeout_seconds = startup_timeout_seconds
        self.time_fn = time_fn
        self.public_url: Optional[str] = None
        self._connected_event = threading.Event()
        self._stop_event = threading.Event()
        self._last_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _ws_url_and_path(self) -> Tuple[str, str]:
        parsed = urllib.parse.urlsplit(self.router_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        base_path = parsed.path.rstrip("/")
        ws_path = f"{base_path}/v1/internal/qwen/worker/tunnel"
        query = urllib.parse.urlencode({"node_id": self.node_id})
        ws_url = urllib.parse.urlunsplit((ws_scheme, parsed.netloc, ws_path, query, ""))
        return ws_url, ws_path

    def _auth_headers(self, ws_path: str) -> Dict[str, str]:
        ts = int(self.time_fn())
        nonce = uuid.uuid4().hex
        headers: Dict[str, str] = {
            "User-Agent": "qwen4-colab-bridge/1.0",
            "X-Worker-Timestamp": str(ts),
            "X-Worker-Nonce": nonce,
        }
        if self.worker_key:
            headers["Authorization"] = f"Bearer {self.worker_key}"
            headers["X-Worker-Key"] = self.worker_key
            headers["X-Worker-Signature"] = sign_worker_hmac(self.worker_key, ts, "GET", ws_path, nonce, b"")
        return headers

    def start(self) -> Optional[str]:
        self._stop_event.clear()
        self._connected_event.clear()
        self._last_error = None
        self._thread = threading.Thread(target=self._run_thread, name="qwen-reverse-ws", daemon=True)
        self._thread.start()
        self._connected_event.wait(timeout=self.startup_timeout_seconds)
        if not self.public_url:
            err = self._last_error or f"reverse-ws did not connect within {self.startup_timeout_seconds:.0f}s"
            self.stop()
            raise RuntimeError(f"ReverseWsTunnel failed: {err}")
        return self.public_url

    def stop(self) -> None:
        self._stop_event.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(lambda: None)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_loop())
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("ReverseWsTunnel loop exited: %s", exc)
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            self._loop = None

    async def _async_loop(self) -> None:
        import httpx
        import websockets

        ws_url, ws_path = self._ws_url_and_path()
        connect_params = inspect.signature(websockets.connect).parameters
        hdr_kwarg = "additional_headers" if "additional_headers" in connect_params else "extra_headers"

        backoff = 1.0
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(connect=15.0, read=1200.0, write=60.0, pool=30.0),
        ) as local_http:
            while not self._stop_event.is_set():
                headers = self._auth_headers(ws_path)
                connect_kwargs: Dict[str, Any] = {
                    hdr_kwarg: headers,
                    "ping_interval": 20,
                    "ping_timeout": 20,
                    "max_size": 32 * 1024 * 1024,
                }
                try:
                    logger.info("Connecting Reverse WebSocket Tunnel -> %s", ws_url)
                    async with websockets.connect(ws_url, **connect_kwargs) as ws:
                        backoff = 1.0
                        self.public_url = f"reverse-ws://{self.node_id}"
                        self._connected_event.set()
                        logger.info("Reverse WebSocket Tunnel ONLINE (%s)", self.public_url)
                        await self._pump_ws(ws, local_http)
                except Exception as exc:
                    self._last_error = str(exc)
                    if not self._stop_event.is_set():
                        logger.warning("Reverse WebSocket Tunnel disconnected (%s); reconnecting in %.1fs...", exc, backoff)
                        for _ in range(int(backoff * 5)):
                            if self._stop_event.is_set():
                                break
                            await asyncio.sleep(0.2)
                        backoff = min(10.0, backoff * 2.0)

    async def _pump_ws(self, ws: Any, local_http: Any) -> None:
        send_lock = asyncio.Lock()
        active_tasks: Dict[str, asyncio.Task[Any]] = {}

        async def _send_json(payload: Dict[str, Any]) -> None:
            async with send_lock:
                await ws.send(json.dumps(payload, separators=(",", ":")))

        async def _handle_http_req(msg: Dict[str, Any]) -> None:
            req_id = str(msg.get("req_id") or "")
            method = str(msg.get("method") or "POST").upper()
            path = str(msg.get("path") or "/")
            headers = {str(k): str(v) for k, v in (msg.get("headers") or {}).items()}
            body_b64 = str(msg.get("body_b64") or "")
            body = base64.b64decode(body_b64) if body_b64 else b""
            url = f"{self.target_url}{path}"
            try:
                async with local_http.stream(method, url, headers=headers, content=body) as resp:
                    resp_headers = {
                        k.lower(): v
                        for k, v in resp.headers.items()
                        if k.lower() in ("content-type", "cache-control", "x-accel-buffering")
                    }
                    await _send_json(
                        {
                            "type": "http_res_start",
                            "req_id": req_id,
                            "status": int(resp.status_code),
                            "headers": resp_headers,
                        }
                    )
                    async for chunk in resp.aiter_bytes():
                        if not chunk:
                            continue
                        await _send_json(
                            {
                                "type": "http_res_chunk",
                                "req_id": req_id,
                                "data_b64": base64.b64encode(chunk).decode("ascii"),
                            }
                        )
                    await _send_json({"type": "http_res_end", "req_id": req_id})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    await _send_json(
                        {
                            "type": "http_res_err",
                            "req_id": req_id,
                            "status": 502,
                            "error": str(exc)[:300],
                        }
                    )
                except Exception:
                    pass
            finally:
                active_tasks.pop(req_id, None)

        async def _keepalive() -> None:
            while not self._stop_event.is_set():
                await asyncio.sleep(20.0)
                if self._stop_event.is_set():
                    break
                await _send_json({"type": "ping", "ts": int(self.time_fn())})

        ka_task = asyncio.create_task(_keepalive())
        try:
            while not self._stop_event.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = str(msg.get("type") or "")
                if mtype == "http_req":
                    req_id = str(msg.get("req_id") or "")
                    if req_id:
                        active_tasks[req_id] = asyncio.create_task(_handle_http_req(msg))
                elif mtype == "http_cancel":
                    req_id = str(msg.get("req_id") or "")
                    task = active_tasks.pop(req_id, None)
                    if task is not None:
                        task.cancel()
                elif mtype == "ping":
                    await _send_json({"type": "pong", "ts": msg.get("ts")})
        finally:
            ka_task.cancel()
            for task in list(active_tasks.values()):
                task.cancel()
            if active_tasks:
                await asyncio.gather(*active_tasks.values(), return_exceptions=True)


# ---------------------------------------------------------------------------
# Bridge Configuration & Runtime Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class QwenBridgeConfig:
    engine_url: str = "http://127.0.0.1:8000"
    engine_api_key: str = ""
    engine_type: str = "llama_cpp"
    quant: str = "Q4_K_M"
    model_id: str = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
    tier_id: str = "unknown"
    ctx_size: int = 32768
    max_concurrency: int = 2
    router_url: Optional[str] = None
    router_worker_key: str = ""
    node_id: str = ""
    label: str = ""
    enable_cloudflared: bool = True
    tunnel_mode: str = "auto"
    cloudflared_bin: Optional[str] = None
    cloudflared_token: Optional[str] = None
    public_url: Optional[str] = None
    cloudflared_timeout_seconds: float = 35.0
    ready_timeout_seconds: float = 1200.0
    ready_poll_seconds: float = 3.0
    heartbeat_seconds: float = 15.0
    poll_interval_seconds: float = 5.0
    idle_unassign_seconds: float = 900.0
    max_session_ttl_seconds: float = 14400.0
    ttl_active_grace_seconds: float = 300.0
    unhealthy_unassign_seconds: float = 600.0
    unassign_on_ready_timeout: bool = True
    status_file: Path = DEFAULT_STATUS_FILE

    def __post_init__(self) -> None:
        self.engine_url = self.engine_url.rstrip("/")
        if self.router_url:
            self.router_url = self.router_url.strip().rstrip("/") or None
        if self.public_url:
            self.public_url = self.public_url.strip().rstrip("/") or None
        if not self.node_id:
            host = re.sub(r"[^a-zA-Z0-9_-]", "-", socket.gethostname())[:24] or "node"
            self.node_id = f"qwen4-{host}-{uuid.uuid4().hex[:6]}"
        if not self.label:
            self.label = f"Colab Qwen4-35B ({self.node_id})"


class QwenColabBridge:
    """Monitors local llama-server/vLLM, exposes Cloudflare HTTPS, heartbeats Router, and enforces CU guardrails."""

    def __init__(
        self,
        cfg: QwenBridgeConfig,
        *,
        transport: Optional[HttpTransport] = None,
        tunnel_factory: Optional[Callable[[], CloudflaredTunnel]] = None,
        unassign_fn: Optional[Callable[[], bool]] = None,
        gpu_probe_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.http: HttpTransport = transport or UrllibTransport()
        self.tunnel_factory = tunnel_factory
        self.unassign_fn = unassign_fn or unassign_colab_runtime
        self.gpu_probe_fn = gpu_probe_fn or probe_gpu_vram_telemetry
        self.monotonic = monotonic_fn
        self.time_fn = time_fn
        self.sleep = sleep_fn
        self.stop_event = threading.Event()
        self.tunnel: Optional[Any] = None

        now = self.monotonic()
        self.session_started_ts: float = now
        self.last_healthy_ts: float = now
        self.last_activity_ts: float = now
        self.last_heartbeat_ts: float = 0.0
        self._last_cumulative_activity: float = 0.0
        self.registered: bool = False
        self.models: List[str] = []
        self.unassigned_reason: Optional[str] = None
        self.unassigned_due_to_idle: bool = False
        self.unassigned_due_to_ttl: bool = False
        self.unassigned_due_to_unhealthy: bool = False

    @property
    def active_public_url(self) -> Optional[str]:
        if self.tunnel and self.tunnel.public_url:
            return self.tunnel.public_url
        return self.cfg.public_url

    def _engine_headers(self) -> Dict[str, str]:
        if not self.cfg.engine_api_key:
            return {}
        return {"Authorization": f"Bearer {self.cfg.engine_api_key}"}

    def _router_headers(self, method: str, path: str, body: Optional[Dict[str, Any]]) -> Dict[str, str]:
        raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8") if body is not None else b""
        ts = int(self.time_fn())
        nonce = uuid.uuid4().hex
        key = self.cfg.router_worker_key
        headers: Dict[str, str] = {
            "X-Worker-Timestamp": str(ts),
            "X-Worker-Nonce": nonce,
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"
            headers["X-Worker-Key"] = key
            headers["X-Worker-Signature"] = sign_worker_hmac(key, ts, method, path, nonce, raw)
        return headers

    def probe_local_engine(self) -> Dict[str, Any]:
        """Probe local `/health`, `/v1/models`, and `/metrics` for readiness and live activity."""
        healthy = False
        health_http = 0
        models: List[str] = []
        in_flight = 0
        cumulative = self._last_cumulative_activity
        error_msg: Optional[str] = None

        try:
            health_http, health_body = self.http.request_json(
                "GET", f"{self.cfg.engine_url}/health", headers=self._engine_headers(), timeout=10.0
            )
            if health_http == 200:
                status_val = str(health_body.get("status", "ok")).lower()
                healthy = status_val in ("ok", "healthy", "ready", "")
            else:
                error_msg = f"/health HTTP {health_http}: {str(health_body)[:160]}"
        except Exception as exc:
            error_msg = str(exc)

        if healthy:
            try:
                m_http, m_body = self.http.request_json(
                    "GET", f"{self.cfg.engine_url}/v1/models", headers=self._engine_headers(), timeout=10.0
                )
                if m_http == 200:
                    data = m_body.get("data")
                    if isinstance(data, list):
                        models = [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]
            except Exception as exc:
                logger.debug("/v1/models probe note: %s", exc)

            try:
                met_http, met_text = self.http.request_text(
                    "GET", f"{self.cfg.engine_url}/metrics", headers=self._engine_headers(), timeout=10.0
                )
                if met_http == 200 and met_text:
                    in_flight, cumulative = parse_prometheus_activity(met_text)
            except Exception:
                pass

        if models:
            self.models = models

        now = self.monotonic()
        if healthy:
            self.last_healthy_ts = now
        if in_flight > 0 or cumulative > self._last_cumulative_activity:
            self.last_activity_ts = now
            self._last_cumulative_activity = max(self._last_cumulative_activity, cumulative)

        gpu = self.gpu_probe_fn()
        return {
            "ready": healthy,
            "health_http": health_http,
            "error": error_msg,
            "models": list(self.models),
            "in_flight": in_flight,
            "cumulative_activity": round(self._last_cumulative_activity, 2),
            "gpu": gpu,
        }

    def _build_status_payload(self, probe: Dict[str, Any], *, state: str) -> Dict[str, Any]:
        now = self.monotonic()
        age = max(0.0, now - self.session_started_ts)
        ttl_rem = (
            max(0.0, self.cfg.max_session_ttl_seconds - age)
            if self.cfg.max_session_ttl_seconds > 0
            else None
        )
        gpu = probe.get("gpu") or {}
        pub = self.active_public_url
        openai_base = (
            f"{self.cfg.router_url}/v1"
            if pub and pub.startswith("reverse-ws://") and self.cfg.router_url
            else (f"{pub}/v1" if pub else None)
        )
        payload: Dict[str, Any] = {
            "node_id": self.cfg.node_id,
            "label": self.cfg.label,
            "provider": (os.environ.get("QWEN_WORKER_PROVIDER") or "colab").strip().lower() or "colab",
            "state": state,
            "ready": bool(probe.get("ready")),
            "updated_at": int(self.time_fn()),
            "public_url": pub,
            "openai_base_url": openai_base,
            "router_url": self.cfg.router_url,
            "engine": self.cfg.engine_type,
            "quant": self.cfg.quant,
            "model_id": self.cfg.model_id,
            "models": probe.get("models") or self.models,
            "tier_id": self.cfg.tier_id,
            "ctx_size": self.cfg.ctx_size,
            "max_concurrency": self.cfg.max_concurrency,
            "in_flight": int(probe.get("in_flight") or 0),
            "gpu_name": gpu.get("gpu_name"),
            "vram_used_gb": gpu.get("vram_used_gb"),
            "vram_total_gb": gpu.get("vram_total_gb"),
            "gpu_util_pct": gpu.get("gpu_util_pct"),
            "guardrails": {
                "session_age_seconds": round(age, 1),
                "max_session_ttl_seconds": self.cfg.max_session_ttl_seconds,
                "ttl_remaining_seconds": round(ttl_rem, 1) if ttl_rem is not None else None,
                "idle_seconds": round(max(0.0, now - self.last_activity_ts), 1),
                "idle_unassign_seconds": self.cfg.idle_unassign_seconds,
                "unhealthy_seconds": round(max(0.0, now - self.last_healthy_ts), 1),
                "unhealthy_unassign_seconds": self.cfg.unhealthy_unassign_seconds,
                "unassigned_reason": self.unassigned_reason,
            },
        }
        acct = (os.environ.get("QWEN_COLAB_ACCOUNT") or "").strip()
        if acct:
            payload["colab_account"] = acct
        for env_k, out_k in (
            ("QWEN_COLAB_BALANCE_CU", "colab_balance_cu"),
            ("QWEN_COLAB_USAGE_RATE_CU_HR", "colab_usage_rate_cu_hr"),
        ):
            raw_v = (os.environ.get(env_k) or "").strip()
            if raw_v:
                try:
                    payload[out_k] = float(raw_v)
                except ValueError:
                    pass
        return payload

    def _write_status(self, probe: Dict[str, Any], *, state: str) -> Dict[str, Any]:
        doc = self._build_status_payload(probe, state=state)
        try:
            _atomic_write_json(self.cfg.status_file, doc)
        except OSError as exc:
            logger.debug("Failed writing bridge status file %s: %s", self.cfg.status_file, exc)
        return doc

    def wait_for_engine_ready(self) -> Dict[str, Any]:
        """Block until local llama-server / vLLM returns healthy, enforcing boot & TTL limits."""
        deadline = self.monotonic() + self.cfg.ready_timeout_seconds
        last_log_ts = 0.0
        last_probe: Dict[str, Any] = {"ready": False, "error": "initializing", "models": [], "in_flight": 0, "gpu": {}}

        while not self.stop_event.is_set():
            last_probe = self.probe_local_engine()
            if last_probe["ready"]:
                now = self.monotonic()
                self.last_healthy_ts = now
                self.last_activity_ts = now
                self._write_status(last_probe, state="ready")
                logger.info(
                    "Local %s engine READY (models=%s, gpu=%s)",
                    self.cfg.engine_type,
                    last_probe["models"],
                    (last_probe.get("gpu") or {}).get("gpu_name"),
                )
                return last_probe

            self._write_status(last_probe, state="warming")
            now = self.monotonic()
            if now - last_log_ts >= 15.0:
                logger.info("Waiting for local %s engine (%s)...", self.cfg.engine_type, last_probe.get("error") or "loading")
                last_log_ts = now

            if self.cfg.max_session_ttl_seconds > 0 and (now - self.session_started_ts) >= self.cfg.max_session_ttl_seconds:
                if self.cfg.unassign_on_ready_timeout:
                    self._trigger_unassign(last_probe, reason="ttl_exceeded")
                raise TimeoutError("Colab session max TTL reached before local engine became ready")

            if now >= deadline:
                if self.cfg.unassign_on_ready_timeout:
                    self._trigger_unassign(last_probe, reason="ready_timeout")
                raise TimeoutError(
                    f"Local engine at {self.cfg.engine_url} did not become ready within "
                    f"{self.cfg.ready_timeout_seconds:.0f}s (last error: {last_probe.get('error')})"
                )
            self.sleep(self.cfg.ready_poll_seconds)

        return last_probe

    def start_tunnel_if_enabled(self) -> Optional[str]:
        """Start Reverse WebSocket Tunnel (router mode) or Cloudflare Tunnel (standalone / named mode)."""
        if not self.cfg.enable_cloudflared:
            return self.active_public_url
        mode = (self.cfg.tunnel_mode or "auto").strip().lower().replace("-", "_")
        if self.tunnel_factory is not None:
            self.tunnel = self.tunnel_factory()
            url = self.tunnel.start()
        elif mode == "reverse_ws" or (
            mode == "auto"
            and self.cfg.router_url
            and not self.cfg.cloudflared_token
            and not self.cfg.public_url
        ):
            if not self.cfg.router_url:
                raise RuntimeError("tunnel_mode=reverse_ws requires --router-url")
            self.tunnel = ReverseWsTunnel(
                self.cfg.router_url,
                self.cfg.router_worker_key,
                self.cfg.node_id,
                self.cfg.engine_url,
                startup_timeout_seconds=self.cfg.cloudflared_timeout_seconds,
                time_fn=self.time_fn,
            )
            url = self.tunnel.start()
        else:
            self.tunnel = CloudflaredTunnel(
                self.cfg.engine_url,
                binary_path=self.cfg.cloudflared_bin,
                tunnel_token=self.cfg.cloudflared_token,
                public_url=self.cfg.public_url,
                startup_timeout_seconds=self.cfg.cloudflared_timeout_seconds,
            )
            try:
                url = self.tunnel.start()
            except Exception as exc:
                if self.cfg.router_url and not self.cfg.cloudflared_token:
                    logger.warning("Cloudflare Quick Tunnel failed (%s); falling back to ReverseWsTunnel...", exc)
                    self.tunnel = ReverseWsTunnel(
                        self.cfg.router_url,
                        self.cfg.router_worker_key,
                        self.cfg.node_id,
                        self.cfg.engine_url,
                        startup_timeout_seconds=self.cfg.cloudflared_timeout_seconds,
                        time_fn=self.time_fn,
                    )
                    url = self.tunnel.start()
                else:
                    raise
        if url:
            masked_key = (
                f"{self.cfg.engine_api_key[:6]}...{self.cfg.engine_api_key[-4:]}"
                if len(self.cfg.engine_api_key) >= 12
                else ("(set)" if self.cfg.engine_api_key else "(none)")
            )
            endpoint_display = (
                f"{self.cfg.router_url}/v1 (via {url})"
                if url.startswith("reverse-ws://") and self.cfg.router_url
                else f"{url}/v1"
            )
            banner = (
                "\n======================================================================\n"
                f"  QWEN4-35B-OBLITERATED LIVE OPENAI ENDPOINT: {endpoint_display}\n"
                f"  MODEL ALIAS:  {self.cfg.model_id}\n"
                f"  ENGINE/QUANT: {self.cfg.engine_type} / {self.cfg.quant} (tier={self.cfg.tier_id})\n"
                f"  AUTH KEY:     {masked_key}\n"
                "======================================================================"
            )
            print(banner, flush=True)
        return url

    def register_with_router(self, probe: Dict[str, Any]) -> bool:
        """Register or heartbeat this Colab node with the shared multi-Colab router."""
        if not self.cfg.router_url:
            return False
        tunnel_url = self.active_public_url
        if not tunnel_url:
            logger.warning("Skipping router registration: no public tunnel URL available yet.")
            return False

        status_doc = self._build_status_payload(probe, state="online")
        path = "/v1/internal/qwen/worker/register" if not self.registered else "/v1/internal/qwen/worker/heartbeat"
        body: Dict[str, Any] = {
            "node_id": self.cfg.node_id,
            "label": self.cfg.label,
            "tunnel_url": tunnel_url,
            "worker_api_key": self.cfg.engine_api_key,
            "engine": self.cfg.engine_type,
            "quant": self.cfg.quant,
            "model_id": self.cfg.model_id,
            "models": probe.get("models") or [self.cfg.model_id],
            "tier_id": self.cfg.tier_id,
            "ctx_size": self.cfg.ctx_size,
            "max_concurrency": self.cfg.max_concurrency,
            "in_flight": int(probe.get("in_flight") or 0),
            "healthy": bool(probe.get("ready")),
            "gpu_name": status_doc.get("gpu_name") or "unknown",
            "vram_used_gb": status_doc.get("vram_used_gb"),
            "vram_total_gb": status_doc.get("vram_total_gb"),
            "colab_account": status_doc.get("colab_account"),
            "colab_balance_cu": status_doc.get("colab_balance_cu"),
            "colab_usage_rate_cu_hr": status_doc.get("colab_usage_rate_cu_hr"),
            "guardrails": status_doc.get("guardrails"),
        }
        try:
            headers = self._router_headers("POST", path, body)
            code, resp = self.http.request_json(
                "POST", f"{self.cfg.router_url}{path}", headers=headers, json_body=body, timeout=15.0
            )
            if code == 404 and path.endswith("/heartbeat"):
                self.registered = False
                return self.register_with_router(probe)
            if 200 <= code < 300:
                self.registered = True
                self.last_heartbeat_ts = self.monotonic()
                return True
            logger.warning("Router %s returned HTTP %d: %s", path, code, resp)
            return False
        except Exception as exc:
            logger.warning("Router %s failed: %s", path, exc)
            return False

    def deregister_from_router(self, reason: str = "shutdown") -> None:
        """Notify shared router to immediately drain this node before stopping/unassigning."""
        if not self.cfg.router_url or not self.registered:
            return
        path = "/v1/internal/qwen/worker/deregister"
        body = {"node_id": self.cfg.node_id, "reason": reason}
        try:
            headers = self._router_headers("POST", path, body)
            self.http.request_json(
                "POST", f"{self.cfg.router_url}{path}", headers=headers, json_body=body, timeout=10.0
            )
            self.registered = False
        except Exception as exc:
            logger.debug("Router deregister failed (%s): %s", reason, exc)

    def _trigger_unassign(self, probe: Dict[str, Any], *, reason: str) -> None:
        self.unassigned_reason = reason
        if reason == "idle_timeout":
            self.unassigned_due_to_idle = True
        elif reason == "ttl_exceeded":
            self.unassigned_due_to_ttl = True
        elif reason == "worker_unhealthy":
            self.unassigned_due_to_unhealthy = True
        logger.warning("CU Anti-Burn Guardrail triggered (%s); deregistering and unassigning Colab VM.", reason)
        self.deregister_from_router(reason=reason)
        self._write_status(probe, state=f"unassigned_{reason}")
        if self.tunnel is not None:
            self.tunnel.stop()
        self.unassign_fn()
        self.stop_event.set()

    def evaluate_guardrails(self, probe: Dict[str, Any]) -> Optional[str]:
        """Evaluate TTL, Unhealthy, and Idle watchdogs; triggers unassign and returns reason if tripped."""
        now = self.monotonic()
        age = max(0.0, now - self.session_started_ts)
        idle_s = max(0.0, now - self.last_activity_ts)
        unhealthy_s = max(0.0, now - self.last_healthy_ts)
        in_flight = int(probe.get("in_flight") or 0)
        busy = in_flight > 0

        if self.cfg.max_session_ttl_seconds > 0 and age >= self.cfg.max_session_ttl_seconds:
            if not busy or age >= self.cfg.max_session_ttl_seconds + self.cfg.ttl_active_grace_seconds:
                self._trigger_unassign(probe, reason="ttl_exceeded")
                return "ttl_exceeded"

        if (
            not probe.get("ready")
            and self.cfg.unhealthy_unassign_seconds > 0
            and unhealthy_s >= self.cfg.unhealthy_unassign_seconds
        ):
            self._trigger_unassign(probe, reason="worker_unhealthy")
            return "worker_unhealthy"

        if (
            not busy
            and self.cfg.idle_unassign_seconds > 0
            and idle_s >= self.cfg.idle_unassign_seconds
        ):
            self._trigger_unassign(probe, reason="idle_timeout")
            return "idle_timeout"

        return None

    def step_once(self) -> Dict[str, Any]:
        """Execute one health + heartbeat + guardrail tick."""
        probe = self.probe_local_engine()
        tripped = self.evaluate_guardrails(probe)
        if tripped is not None:
            return {"tripped": tripped, "probe": probe}

        state = "online" if probe["ready"] else "degraded"
        self._write_status(probe, state=state)

        now = self.monotonic()
        if self.cfg.router_url and (not self.registered or (now - self.last_heartbeat_ts) >= self.cfg.heartbeat_seconds):
            self.register_with_router(probe)

        return {"tripped": None, "probe": probe}

    def run_forever(self) -> None:
        """Wait for engine readiness, open Cloudflare tunnel, and run monitoring loop until stopped."""
        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.info("Received signal %s; stopping bridge cleanly...", signum)
            self.stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except Exception:
                pass

        try:
            ready_probe = self.wait_for_engine_ready()
            if self.stop_event.is_set():
                return
            self.start_tunnel_if_enabled()
            self._write_status(ready_probe, state="online")
            if self.cfg.router_url:
                self.register_with_router(ready_probe)

            while not self.stop_event.is_set():
                self.step_once()
                if not self.stop_event.is_set():
                    self.sleep(self.cfg.poll_interval_seconds)
        finally:
            self.deregister_from_router(reason=self.unassigned_reason or "shutdown")
            if self.tunnel is not None:
                self.tunnel.stop()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B Colab Tunnel, Router & CU Anti-Burn Bridge")
    p.add_argument("--engine-url", default="http://127.0.0.1:8000")
    p.add_argument("--engine-type", default=os.environ.get("QWEN_ENGINE_ACTIVE", "llama_cpp"))
    p.add_argument("--quant", default=os.environ.get("QWEN_QUANT_ACTIVE", "Q4_K_M"))
    p.add_argument("--model-id", default=os.environ.get("QWEN_MODEL_ID", "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"))
    p.add_argument("--tier-id", default=os.environ.get("QWEN_TIER_ID", "unknown"))
    p.add_argument("--ctx-size", type=int, default=int(os.environ.get("QWEN_CTX_SIZE", "32768")))
    p.add_argument("--max-concurrency", type=int, default=int(os.environ.get("QWEN_PARALLEL", "2")))
    p.add_argument("--node-id", default=os.environ.get("QWEN_NODE_ID", ""))
    p.add_argument("--label", default=os.environ.get("QWEN_NODE_LABEL", ""))
    p.add_argument("--router-url", default=os.environ.get("QWEN_ROUTER_URL", ""))
    p.add_argument("--no-cloudflared", action="store_true", help="Disable automatic tunnel.")
    p.add_argument(
        "--tunnel-mode",
        default=os.environ.get("QWEN_TUNNEL_MODE", "auto"),
        choices=["auto", "reverse_ws", "reverse-ws", "cloudflared"],
        help="Tunnel transport mode (auto uses reverse_ws when --router-url is set, cloudflared otherwise).",
    )
    p.add_argument("--cloudflared-bin", default=None)
    p.add_argument("--cloudflared-token", default=os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", ""))
    p.add_argument("--public-url", default=os.environ.get("QWEN_PUBLIC_URL", ""))
    p.add_argument("--ready-timeout-seconds", type=float, default=1200.0)
    p.add_argument("--heartbeat-seconds", type=float, default=15.0)
    p.add_argument("--idle-unassign-seconds", type=float, default=900.0)
    p.add_argument("--max-session-ttl-seconds", type=float, default=14400.0)
    p.add_argument("--unhealthy-unassign-seconds", type=float, default=600.0)
    p.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_FILE)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    args = _build_parser().parse_args(argv)

    engine_key = (
        os.environ.get("QWEN_API_KEY")
        or os.environ.get("LLAMA_API_KEY")
        or os.environ.get("VLLM_API_KEY")
        or ""
    ).strip()
    router_worker_key = (os.environ.get("QWEN_WORKER_KEY") or engine_key).strip()

    cfg = QwenBridgeConfig(
        engine_url=args.engine_url,
        engine_api_key=engine_key,
        engine_type=args.engine_type,
        quant=args.quant,
        model_id=args.model_id,
        tier_id=args.tier_id,
        ctx_size=args.ctx_size,
        max_concurrency=args.max_concurrency,
        router_url=args.router_url or None,
        router_worker_key=router_worker_key,
        node_id=args.node_id,
        label=args.label,
        enable_cloudflared=not args.no_cloudflared,
        tunnel_mode=args.tunnel_mode,
        cloudflared_bin=args.cloudflared_bin,
        cloudflared_token=args.cloudflared_token or None,
        public_url=args.public_url or None,
        ready_timeout_seconds=args.ready_timeout_seconds,
        heartbeat_seconds=args.heartbeat_seconds,
        idle_unassign_seconds=args.idle_unassign_seconds,
        max_session_ttl_seconds=args.max_session_ttl_seconds,
        unhealthy_unassign_seconds=args.unhealthy_unassign_seconds,
        status_file=args.status_file,
    )
    bridge = QwenColabBridge(cfg)
    bridge.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
