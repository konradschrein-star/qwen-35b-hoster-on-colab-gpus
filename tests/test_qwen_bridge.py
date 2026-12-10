"""Unit tests for QwenColabBridge: readiness, metrics activity, router heartbeats, and 3-layer CU watchdogs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "services" / "qwen-colab-worker"))

from qwen_bridge import QwenBridgeConfig, QwenColabBridge, parse_prometheus_activity  # noqa: E402


class _FakeTransport:
    def __init__(self) -> None:
        self.health_code = 200
        self.health_body: Dict[str, Any] = {"status": "ok"}
        self.models = ["OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"]
        self.metrics_text = "llamacpp:requests_processing 0\nllamacpp:tokens_predicted_total 100\n"
        self.router_calls: List[Tuple[str, str, Dict[str, Any]]] = []

    def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, Dict[str, Any]]:
        if url.endswith("/health"):
            return self.health_code, dict(self.health_body)
        if url.endswith("/v1/models"):
            return 200, {"data": [{"id": m} for m in self.models]}
        if "/v1/internal/qwen/worker/" in url:
            self.router_calls.append((method, url, dict(json_body or {})))
            return 200, {"ok": True}
        return 404, {}

    def request_text(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, str]:
        if url.endswith("/metrics"):
            return 200, self.metrics_text
        return 404, ""


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, sec: float) -> None:
        self.t += sec


def test_parse_prometheus_activity_handles_llama_cpp_and_vllm() -> None:
    llama_txt = (
        "# HELP llamacpp:requests_processing Active\n"
        "llamacpp:requests_processing 2\n"
        "llamacpp:requests_deferred 1\n"
        "llamacpp:tokens_predicted_total 4520\n"
    )
    inflight, cum = parse_prometheus_activity(llama_txt)
    assert inflight == 3
    assert cum == 4520.0

    vllm_txt = (
        'vllm:num_requests_running{model_name="qwen4"} 4\n'
        'vllm:generation_tokens_total{model_name="qwen4"} 1200\n'
    )
    inflight2, cum2 = parse_prometheus_activity(vllm_txt)
    assert inflight2 == 4
    assert cum2 == 1200.0


def test_bridge_registers_heartbeats_and_enforces_idle_and_ttl_guardrails(tmp_path: Path) -> None:
    tr = _FakeTransport()
    clock = _FakeClock(1000.0)
    unassigned: List[bool] = []
    status_file = tmp_path / "bridge_status.json"

    cfg = QwenBridgeConfig(
        engine_url="http://127.0.0.1:8000",
        engine_api_key="node-key-123",
        router_url="https://router.example.com",
        router_worker_key="shared-worker-key-123456",
        node_id="qwen4-test-01",
        enable_cloudflared=False,
        public_url="https://demo-node.trycloudflare.com",
        idle_unassign_seconds=300.0,
        max_session_ttl_seconds=1200.0,
        unhealthy_unassign_seconds=180.0,
        heartbeat_seconds=15.0,
        status_file=status_file,
    )
    bridge = QwenColabBridge(
        cfg,
        transport=tr,
        unassign_fn=lambda: (unassigned.append(True) or True),
        gpu_probe_fn=lambda: {"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_used_gb": 38.2, "vram_total_gb": 79.2, "gpu_util_pct": 12.0},
        monotonic_fn=clock,
        time_fn=clock,
        sleep_fn=lambda _s: None,
    )

    # First step registers with router and writes status JSON
    r1 = bridge.step_once()
    assert r1["tripped"] is None
    assert bridge.registered is True
    assert len(tr.router_calls) == 1
    assert tr.router_calls[0][1].endswith("/worker/register")
    st_doc = json.loads(status_file.read_text(encoding="utf-8"))
    assert st_doc["public_url"] == "https://demo-node.trycloudflare.com"
    assert st_doc["openai_base_url"] == "https://demo-node.trycloudflare.com/v1"

    # Activity resets idle clock (new tokens generated at t+250s)
    clock.advance(250.0)
    tr.metrics_text = "llamacpp:requests_processing 0\nllamacpp:tokens_predicted_total 250\n"
    r2 = bridge.step_once()
    assert r2["tripped"] is None
    assert len(unassigned) == 0

    # No new activity for 310s -> idle guardrail trips, deregisters & unassigns!
    clock.advance(310.0)
    r3 = bridge.step_once()
    assert r3["tripped"] == "idle_timeout"
    assert bridge.unassigned_due_to_idle is True
    assert len(unassigned) == 1
    assert tr.router_calls[-1][1].endswith("/worker/deregister")


def test_bridge_unhealthy_guardrail_trips_when_engine_dies(tmp_path: Path) -> None:
    tr = _FakeTransport()
    clock = _FakeClock(500.0)
    unassigned: List[bool] = []
    cfg = QwenBridgeConfig(
        engine_url="http://127.0.0.1:8000",
        enable_cloudflared=False,
        idle_unassign_seconds=900.0,
        max_session_ttl_seconds=14400.0,
        unhealthy_unassign_seconds=120.0,
        status_file=tmp_path / "status.json",
    )
    bridge = QwenColabBridge(
        cfg,
        transport=tr,
        unassign_fn=lambda: (unassigned.append(True) or True),
        gpu_probe_fn=lambda: {},
        monotonic_fn=clock,
        time_fn=clock,
    )
    bridge.step_once()
    tr.health_code = 503
    tr.health_body = {"status": "error"}
    clock.advance(130.0)
    res = bridge.step_once()
    assert res["tripped"] == "worker_unhealthy"
    assert bridge.unassigned_due_to_unhealthy is True
    assert len(unassigned) == 1
