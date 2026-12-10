"""Integration tests for services/qwen-router/router.py: multi-key auth, HMAC, SSE streaming, & failover."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import List

import httpx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "services" / "qwen-router"))

from router import RouterConfig, compute_worker_hmac, create_router_app  # noqa: E402


def _hmac_headers(worker_key: str, method: str, path: str, body: dict | None, ts: int = 1_770_000_000) -> dict:
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8") if body is not None else b""
    nonce = uuid.uuid4().hex
    sig = compute_worker_hmac(worker_key, ts, method, path, nonce, raw)
    return {
        "Content-Type": "application/json",
        "X-Worker-Timestamp": str(ts),
        "X-Worker-Nonce": nonce,
        "X-Worker-Signature": sig,
    }


def test_router_hmac_auth_multi_user_keys_streaming_and_failover() -> None:
    worker_key = "super-secret-worker-key-123456"
    now_ts = 1_770_000_000.0
    upstream_hits: List[str] = []

    def mock_upstream_handler(request: httpx.Request) -> httpx.Response:
        upstream_hits.append(f"{request.url.host}:{request.url.path}")
        if request.url.host == "dead-node.trycloudflare.com":
            return httpx.Response(503, text="Backend unavailable")
        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                json={"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "ANTHROPIC_OK"}]},
            )
        if b'"stream":true' in request.content or b'"stream": true' in request.content:
            sse = b'data: {"choices":[{"delta":{"content":"HELLO"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "QWEN_OK"}}]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream_handler))
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("konrad-key-1", "friend-key-2"),
        heartbeat_ttl_seconds=60.0,
        allow_private_worker_urls=True,
    )
    app = create_router_app(cfg, http_client=mock_client, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        # 1. No nodes yet -> /ready returns 503
        assert client.get("/ready").status_code == 503

        # 2. Register dead-node (higher VRAM so picked first!) and healthy-node via HMAC
        reg_dead = {
            "node_id": "qwen4-dead",
            "tunnel_url": "https://dead-node.trycloudflare.com",
            "worker_api_key": "internal-node-secret-a",
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
            "vram_total_gb": 96.0,
            "tier_id": "g4_blackwell_96gb",
            "max_concurrency": 4,
        }
        raw_dead = json.dumps(reg_dead, separators=(",", ":"), sort_keys=True).encode("utf-8")
        hdrs_dead = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_dead, ts=int(now_ts))
        r = client.post("/v1/internal/qwen/worker/register", content=raw_dead, headers=hdrs_dead)
        assert r.status_code == 200

        # Replay of identical HMAC nonce MUST be rejected (409)
        r_replay = client.post("/v1/internal/qwen/worker/register", content=raw_dead, headers=hdrs_dead)
        assert r_replay.status_code == 409

        reg_live = {
            "node_id": "qwen4-live",
            "tunnel_url": "https://live-node.trycloudflare.com",
            "worker_api_key": "internal-node-secret-b",
            "gpu_name": "NVIDIA A100-SXM4-40GB",
            "vram_total_gb": 40.0,
            "tier_id": "a100_40gb",
            "max_concurrency": 2,
        }
        raw_live = json.dumps(reg_live, separators=(",", ":"), sort_keys=True).encode("utf-8")
        hdrs_live = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_live, ts=int(now_ts))
        assert client.post("/v1/internal/qwen/worker/register", content=raw_live, headers=hdrs_live).status_code == 200

        assert client.get("/ready").status_code == 200

        # 3. Client auth rejects missing/invalid keys, accepts both Konrad's key and Friend's key
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        m_resp = client.get("/v1/models", headers={"Authorization": "Bearer konrad-key-1"})
        assert m_resp.status_code == 200

        # 4. Chat completion hits dead-node first (96GB), gets 503, automatically fails over to live-node!
        chat_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer friend-key-2"},
            json={"model": "qwen4-35b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat_resp.status_code == 200
        assert chat_resp.headers["X-Qwen-Colab-Node"] == "qwen4-live"
        assert chat_resp.json()["choices"][0]["message"]["content"] == "QWEN_OK"
        assert upstream_hits[:2] == [
            "dead-node.trycloudflare.com:/v1/chat/completions",
            "live-node.trycloudflare.com:/v1/chat/completions",
        ]

        # 5. Streaming SSE passthrough works
        sse_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer konrad-key-1"},
            json={"model": "qwen4-35b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert sse_resp.status_code == 200
        assert "HELLO" in sse_resp.text and "[DONE]" in sse_resp.text

        # 6. Anthropic /v1/messages & /v1/messages/count_tokens work with x-api-key header (Claude Code compatible!)
        anth_resp = client.post(
            "/v1/messages",
            headers={"x-api-key": "friend-key-2", "anthropic-version": "2023-06-01"},
            json={"model": "qwen4-35b", "max_tokens": 128, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert anth_resp.status_code == 200
        assert anth_resp.json()["content"][0]["text"] == "ANTHROPIC_OK"

        ct_resp = client.post(
            "/v1/messages/count_tokens",
            headers={"x-api-key": "friend-key-2", "anthropic-version": "2023-06-01"},
            json={"model": "qwen4-35b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert ct_resp.status_code == 200

        # 7. Fleet summary never leaks worker_api_key
        summary = client.get("/fleet/summary", headers={"Authorization": "Bearer konrad-key-1"}).text
        assert "internal-node-secret" not in summary
