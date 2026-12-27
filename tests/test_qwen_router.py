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


def test_router_reverse_ws_tunnel_auth_and_streaming() -> None:
    import base64
    import threading
    from starlette.websockets import WebSocketDisconnect

    worker_key = "ws-secret-worker-key-987654"
    now_ts = 1_770_000_000.0
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("enterprise-key-1",),
        heartbeat_ttl_seconds=60.0,
        allow_private_worker_urls=False,  # reverse-ws:// MUST still be accepted with SSRF protection enabled
    )
    app = create_router_app(cfg, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        # 1. Unauthenticated WebSocket must be rejected
        try:
            with client.websocket_connect("/v1/internal/qwen/worker/tunnel?node_id=qwen4-ws-bad"):
                assert False, "Expected unauthenticated WebSocket disconnect"
        except WebSocketDisconnect as exc:
            assert exc.code == 1008

        # 2. Authenticated WebSocket connects and handles streaming SSE + JSON requests
        ws_hdrs = _hmac_headers(worker_key, "GET", "/v1/internal/qwen/worker/tunnel", None, ts=int(now_ts))
        ws_hdrs.pop("Content-Type", None)

        with client.websocket_connect(
            "/v1/internal/qwen/worker/tunnel?node_id=qwen4-ws-01", headers=ws_hdrs
        ) as ws:
            reg_body = {
                "node_id": "qwen4-ws-01",
                "tunnel_url": "reverse-ws://qwen4-ws-01",
                "worker_api_key": "local-engine-secret",
                "gpu_name": "NVIDIA L4",
                "vram_total_gb": 22.5,
                "tier_id": "l4_24gb",
                "max_concurrency": 2,
            }
            raw_reg = json.dumps(reg_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
            hdrs_reg = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_body, ts=int(now_ts))
            r = client.post("/v1/internal/qwen/worker/register", content=raw_reg, headers=hdrs_reg)
            assert r.status_code == 200
            assert client.get("/ready").status_code == 200

            seen_paths: List[str] = []

            def _worker_responder() -> None:
                for _ in range(2):
                    req = ws.receive_json()
                    assert req["type"] == "http_req"
                    req_id = req["req_id"]
                    seen_paths.append(req["path"])
                    if req["path"] == "/v1/chat/completions":
                        ws.send_json(
                            {
                                "type": "http_res_start",
                                "req_id": req_id,
                                "status": 200,
                                "headers": {"content-type": "text/event-stream; charset=utf-8"},
                            }
                        )
                        c1 = b'data: {"choices":[{"delta":{"content":"WS_STREAM_OK"}}]}\n\n'
                        c2 = b"data: [DONE]\n\n"
                        ws.send_json({"type": "http_res_chunk", "req_id": req_id, "data_b64": base64.b64encode(c1).decode("ascii")})
                        ws.send_json({"type": "http_res_chunk", "req_id": req_id, "data_b64": base64.b64encode(c2).decode("ascii")})
                        ws.send_json({"type": "http_res_end", "req_id": req_id})
                    else:
                        ws.send_json(
                            {
                                "type": "http_res_start",
                                "req_id": req_id,
                                "status": 200,
                                "headers": {"content-type": "application/json"},
                            }
                        )
                        body = json.dumps({"id": "msg_ws", "content": [{"type": "text", "text": "WS_ANTHROPIC_OK"}]}).encode("utf-8")
                        ws.send_json({"type": "http_res_chunk", "req_id": req_id, "data_b64": base64.b64encode(body).decode("ascii")})
                        ws.send_json({"type": "http_res_end", "req_id": req_id})

            t = threading.Thread(target=_worker_responder, daemon=True)
            t.start()

            r_sse = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer enterprise-key-1"},
                json={"model": "qwen4-35b-obliterated", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_sse.status_code == 200
            assert r_sse.headers["X-Qwen-Colab-Node"] == "qwen4-ws-01"
            assert "WS_STREAM_OK" in r_sse.text and "[DONE]" in r_sse.text

            r_msg = client.post(
                "/v1/messages",
                headers={"x-api-key": "enterprise-key-1", "anthropic-version": "2023-06-01"},
                json={"model": "qwen4-35b-obliterated", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_msg.status_code == 200
            assert r_msg.json()["content"][0]["text"] == "WS_ANTHROPIC_OK"
            t.join(timeout=5.0)
            assert seen_paths == ["/v1/chat/completions", "/v1/messages"]

        # 3. After WebSocket closes, node is immediately non-routable!
        assert client.get("/ready").status_code == 503


def test_router_explicit_activation_prevents_unpaid_cold_boot() -> None:
    now_ts = 1_770_000_000.0
    cfg = RouterConfig(
        worker_key="worker-act-key-123456",
        client_api_keys=("enterprise-key-1",),
        require_explicit_activation=True,
        activation_lease_seconds=300.0,
    )
    app = create_router_app(cfg, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        hdrs = {"Authorization": "Bearer enterprise-key-1"}

        # 1. Cold state before activation
        s0 = client.get("/fleet/summary", headers=hdrs).json()
        assert s0["state"] == "cold"
        assert s0["warming"] is False
        assert s0["recent_requests_5m"] == 0

        # 2. Cold chat call MUST NOT trigger warming or increment recent_requests_5m
        r_cold = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={"model": "qwen4-35b-obliterated", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_cold.status_code == 503
        s1 = client.get("/fleet/summary", headers=hdrs).json()
        assert s1["state"] == "cold"
        assert s1["warming"] is False
        assert s1["recent_requests_5m"] == 0

        # 3. Explicit POST /fleet/activate flips state -> warming and arms supervisor demand
        r_act = client.post("/fleet/activate", headers=hdrs)
        assert r_act.status_code == 200
        act_body = r_act.json()
        assert act_body["state"] == "warming"
        assert act_body["warming"] is True
        assert act_body["already_warming"] is False
        assert act_body["activation_lease_remaining_seconds"] == 300

        s2 = client.get("/fleet/summary", headers=hdrs).json()
        assert s2["state"] == "warming"
        assert s2["recent_requests_5m"] >= 1

        # 4. Second activate while warming is idempotent (already_warming=True)
        r_act2 = client.post("/fleet/activate", headers=hdrs)
        assert r_act2.status_code == 200
        assert r_act2.json()["already_warming"] is True


def test_router_prefers_dedicated_cloud_gpu_over_colab_at_equal_load() -> None:
    worker_key = "prio-secret-worker-key-123456"
    now_ts = 1_770_000_000.0
    hits: List[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        return httpx.Response(
            200,
            json={"id": "chatcmpl-p1", "choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("client-key-1",),
        heartbeat_ttl_seconds=60.0,
        allow_private_worker_urls=True,
    )
    app = create_router_app(cfg, http_client=mock_client, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        for body in (
            {
                "node_id": "qwen4-colab-h100",
                "provider": "colab",
                "tunnel_url": "https://colab-burst.trycloudflare.com",
                "worker_api_key": "secret-a",
                "vram_total_gb": 80.0,
                "max_concurrency": 2,
            },
            {
                "node_id": "cloud-runpod-l40s",
                "provider": "dedicated",
                "tunnel_url": "https://runpod-worker.example.com",
                "worker_api_key": "secret-b",
                "vram_total_gb": 48.0,
                "max_concurrency": 2,
            },
        ):
            raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
            hdrs = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", body, ts=int(now_ts))
            assert client.post("/v1/internal/qwen/worker/register", content=raw, headers=hdrs).status_code == 200

        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-key-1"},
            json={"model": "qwen4-35b-obliterated", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Qwen-Colab-Node"] == "cloud-runpod-l40s"
        assert hits == ["runpod-worker.example.com"]
        summary = client.get("/fleet/summary", headers={"Authorization": "Bearer client-key-1"}).json()
        providers = {n["id"]: n["provider"] for n in summary["nodes"]}
        assert providers == {"qwen4-colab-h100": "colab", "cloud-runpod-l40s": "dedicated"}


def test_router_deactivate_cancels_warming_and_preserves_ready_node() -> None:
    worker_key = "cancel-worker-key-123456"
    now_ts = [1_770_000_000.0]
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("enterprise-key-1",),
        require_explicit_activation=True,
        activation_lease_seconds=300.0,
        allow_private_worker_urls=True,
    )
    app = create_router_app(cfg, time_fn=lambda: now_ts[0])

    with TestClient(app) as client:
        hdrs = {"Authorization": "Bearer enterprise-key-1"}

        # 1. Activate from cold -> warming
        r_act = client.post("/fleet/activate", headers=hdrs)
        assert r_act.status_code == 200
        assert r_act.json()["state"] == "warming"

        # 2. Deactivate while warming -> immediately cold & sets cancel_warming_requested
        r_deact = client.post("/fleet/deactivate", headers=hdrs)
        assert r_deact.status_code == 200
        body = r_deact.json()
        assert body["cancelled"] is True
        assert body["was_warming"] is True
        assert body["state"] == "cold"
        assert body["warming"] is False
        assert body["cancel_warming_requested"] is True
        assert body["activation_lease_remaining_seconds"] == 0

        s_after = client.get("/fleet/summary", headers=hdrs).json()
        assert s_after["state"] == "cold"
        assert s_after["recent_requests_5m"] == 0
        assert s_after["cancel_warming_requested"] is True

        # 3. Re-activating immediately clears cancel_warming_requested
        r_act2 = client.post("/fleet/activate", headers=hdrs)
        assert r_act2.status_code == 200
        s_re = client.get("/fleet/summary", headers=hdrs).json()
        assert s_re["state"] == "warming"
        assert s_re["cancel_warming_requested"] is False

        # 4. Once a healthy node is online, default deactivate does NOT kill ready node
        reg_body = {
            "node_id": "qwen4-ready-1",
            "tunnel_url": "https://ready-node.trycloudflare.com",
            "worker_api_key": "secret-a",
            "vram_total_gb": 24.0,
            "max_concurrency": 1,
        }
        raw = json.dumps(reg_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        whdrs = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_body, ts=int(now_ts[0]))
        assert client.post("/v1/internal/qwen/worker/register", content=raw, headers=whdrs).status_code == 200

        r_deact_ready = client.post("/fleet/deactivate", headers=hdrs)
        assert r_deact_ready.status_code == 200
        assert r_deact_ready.json()["cancelled"] is False
        assert r_deact_ready.json()["reason"] == "already_ready"
        assert r_deact_ready.json()["state"] == "ready"


def test_router_reverse_ws_deferred_sse_keepalives_prevent_cf_524() -> None:
    import base64
    import threading
    import time

    worker_key = "ws-deferred-ka-key-123456"
    now_ts = 1_770_000_000.0
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("enterprise-key-1",),
        heartbeat_ttl_seconds=60.0,
        sse_first_byte_fastpath_seconds=0.1,
        sse_keepalive_interval_seconds=0.1,
        allow_private_worker_urls=False,
    )
    app = create_router_app(cfg, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        ws_hdrs = _hmac_headers(worker_key, "GET", "/v1/internal/qwen/worker/tunnel", None, ts=int(now_ts))
        ws_hdrs.pop("Content-Type", None)

        with client.websocket_connect(
            "/v1/internal/qwen/worker/tunnel?node_id=qwen4-slow-prefill", headers=ws_hdrs
        ) as ws:
            reg_body = {
                "node_id": "qwen4-slow-prefill",
                "tunnel_url": "reverse-ws://qwen4-slow-prefill",
                "worker_api_key": "local-engine-secret",
                "gpu_name": "Tesla T4",
                "vram_total_gb": 15.0,
                "tier_id": "t4_experimental",
                "max_concurrency": 1,
            }
            raw_reg = json.dumps(reg_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
            hdrs_reg = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_body, ts=int(now_ts))
            assert client.post("/v1/internal/qwen/worker/register", content=raw_reg, headers=hdrs_reg).status_code == 200

            def _slow_prefill_worker() -> None:
                req = ws.receive_json()
                assert req["type"] == "http_req"
                req_id = req["req_id"]
                # Simulate >fastpath prompt prefill before llama-server emits HTTP 200 headers
                time.sleep(0.35)
                ws.send_json(
                    {
                        "type": "http_res_start",
                        "req_id": req_id,
                        "status": 200,
                        "headers": {"content-type": "text/event-stream; charset=utf-8"},
                    }
                )
                c1 = b'data: {"choices":[{"delta":{"content":"AFTER_SLOW_PREFILL_OK"}}]}\n\n'
                c2 = b"data: [DONE]\n\n"
                ws.send_json({"type": "http_res_chunk", "req_id": req_id, "data_b64": base64.b64encode(c1).decode("ascii")})
                ws.send_json({"type": "http_res_chunk", "req_id": req_id, "data_b64": base64.b64encode(c2).decode("ascii")})
                ws.send_json({"type": "http_res_end", "req_id": req_id})

            t = threading.Thread(target=_slow_prefill_worker, daemon=True)
            t.start()

            r_sse = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer enterprise-key-1"},
                json={"model": "qwen4-35b-obliterated", "stream": True, "messages": [{"role": "user", "content": "big prompt"}]},
            )
            t.join(timeout=5.0)
            assert r_sse.status_code == 200
            assert "text/event-stream" in r_sse.headers["content-type"]
            assert r_sse.text.count(": keepalive") >= 2
            assert "AFTER_SLOW_PREFILL_OK" in r_sse.text
            assert "data: [DONE]" in r_sse.text


def test_router_injects_anti_loop_sampling_defaults_for_openai_only() -> None:
    worker_key = "anti-loop-worker-key-123456"
    now_ts = 1_770_000_000.0
    captured: List[tuple[str, str, dict]] = []

    def mock_upstream_handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.url.host, request.url.path, json.loads(request.content.decode("utf-8"))))
        if request.url.path == "/v1/messages":
            return httpx.Response(200, json={"id": "msg_1", "content": [{"type": "text", "text": "OK"}]})
        return httpx.Response(
            200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_upstream_handler))
    cfg = RouterConfig(
        worker_key=worker_key,
        client_api_keys=("client-key-1",),
        heartbeat_ttl_seconds=60.0,
        allow_private_worker_urls=True,
    )
    app = create_router_app(cfg, http_client=mock_client, time_fn=lambda: now_ts)

    with TestClient(app) as client:
        reg_llama = {
            "node_id": "qwen4-llama-1",
            "tunnel_url": "https://llama-node.trycloudflare.com",
            "worker_api_key": "secret-llama",
            "engine": "llama_cpp",
            "vram_total_gb": 24.0,
            "max_concurrency": 1,
        }
        raw = json.dumps(reg_llama, separators=(",", ":"), sort_keys=True).encode("utf-8")
        whdrs = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_llama, ts=int(now_ts))
        assert client.post("/v1/internal/qwen/worker/register", content=raw, headers=whdrs).status_code == 200

        chdrs = {"Authorization": "Bearer client-key-1"}

        # 1. Pi-style zero-protection request gets upgraded while preserving temperature/min_p
        r1 = client.post(
            "/v1/chat/completions",
            headers=chdrs,
            json={
                "model": "qwen4-35b-obliterated",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.7,
                "min_p": 0.08,
                "top_k": 0,
                "presence_penalty": 0.0,
            },
        )
        assert r1.status_code == 200
        _, _, b1 = captured[-1]
        assert b1["temperature"] == 0.7
        assert b1["min_p"] == 0.08
        assert b1["top_k"] == 20
        assert b1["presence_penalty"] == 0.25
        assert b1["repeat_penalty"] == 1.05
        assert b1["repeat_last_n"] == 128
        assert b1["dry_multiplier"] == 0.5
        assert b1["dry_base"] == 1.75
        assert b1["dry_allowed_length"] == 4
        assert b1["dry_penalty_last_n"] == 2048

        # 2. Explicit non-zero overrides are preserved untouched
        r2 = client.post(
            "/v1/chat/completions",
            headers=chdrs,
            json={
                "model": "qwen4-35b-obliterated",
                "messages": [{"role": "user", "content": "hi"}],
                "top_k": 40,
                "presence_penalty": 1.5,
                "repeat_penalty": 1.12,
                "dry_multiplier": 0.0,
            },
        )
        assert r2.status_code == 200
        _, _, b2 = captured[-1]
        assert b2["top_k"] == 40
        assert b2["presence_penalty"] == 1.5
        assert b2["repeat_penalty"] == 1.12
        assert b2["dry_multiplier"] == 0.0

        # 3. Opt-out via disable_anti_loop strips the flag and forwards raw sampling
        r3 = client.post(
            "/v1/chat/completions",
            headers=chdrs,
            json={
                "model": "qwen4-35b-obliterated",
                "messages": [{"role": "user", "content": "hi"}],
                "top_k": 0,
                "presence_penalty": 0.0,
                "disable_anti_loop": True,
            },
        )
        assert r3.status_code == 200
        _, _, b3 = captured[-1]
        assert "disable_anti_loop" not in b3
        assert b3["top_k"] == 0
        assert b3["presence_penalty"] == 0.0
        assert "dry_multiplier" not in b3

        # 4. Anthropic /v1/messages is never mutated
        r4 = client.post(
            "/v1/messages",
            headers=chdrs,
            json={"model": "qwen4-35b-obliterated", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r4.status_code == 200
        _, _, b4 = captured[-1]
        assert "dry_multiplier" not in b4
        assert "repeat_penalty" not in b4
        assert "presence_penalty" not in b4

        # 5. vLLM node gets repetition_penalty (not llama.cpp-only dry_* / repeat_penalty)
        reg_vllm = {
            "node_id": "qwen4-vllm-1",
            "tunnel_url": "https://vllm-node.trycloudflare.com",
            "worker_api_key": "secret-vllm",
            "engine": "vllm",
            "vram_total_gb": 96.0,
            "max_concurrency": 4,
        }
        raw_v = json.dumps(reg_vllm, separators=(",", ":"), sort_keys=True).encode("utf-8")
        whdrs_v = _hmac_headers(worker_key, "POST", "/v1/internal/qwen/worker/register", reg_vllm, ts=int(now_ts))
        assert client.post("/v1/internal/qwen/worker/register", content=raw_v, headers=whdrs_v).status_code == 200

        r5 = client.post(
            "/v1/chat/completions",
            headers=chdrs,
            json={"model": "qwen4-35b-obliterated", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r5.status_code == 200
        host5, _, b5 = captured[-1]
        assert host5 == "vllm-node.trycloudflare.com"
        assert b5["repetition_penalty"] == 1.05
        assert b5["presence_penalty"] == 0.25
        assert b5["top_k"] == 20
        assert "dry_multiplier" not in b5
        assert "repeat_penalty" not in b5



