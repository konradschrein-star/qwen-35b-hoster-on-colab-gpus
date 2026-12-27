"""Unit tests for scripts/colab/qwen_colab_fleet.py: fallback, single-shape GPUs, rollback, prefix isolation & reap."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))

from qwen_colab_fleet import QwenColabFleetManager, QwenSessionSpec  # noqa: E402


def _cp(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["colab"], returncode=rc, stdout=stdout, stderr=stderr)


def test_start_single_shape_omits_high_mem_and_falls_back_cleanly(tmp_path: Path) -> None:
    calls: List[List[str]] = []

    def fake_runner(cmd: List[str], timeout: float, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "status":
            return _cp(1, "", "session not found")
        if cmd[1] == "new":
            if "G4" in cmd:
                return _cp(1, "", "503 Service Unavailable")
            return _cp(0, "session created")
        if cmd[1] == "upload":
            return _cp(0, "ok")
        if cmd[1] == "exec":
            return _cp(0, "DAEMON_STARTED pid=1234")
        return _cp(0, "")

    mgr = QwenColabFleetManager(
        colab_bin="colab",
        runner=fake_runner,
        state_file=tmp_path / "fleet_state.json",
        sleep_fn=lambda _s: None,
    )
    spec = QwenSessionSpec(
        session="qwen4-01",
        gpu="G4",
        high_mem=True,
        fallback_gpus=("A100", "L4"),
        gpu_max_rounds=1,
    )
    res = mgr.start_session(spec, reuse_existing=True)
    assert res["ok"] is True
    assert res["gpu"] == "A100"

    new_cmds = [c for c in calls if len(c) > 1 and c[1] == "new"]
    # G4 is single-shape -> MUST NOT pass --high-mem; A100 -> MUST pass --high-mem
    assert "--high-mem" not in new_cmds[0]
    assert "--high-mem" in new_cmds[1]


def test_start_rolls_back_session_on_bootstrap_failure(tmp_path: Path) -> None:
    stopped: List[str] = []

    def fake_runner(cmd: List[str], timeout: float, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "status":
            return _cp(1, "", "not found")
        if cmd[1] == "new":
            return _cp(0, "created")
        if cmd[1] == "upload":
            return _cp(0, "uploaded")
        if cmd[1] == "exec":
            return _cp(1, "", "bootstrap boom")
        if cmd[1] == "stop":
            stopped.append(cmd[-1])
            return _cp(0, "stopped")
        return _cp(0, "")

    mgr = QwenColabFleetManager(
        colab_bin="colab",
        runner=fake_runner,
        state_file=tmp_path / "fleet_state.json",
    )
    spec = QwenSessionSpec(session="qwen4-fail-01", gpu="L4", fallback_gpus=())
    try:
        mgr.start_session(spec, reuse_existing=True, rollback_on_failure=True)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass
    assert stopped == ["qwen4-fail-01"]


def test_reap_respects_qwen4_prefix_and_never_touches_longcat_sessions(tmp_path: Path) -> None:
    stopped: List[str] = []
    now = 10_000.0

    def fake_runner(cmd: List[str], timeout: float, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "sessions":
            return _cp(
                0,
                "[colab] A new version of Colab CLI is available: 0.8.1\n"
                "[longcat-prod-01] A100 running\n"
                "[qwen4-idle-01] L4 running\n"
                "[qwen4-busy-02] H100 running\n",
            )
        if cmd[1] == "status":
            return _cp(0, "running")
        if cmd[1] == "exec":
            if "qwen4-busy-02" in cmd:
                payload = {"health_http": 200, "bridge": {"ready": True, "in_flight": 2}}
            else:
                payload = {"health_http": 200, "bridge": {"ready": True, "in_flight": 0}}
            return _cp(0, "STATUS_JSON:" + json.dumps(payload))
        if cmd[1] == "stop":
            stopped.append(cmd[-1])
            return _cp(0, "stopped")
        return _cp(0, "")

    state_file = tmp_path / "fleet_state.json"
    state_file.write_text(
        json.dumps(
            {
                "sessions": {
                    "qwen4-idle-01": {"created_at": now - 2000, "last_active_at": now - 1500, "idle_unassign_seconds": 900},
                    "qwen4-busy-02": {"created_at": now - 2000, "last_active_at": now - 1500, "idle_unassign_seconds": 900},
                    "longcat-prod-01": {"created_at": now - 99999, "last_active_at": now - 99999},
                }
            }
        ),
        encoding="utf-8",
    )

    mgr = QwenColabFleetManager(
        colab_bin="colab",
        runner=fake_runner,
        state_file=state_file,
        time_fn=lambda: now,
    )
    res = mgr.reap_stale_sessions(prefix="qwen4-", dry_run=False)
    assert res["reaped_count"] == 1
    assert res["reaped"][0]["session"] == "qwen4-idle-01"
    assert res["reaped"][0]["reason"] == "idle_timeout"
    assert stopped == ["qwen4-idle-01"]
    assert "longcat-prod-01" not in stopped


def test_proxy_verification_uses_ttl_cache_across_managers(tmp_path: Path) -> None:
    from qwen_colab_fleet import clear_proxy_verify_cache

    clear_proxy_verify_cache()
    now = [1000.0]
    probe_calls: List[str] = []

    def fake_probe(proxy_url: str, expected_ip: Optional[str] = None) -> str:
        probe_calls.append(proxy_url)
        return "203.0.113.10"

    def make_mgr() -> QwenColabFleetManager:
        m = QwenColabFleetManager(
            colab_bin="colab",
            state_file=tmp_path / "fleet_state.json",
            time_fn=lambda: now[0],
            proxy_probe_fn=fake_probe,
            verify_proxy=True,
            proxy_verify_cache_ttl_seconds=300.0,
        )
        m.account = "acct-cache"
        m.proxy_url = "http://user:pass@proxy.example.com:8080"
        m.expected_exit_ip = "203.0.113.10"
        return m

    assert make_mgr().ensure_proxy_egress_verified() == "203.0.113.10"
    assert make_mgr().ensure_proxy_egress_verified() == "203.0.113.10"
    assert len(probe_calls) == 1  # second manager hit 300s TTL cache

    now[0] += 301.0
    assert make_mgr().ensure_proxy_egress_verified() == "203.0.113.10"
    assert len(probe_calls) == 2  # re-verified after TTL expiry


def test_remote_launch_script_is_non_blocking_for_supervisor_keepalives(tmp_path: Path) -> None:
    exec_timeouts: List[float] = []

    def fake_runner(cmd: List[str], timeout: float, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
        if len(cmd) > 1 and cmd[1] == "status":
            return _cp(1, "", "not found")
        if len(cmd) > 1 and cmd[1] == "new":
            return _cp(0, "created")
        if len(cmd) > 1 and cmd[1] == "upload":
            return _cp(0, "uploaded")
        if len(cmd) > 1 and cmd[1] == "exec":
            exec_timeouts.append(timeout)
            return _cp(0, "DAEMON_STARTED pid=42")
        return _cp(0, "")

    spec = QwenSessionSpec(session="qwen4-fast-01", gpu="T4", fallback_gpus=())
    launch_src = QwenColabFleetManager._build_remote_launch_script(spec)
    assert "--setup-only" not in launch_src
    assert "subprocess.Popen" in launch_src

    mgr = QwenColabFleetManager(
        colab_bin="colab",
        runner=fake_runner,
        state_file=tmp_path / "fleet_state.json",
    )
    res = mgr.start_session(spec, reuse_existing=True)
    assert res["ok"] is True
    assert exec_timeouts and max(exec_timeouts) <= 220.0

