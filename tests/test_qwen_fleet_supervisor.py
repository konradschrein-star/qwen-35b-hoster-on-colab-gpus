"""Unit tests for QwenFleetSupervisor & QwenMultiAccountWatchdog: scaling, CU caps, 503 handling & LongCat coexistence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))

from qwen_fleet_supervisor import (  # noqa: E402
    ColabAccountProfile,
    GpuTierSpec,
    QwenFleetSupervisor,
    RouterFleetSnapshot,
    RouterWorkerSnapshot,
    SupervisorConfig,
    run_deterministic_soak_simulation,
    should_cooldown_account,
)
from qwen_gpu_watchdog import QwenMultiAccountWatchdog  # noqa: E402


def test_deterministic_soak_simulation_passes() -> None:
    res = run_deterministic_soak_simulation()
    assert res["ok"] is True
    assert res["tick1_started"] == 2
    assert res["tick2_stopped_idle"] == 2
    assert res["final_active_runtimes"] == 0


def test_transient_503_with_oauth2_token_traceback_never_triggers_cooldown() -> None:
    tb = "Traceback ... oauth2_token.py line 42 ... HTTP 503 Service Unavailable: cannot assign backend"
    assert should_cooldown_account(tb) is False
    assert should_cooldown_account("HTTP 401 Unauthorized: invalid_grant") is True


def test_supervisor_parallel_probe_stops_duplicate_winner_and_ignores_longcat_orphans(tmp_path: Path) -> None:
    stopped: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []

    class _DualWinExecutor:
        def list_sessions(self, account: ColabAccountProfile) -> List[str]:
            # Include a LongCat session on acct-longcat — supervisor MUST ignore and skip it!
            return ["lc-colab-01"] if account.account_id == "acct-longcat" else []

        def start_runtime(self, account: ColabAccountProfile, session_id: str, gpu_tier: GpuTierSpec, **_: Any) -> Tuple[bool, str]:
            started.append((account.account_id, session_id))
            return True, "allocated"

        def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
            stopped.append((account.account_id, session_id))
            return True

        def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]:
            return {"balance_cu": 100.0, "usage_rate_cu_hr": 0.0}

        def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]:
            return True, "ok"

    class _BusyRouter:
        def get_fleet_status(self) -> RouterFleetSnapshot:
            return RouterFleetSnapshot(active_requests=1, recent_requests_5m=2, workers=[])

        def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]:
            return {"ok": True}

        def verify_auth(self) -> Tuple[bool, str]:
            return True, "ok"

    cfg = SupervisorConfig(
        router_url="http://127.0.0.1:8080",
        worker_key="worker-key-12345678",
        accounts=[
            ColabAccountProfile("acct-longcat", tmp_path / "lc", daily_cu_cap=100.0, priority=10),
            ColabAccountProfile("acct-a", tmp_path / "a", daily_cu_cap=100.0, priority=20),
            ColabAccountProfile("acct-b", tmp_path / "b", daily_cu_cap=100.0, priority=30),
        ],
        session_prefix="qwen4",
        min_runtimes=0,
        max_fleet_size=1,
        parallel_tier_probes=2,
        state_file=tmp_path / "sup_state.json",
    )
    sup = QwenFleetSupervisor(cfg, executor=_DualWinExecutor(), router=_BusyRouter())
    rep = sup.reconcile_once()

    assert rep.adopted_orphans == []  # lc-colab-01 was untouched
    assert "acct-longcat:busy_external_workload" in rep.budget_skipped_accounts
    assert len(rep.started) == 1
    assert len(started) == 2  # both free accounts probed in parallel
    assert len(stopped) == 1  # duplicate winner immediately stopped
    assert all(sid != "lc-colab-01" for _, sid in stopped)


def test_watchdog_skips_accounts_busy_with_longcat_and_elects_single_winner(tmp_path: Path) -> None:
    import threading

    for aid in ("acct-busy", "acct-free-1", "acct-free-2"):
        cfg_dir = tmp_path / aid / ".config" / "colab-cli"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "credentials.json").write_text('{"token":"fake-test-token-value-12345"}', encoding="utf-8")

    stopped_sessions: List[str] = []
    barrier = threading.Barrier(2)

    def fake_runner(cmd: List[str], env: Dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
        acct_name = Path(env["HOME"]).name
        if cmd[1] == "usage":
            if acct_name == "acct-busy":
                return subprocess.CompletedProcess(cmd, 0, "Current balance: 80.0 compute units\nActive assignments: 1\n", "")
            return subprocess.CompletedProcess(cmd, 0, "Current balance: 80.0 compute units\nActive assignments: 0\n", "")
        if cmd[1] == "new":
            assert acct_name != "acct-busy", "Watchdog must skip accounts running LongCat!"
            barrier.wait(timeout=5.0)
            return subprocess.CompletedProcess(cmd, 0, "created", "")
        if cmd[1] == "stop":
            stopped_sessions.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, "stopped", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    wd = QwenMultiAccountWatchdog(
        tiers=("G4",),
        accounts_root=tmp_path,
        colab_bin="colab",
        runner=fake_runner,
        sleep_fn=lambda _s: None,
    )
    win = wd.wait_for_allocation(max_rounds=1)
    assert win is not None
    assert win.account.account_id in ("acct-free-1", "acct-free-2")
    assert len(stopped_sessions) == 1  # second concurrent winner released immediately


def test_supervisor_skips_accounts_with_external_sessions_and_uses_worker_router_url(tmp_path: Path) -> None:
    started: list[tuple[str, str, str]] = []

    class _CoexistExecutor:
        def list_sessions(self, account: ColabAccountProfile) -> list[str]:
            if account.account_id == "acct-busy-ls":
                return ["lc-colab-01"]
            return []

        def get_active_assignments(self, account: ColabAccountProfile) -> int:
            if account.account_id == "acct-busy-assign":
                return 1
            return 0

        def start_runtime(
            self, account: ColabAccountProfile, session_id: str, gpu_tier: GpuTierSpec, **kwargs: object
        ) -> tuple[bool, str]:
            started.append((account.account_id, session_id, str(kwargs.get("router_url") or "")))
            return True, "ok"

        def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
            return True

        def get_usage(self, account: ColabAccountProfile) -> dict[str, float]:
            return {"balance_cu": 90.0}

        def verify_oauth(self, account: ColabAccountProfile) -> tuple[bool, str]:
            return True, "ok"

    class _DemandRouter:
        def get_fleet_status(self) -> RouterFleetSnapshot:
            return RouterFleetSnapshot(active_requests=1, recent_requests_5m=1, workers=[])

        def reclaim_worker(self, node_id: str, *, reason: str) -> dict[str, bool]:
            return {"ok": True}

        def verify_auth(self) -> tuple[bool, str]:
            return True, "ok"

    cfg = SupervisorConfig(
        router_url="http://127.0.0.1:5989",
        worker_router_url="https://api.example.com",
        worker_key="test-worker-key-123456",
        accounts=[
            ColabAccountProfile("acct-busy-ls", tmp_path / "a1", priority=10),
            ColabAccountProfile("acct-busy-assign", tmp_path / "a2", priority=20),
            ColabAccountProfile("acct-free", tmp_path / "a3", priority=30),
        ],
        session_prefix="qwen4",
        min_runtimes=0,
        max_fleet_size=1,
        parallel_tier_probes=1,
        state_file=tmp_path / "state.json",
        telemetry_file=tmp_path / "telemetry.json",
    )
    sup = QwenFleetSupervisor(cfg, executor=_CoexistExecutor(), router=_DemandRouter(), time_fn=lambda: 1_770_000_000.0)
    rep = sup.reconcile_once()

    assert len(started) == 1
    assert started[0][0] == "acct-free"
    assert started[0][1].startswith("qwen4-")
    assert started[0][2] == "https://api.example.com"
    assert "acct-busy-ls:busy_external_workload" in rep.budget_skipped_accounts
    assert "acct-busy-assign:busy_external_workload" in rep.budget_skipped_accounts
    assert (tmp_path / "telemetry.json").is_file()


def test_subprocess_executor_uses_colab_sessions_and_usage_and_ignores_update_banner(tmp_path: Path) -> None:
    from qwen_fleet_supervisor import SubprocessColabExecutor

    seen_cmds: List[List[str]] = []

    def fake_runner(cmd: List[str], timeout: float, env: Dict[str, str]) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(
                cmd,
                0,
                "[colab] A new version of Colab CLI is available: 0.8.1\n"
                "[qwen4-01] gpu-l4-s-abc | Hardware: L4\n"
                "[lc-colab-01] gpu-h100-s-def | Hardware: H100\n",
                "",
            )
        if cmd[1] == "usage":
            return subprocess.CompletedProcess(
                cmd,
                0,
                "Current balance: 120.5 compute units\nUsage rate: 2.73/hr\nActive assignments: 2\n",
                "",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    acct = ColabAccountProfile("acct-1", tmp_path / "acct-1")
    ex = SubprocessColabExecutor("colab", runner=fake_runner)
    assert ex.list_sessions(acct) == ["qwen4-01", "lc-colab-01"]
    assert ex.get_active_assignments(acct) == 2
    assert seen_cmds[0][1] == "sessions"
    assert seen_cmds[1][1] == "usage"


def test_supervisor_tier_503_backoff_skips_sold_out_tiers_and_emits_boot_stages(tmp_path: Path) -> None:
    import json

    now = [1_770_000_000.0]
    probed_tiers: List[str] = []
    live_sessions: List[str] = []
    l4_should_fail = [False]

    class _BackoffExecutor:
        def list_sessions(self, account: ColabAccountProfile) -> List[str]:
            return list(live_sessions)

        def start_runtime(
            self, account: ColabAccountProfile, session_id: str, gpu_tier: GpuTierSpec, **_: Any
        ) -> Tuple[bool, str]:
            probed_tiers.append(gpu_tier.tier_id)
            if gpu_tier.tier_id in ("G4-BLACKWELL-96GB", "H100"):
                return False, "start_session_failed: HTTP 503 Service Unavailable: cannot assign backend"
            if gpu_tier.tier_id == "L4-24GB" and l4_should_fail[0]:
                return False, "start_session_failed: HTTP 503 Service Unavailable: no backend"
            live_sessions.append(session_id)
            return True, "allocated"

        def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
            if session_id in live_sessions:
                live_sessions.remove(session_id)
            return True

        def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]:
            return {"balance_cu": 100.0, "usage_rate_cu_hr": 0.0}

        def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]:
            return True, "ok"

    class _MutableRouter:
        def __init__(self) -> None:
            self.active_requests = 0
            self.recent_5m = 0
            self.workers: List[RouterWorkerSnapshot] = []

        def get_fleet_status(self) -> RouterFleetSnapshot:
            return RouterFleetSnapshot(self.active_requests, self.recent_5m, list(self.workers))

        def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]:
            return {"ok": True}

        def verify_auth(self) -> Tuple[bool, str]:
            return True, "ok"

    telem_path = tmp_path / "telemetry.json"
    router = _MutableRouter()
    cfg = SupervisorConfig(
        router_url="http://127.0.0.1:5989",
        worker_key="worker-key-12345678",
        accounts=[ColabAccountProfile("acct-1", tmp_path / "a1", daily_cu_cap=100.0, max_concurrent_runtimes=2)],
        gpu_priority=("G4-BLACKWELL-96GB", "H100", "L4-24GB"),
        min_runtimes=0,
        max_fleet_size=2,
        requests_per_runtime=1,
        max_starts_per_cycle=1,
        tier_503_backoff_seconds=600.0,
        state_file=tmp_path / "state.json",
        telemetry_file=telem_path,
    )
    sup = QwenFleetSupervisor(cfg, executor=_BackoffExecutor(), router=router, time_fn=lambda: now[0])

    # 1. Idle -> boot_stage == "idle"
    sup.reconcile_once()
    t0 = json.loads(telem_path.read_text(encoding="utf-8"))
    assert t0["boot_stage"] == "idle"
    assert t0["warming"] is False

    # 2. First activation: G4 & H100 return 503 (backed off), L4 wins -> bootstrapping_runtime
    router.active_requests = 1
    router.recent_5m = 1
    r1 = sup.reconcile_once()
    assert len(r1.started) == 1
    assert r1.started[0]["gpu_tier"] == "L4-24GB"
    assert probed_tiers == ["G4-BLACKWELL-96GB", "H100", "L4-24GB"]
    t1 = json.loads(telem_path.read_text(encoding="utf-8"))
    assert t1["boot_stage"] == "bootstrapping_runtime"
    assert t1["warming"] is True
    assert t1["boot_tier"] == "L4-24GB"
    assert set(t1["backed_off_tiers"]) == {"G4-BLACKWELL-96GB", "H100"}

    # 3. Second activation 60s later: backed-off G4 & H100 are skipped; L4 is probed FIRST!
    now[0] += 60.0
    probed_tiers.clear()
    router.active_requests = 2
    router.recent_5m = 2
    r2 = sup.reconcile_once()
    assert len(r2.started) == 1
    assert probed_tiers == ["L4-24GB"]

    # 4. Worker comes healthy -> boot_stage == "ready", warming == False
    router.workers = [
        RouterWorkerSnapshot(
            node_id=r1.started[0]["session_id"],
            healthy=True,
            is_active=True,
            in_flight_requests=0,
            heartbeat_age_ms=100.0,
        )
    ]
    sup.reconcile_once()
    t3 = json.loads(telem_path.read_text(encoding="utf-8"))
    assert t3["boot_stage"] == "ready"
    assert t3["warming"] is False

    # 5. If L4 also fails while G4/H100 are backed off, supervisor still falls back to backed-off tiers (no deadlock)
    live_sessions.clear()
    router.workers.clear()
    sup.runtimes.clear()
    probed_tiers.clear()
    l4_should_fail[0] = True
    router.active_requests = 1
    sup.reconcile_once()
    assert probed_tiers == ["L4-24GB", "G4-BLACKWELL-96GB", "H100"]


def test_supervisor_immediately_stops_warming_runtime_on_cancel(tmp_path: Path) -> None:
    import json

    now = [1_770_000_000.0]
    live_sessions: set[str] = set()
    stopped_sessions: List[str] = []
    reclaimed_nodes: List[Tuple[str, str]] = []

    class _CancelExecutor:
        def list_sessions(self, account: ColabAccountProfile) -> List[str]:
            return sorted(live_sessions)

        def start_runtime(
            self,
            account: ColabAccountProfile,
            session_id: str,
            tier: GpuTierSpec,
            *,
            router_url: str,
            worker_key: str,
            idle_shutdown_seconds: int,
            max_session_ttl_seconds: int = 14400,
            engine: str,
            quant: str,
            model_id: str,
        ) -> Tuple[bool, str]:
            live_sessions.add(session_id)
            return True, "started"

        def stop_runtime(self, account: ColabAccountProfile, session_id: str) -> bool:
            live_sessions.discard(session_id)
            stopped_sessions.append(session_id)
            return True

        def get_usage(self, account: ColabAccountProfile) -> Dict[str, Optional[float]]:
            return {"balance_cu": 500.0, "usage_rate_cu_hr": 2.0}

        def verify_oauth(self, account: ColabAccountProfile) -> Tuple[bool, str]:
            return True, "ok"

    class _CancelRouter:
        def __init__(self) -> None:
            self.active_requests = 0
            self.recent_5m = 0
            self.cancel_warming_requested = False
            self.workers: List[RouterWorkerSnapshot] = []

        def get_fleet_status(self) -> RouterFleetSnapshot:
            return RouterFleetSnapshot(
                active_requests=self.active_requests,
                recent_requests_5m=self.recent_5m,
                workers=list(self.workers),
                cancel_warming_requested=self.cancel_warming_requested,
            )

        def reclaim_worker(self, node_id: str, *, reason: str) -> Dict[str, Any]:
            reclaimed_nodes.append((node_id, reason))
            return {"ok": True}

        def verify_auth(self) -> Tuple[bool, str]:
            return True, "ok"

    telem_path = tmp_path / "telemetry.json"
    router = _CancelRouter()
    cfg = SupervisorConfig(
        router_url="http://127.0.0.1:5989",
        worker_key="worker-key-12345678",
        accounts=[ColabAccountProfile("acct-1", tmp_path / "a1", daily_cu_cap=100.0, max_concurrent_runtimes=1)],
        gpu_priority=("L4-24GB",),
        min_runtimes=0,
        max_fleet_size=1,
        requests_per_runtime=1,
        max_starts_per_cycle=1,
        idle_shutdown_seconds=900.0,
        state_file=tmp_path / "state.json",
        telemetry_file=telem_path,
    )
    sup = QwenFleetSupervisor(cfg, executor=_CancelExecutor(), router=router, time_fn=lambda: now[0])

    # 1. Start warming a runtime
    router.recent_5m = 1
    r1 = sup.reconcile_once()
    assert len(r1.started) == 1
    sid = r1.started[0]["session_id"]
    assert sid in sup.runtimes
    assert json.loads(telem_path.read_text(encoding="utf-8"))["boot_stage"] == "bootstrapping_runtime"

    # 2. Caller hits Ctrl+C -> router clears recent_5m and sets cancel_warming_requested=True
    now[0] += 15.0
    router.recent_5m = 0
    router.cancel_warming_requested = True
    r2 = sup.reconcile_once()
    assert sid in r2.stopped_idle
    assert sid in stopped_sessions
    assert sid not in sup.runtimes
    assert reclaimed_nodes == [(sid, "activation_cancelled")]
    t2 = json.loads(telem_path.read_text(encoding="utf-8"))
    assert t2["boot_stage"] == "idle"
    assert t2["warming"] is False


def test_supervisor_forwards_max_session_ttl_seconds_to_worker_spec(tmp_path: Path) -> None:
    from qwen_fleet_supervisor import GPU_TIER_SPECS, SubprocessColabExecutor

    captured_specs: List[Any] = []

    class _FakeMgr:
        def start_session(self, spec: Any, **_: Any) -> Dict[str, Any]:
            captured_specs.append(spec)
            return {"ok": True, "launch_output": "DAEMON_STARTED"}

    acct = ColabAccountProfile("acct-ttl", tmp_path / "ttl", daily_cu_cap=400.0, max_concurrent_runtimes=1)
    ex = SubprocessColabExecutor(colab_bin="colab", fleet_manager_factory=lambda _a: _FakeMgr())
    ok, _ = ex.start_runtime(
        acct,
        "qwen4-ttl01",
        GPU_TIER_SPECS["T4-HIGH-RAM"],
        router_url="https://router.example.com",
        worker_key="wk-123",
        idle_shutdown_seconds=1800,
        max_session_ttl_seconds=36000,
        engine="llama_cpp",
        quant="Q4_K_M",
        model_id="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
    )
    assert ok is True
    assert len(captured_specs) == 1
    assert captured_specs[0].idle_unassign_seconds == 1800
    assert captured_specs[0].max_session_ttl_seconds == 36000


