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
            # Include a LongCat session on acct-a — supervisor MUST ignore it!
            return ["lc-colab-01"] if account.account_id == "acct-a" else []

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
            ColabAccountProfile("acct-a", tmp_path / "a", daily_cu_cap=100.0),
            ColabAccountProfile("acct-b", tmp_path / "b", daily_cu_cap=100.0),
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
    assert len(rep.started) == 1
    assert len(started) == 2  # both accounts probed in parallel
    assert len(stopped) == 1  # duplicate winner immediately stopped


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
