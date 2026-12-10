#!/usr/bin/env python3
"""
Multi-Account Parallel Google Colab GPU Watchdog for Qwen4-35B-A3B-OBLITERATED
(`qwen_gpu_watchdog.py`).

Watches ALL enrolled Google Colab accounts in parallel (auto-discovering newly enrolled
accounts every cycle with zero restart), optionally binding each account to its pinned
proxy in `--egress-file`.

Key guarantees:
  - Strict GPU tier priority (default: `G4` RTX PRO 6000 Blackwell 96 GB -> `H100` 80 GB -> `A100-80GB`).
  - Atomic single-winner lock across concurrent account probes: if two accounts allocate
    in the same parallel wave, the duplicate immediately executes `colab stop` (~0.00 CU burn).
  - Active-assignment guard: skips accounts with `active_assignments > 0` so Qwen4 NEVER
    collides with a running LongCat 1.6 session on the same Google Colab account!
  - Modes:
      * `watch-and-host` — Snipes the first available target GPU and immediately launches
                           `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` on it via `QwenColabFleetManager`.
      * `list-accounts`  — Shows enrolled vs pending accounts & live CU balances (0 CU burned).
      * `enroll`         — Runs interactive `colab auth login` inside an account's isolated HOME.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen_colab_fleet import DEFAULT_MODEL_ID, QwenColabFleetManager, QwenSessionSpec, default_colab_bin  # noqa: E402

PROXY_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@]+)@")
AUTH_ERR_RE = re.compile(
    r"(\b401\b|\b403\b|\b429\b|unauthorized|unauthenticated|invalid_grant|refresherror|re-?authenticate|quota\s+exceeded|rate.?limit)",
    re.IGNORECASE,
)
TRANSIENT_503_RE = re.compile(
    r"(\b503\b|service\s+unavailable|timed?\s*out|backend\s+unavailable|creating\s+session)",
    re.IGNORECASE,
)

DEFAULT_ACCOUNTS_ROOT = Path(
    os.environ.get("QWEN_COLAB_HOME_ROOT", str(Path.home() / ".config" / "qwen-colab" / "accounts"))
)

GPU_TIER_ARGS: Dict[str, List[str]] = {
    "G4": ["--gpu", "G4"],
    "G4-BLACKWELL-96GB": ["--gpu", "G4"],
    "H100": ["--gpu", "H100"],
    "H100-80GB": ["--gpu", "H100"],
    "A100-80GB": ["--gpu", "A100", "--high-mem"],
    "A100-HM": ["--gpu", "A100", "--high-mem"],
    "A100-40GB": ["--gpu", "A100"],
    "L4": ["--gpu", "L4"],
    "L4-24GB": ["--gpu", "L4"],
}

SubprocessRunner = Callable[[List[str], Dict[str, str], float], subprocess.CompletedProcess[str]]


def redact_secrets(text: str) -> str:
    return PROXY_CRED_RE.sub(r"\1***@", str(text or ""))


def _default_runner(cmd: List[str], env: Dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
    )


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {redact_secrets(msg)}", flush=True)


@dataclass
class EnrolledAccount:
    account_id: str
    home_dir: Path
    proxy_url: Optional[str] = None
    egress_ip: Optional[str] = None
    provider: Optional[str] = None
    products: List[str] = field(default_factory=list)

    def build_env(self, base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        env = dict(os.environ if base_env is None else base_env)
        env["HOME"] = str(self.home_dir)
        env["XDG_CONFIG_HOME"] = str(self.home_dir / ".config")
        env["XDG_CACHE_HOME"] = str(self.home_dir / ".cache")
        if self.proxy_url:
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env[k] = self.proxy_url
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
        else:
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env.pop(k, None)
        return env


@dataclass
class AllocationWin:
    account: EnrolledAccount
    session: str
    tier: str
    alloc_seconds: float
    round_num: int


def _has_colab_oauth_creds(home_dir: Path) -> bool:
    for rel in ((".config", "colab-cli"), (".config", "google-colab-cli")):
        cfg_dir = home_dir.joinpath(*rel)
        if not cfg_dir.is_dir():
            continue
        for item in cfg_dir.iterdir():
            if item.is_file() and item.stat().st_size > 20 and item.suffix in (".json", ".pickle", ".db", ""):
                if item.name not in ("colab.log", "settings.json"):
                    return True
    return False


def load_egress_map(egress_file: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if egress_file is None or not Path(egress_file).is_file():
        return {}
    try:
        data = json.loads(Path(egress_file).read_text(encoding="utf-8"))
        return dict(data.get("accounts") or {}) if isinstance(data, dict) else {}
    except Exception as exc:
        log(f"WARN failed reading egress file {egress_file}: {exc}")
        return {}


def discover_enrolled_accounts(
    accounts_root: Path = DEFAULT_ACCOUNTS_ROOT,
    egress_file: Optional[Path] = None,
    only_accounts: Optional[Sequence[str]] = None,
) -> List[EnrolledAccount]:
    egress_map = load_egress_map(egress_file)
    wanted = {a.strip() for a in (only_accounts or []) if a.strip()}
    discovered: List[EnrolledAccount] = []
    if not accounts_root.is_dir():
        return discovered
    for child in sorted(accounts_root.iterdir()):
        if not child.is_dir():
            continue
        aid = child.name
        if wanted and aid not in wanted:
            continue
        if not _has_colab_oauth_creds(child):
            continue
        meta = egress_map.get(aid) or {}
        discovered.append(
            EnrolledAccount(
                account_id=aid,
                home_dir=child,
                proxy_url=meta.get("proxy_url") or None,
                egress_ip=meta.get("ip") or None,
                provider=meta.get("provider") or None,
                products=list(meta.get("products") or []),
            )
        )
    return discovered


class QwenMultiAccountWatchdog:
    """Watches N enrolled Colab accounts in parallel until one allocates a high-VRAM GPU for Qwen4."""

    def __init__(
        self,
        *,
        tiers: Sequence[str] = ("G4", "H100", "A100-80GB"),
        session_prefix: str = "qwen4-wd",
        accounts_root: Path = DEFAULT_ACCOUNTS_ROOT,
        egress_file: Optional[Path] = None,
        only_accounts: Optional[Sequence[str]] = None,
        colab_bin: Optional[str] = None,
        min_cu_balance: float = 5.0,
        auth_cooldown_seconds: float = 600.0,
        poll_interval_seconds: float = 60.0,
        status_file: Optional[Path] = None,
        runner: Optional[SubprocessRunner] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tiers = [t.strip() for t in tiers if t.strip()]
        for t in self.tiers:
            if t not in GPU_TIER_ARGS:
                raise ValueError(f"Unsupported tier '{t}'; valid: {sorted(GPU_TIER_ARGS)}")
        self.session_prefix = session_prefix
        self.accounts_root = accounts_root
        self.egress_file = egress_file
        self.only_accounts = list(only_accounts) if only_accounts else None
        self.colab_bin = colab_bin or default_colab_bin()
        self.min_cu_balance = float(min_cu_balance)
        self.auth_cooldown_seconds = float(auth_cooldown_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.status_file = status_file
        self.runner: SubprocessRunner = runner or _default_runner
        self.sleep_fn = sleep_fn
        self.monotonic_fn = monotonic_fn

        self._cooldown_until: Dict[str, float] = {}
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_win: Optional[AllocationWin] = None

    def request_stop(self) -> None:
        self._stop_event.set()

    def _colab(self, acct: EnrolledAccount, args: List[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        return self.runner([self.colab_bin, *args], acct.build_env(), timeout)

    def get_usage(self, acct: EnrolledAccount) -> Dict[str, Any]:
        try:
            res = self._colab(acct, ["usage"], timeout=30.0)
            raw = (res.stdout or "") + "\n" + (res.stderr or "")
            out: Dict[str, Any] = {"ok": res.returncode == 0, "rc": res.returncode}
            for k, pat, cast in (
                ("balance_cu", r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", float),
                ("usage_rate_cu_hr", r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", float),
                ("active_assignments", r"Active assignments:\s*(\d+)", int),
            ):
                m = re.search(pat, raw)
                out[k] = cast(m.group(1)) if m else None
            if res.returncode != 0:
                out["error"] = redact_secrets(raw.strip()[-240:])
            return out
        except Exception as exc:
            return {"ok": False, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    def stop_session(self, acct: EnrolledAccount, session: str) -> bool:
        try:
            res = self._colab(acct, ["stop", "-s", session], timeout=60.0)
            return res.returncode == 0
        except Exception as exc:
            log(f"WARN stop_session({acct.account_id}, {session}): {exc}")
            return False

    def _probe_one_account_tier(
        self,
        acct: EnrolledAccount,
        tier: str,
        round_num: int,
        winner_lock: threading.Lock,
        winner_event: threading.Event,
        winner_holder: List[AllocationWin],
    ) -> Dict[str, Any]:
        if winner_event.is_set() or self._stop_event.is_set():
            return {"account": acct.account_id, "tier": tier, "status": "skipped_already_won"}

        safe_acct = re.sub(r"[^A-Za-z0-9._-]", "-", acct.account_id)[:24].strip("-") or "acct"
        session = f"{self.session_prefix}-{safe_acct}"
        t0 = self.monotonic_fn()
        res = self._colab(acct, ["new", "-s", session, *GPU_TIER_ARGS[tier]], timeout=120.0)
        elapsed = round(self.monotonic_fn() - t0, 2)

        if res.returncode == 0:
            won = False
            with winner_lock:
                if not winner_event.is_set() and not self._stop_event.is_set():
                    win = AllocationWin(account=acct, session=session, tier=tier, alloc_seconds=elapsed, round_num=round_num)
                    winner_holder.append(win)
                    self._active_win = win
                    winner_event.set()
                    won = True
            if won:
                log(f"WINNER! {acct.account_id} allocated {tier} in {elapsed}s (session={session})")
                return {"account": acct.account_id, "tier": tier, "status": "won", "elapsed_s": elapsed, "session": session}
            log(f"Duplicate concurrent win on {acct.account_id} ({tier}); stopping {session} immediately (0 CU burn)...")
            self.stop_session(acct, session)
            return {"account": acct.account_id, "tier": tier, "status": "released_duplicate", "elapsed_s": elapsed}

        raw_err = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()
        tail = raw_err.splitlines()[-1][:180] if raw_err else f"rc={res.returncode}"
        is_transient = bool(TRANSIENT_503_RE.search(raw_err)) and not bool(
            re.search(r"(\b401\b|\b403\b|\b429\b|invalid_grant|unauthorized|unauthenticated)", raw_err, re.IGNORECASE)
        )
        if not is_transient and AUTH_ERR_RE.search(raw_err):
            with self._state_lock:
                self._cooldown_until[acct.account_id] = self.monotonic_fn() + self.auth_cooldown_seconds
            return {"account": acct.account_id, "tier": tier, "status": "cooldown", "elapsed_s": elapsed, "error": redact_secrets(tail)}
        return {"account": acct.account_id, "tier": tier, "status": "unavailable", "elapsed_s": elapsed, "error": redact_secrets(tail)}

    def wait_for_allocation(self, *, max_rounds: int = 0) -> Optional[AllocationWin]:
        round_num = 0
        while not self._stop_event.is_set():
            round_num += 1
            if max_rounds > 0 and round_num > max_rounds:
                return None

            accounts = discover_enrolled_accounts(self.accounts_root, self.egress_file, self.only_accounts)
            now = self.monotonic_fn()
            eligible: List[EnrolledAccount] = []
            for acct in accounts:
                if now < self._cooldown_until.get(acct.account_id, 0.0):
                    continue
                usage = self.get_usage(acct)
                if not usage.get("ok"):
                    with self._state_lock:
                        self._cooldown_until[acct.account_id] = now + self.auth_cooldown_seconds
                    continue
                if int(usage.get("active_assignments") or 0) > 0:
                    # Active-assignment guard: never steal or collide with running LongCat / Qwen sessions!
                    continue
                bal = usage.get("balance_cu")
                if bal is not None and bal < self.min_cu_balance:
                    continue
                eligible.append(acct)

            log(f"=== Qwen4 Watchdog round {round_num} | enrolled={len(accounts)} eligible={len(eligible)} tiers={self.tiers} ===")
            if not eligible:
                if max_rounds > 0 and round_num >= max_rounds:
                    return None
                self._interruptible_sleep(self.poll_interval_seconds)
                continue

            winner_lock = threading.Lock()
            winner_event = threading.Event()
            winner_holder: List[AllocationWin] = []

            for tier in self.tiers:
                if winner_event.is_set() or self._stop_event.is_set():
                    break
                with ThreadPoolExecutor(max_workers=max(1, len(eligible))) as pool:
                    futs = [
                        pool.submit(
                            self._probe_one_account_tier,
                            acct,
                            tier,
                            round_num,
                            winner_lock,
                            winner_event,
                            winner_holder,
                        )
                        for acct in eligible
                    ]
                    for fut in as_completed(futs):
                        try:
                            fut.result()
                        except Exception:
                            pass
                if winner_event.is_set():
                    break

            if winner_holder:
                return winner_holder[0]

            if max_rounds > 0 and round_num >= max_rounds:
                return None
            self._interruptible_sleep(self.poll_interval_seconds)
        return None

    def _interruptible_sleep(self, seconds: float) -> None:
        end = self.monotonic_fn() + seconds
        while not self._stop_event.is_set():
            rem = end - self.monotonic_fn()
            if rem <= 0:
                break
            self.sleep_fn(min(1.0, rem))


def run_enroll_account(
    account_id: str,
    *,
    accounts_root: Path,
    egress_file: Optional[Path],
    colab_bin: str,
) -> int:
    home = accounts_root / account_id
    home.mkdir(parents=True, exist_ok=True)
    (home / ".config" / "colab-cli").mkdir(parents=True, exist_ok=True)
    meta = load_egress_map(egress_file).get(account_id) or {}
    acct = EnrolledAccount(
        account_id=account_id,
        home_dir=home,
        proxy_url=meta.get("proxy_url") or None,
        egress_ip=meta.get("ip") or None,
    )
    proc = subprocess.run([colab_bin, "auth", "login"], env=acct.build_env())
    return int(proc.returncode)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Multi-Account Parallel Google Colab GPU Watchdog for Qwen4-35B")
    p.add_argument("--mode", default="watch-and-host", choices=("watch-and-host", "list-accounts", "enroll"))
    p.add_argument("--tiers", default="G4,H100,A100-80GB,A100-40GB,L4")
    p.add_argument("--session-prefix", default="qwen4-wd")
    p.add_argument("--accounts-root", type=Path, default=DEFAULT_ACCOUNTS_ROOT)
    p.add_argument("--egress-file", type=Path, default=None)
    p.add_argument("--enroll-account", default="")
    p.add_argument("--colab-bin", default=default_colab_bin())
    p.add_argument("--min-cu-balance", type=float, default=5.0)
    p.add_argument("--poll-interval", type=float, default=60.0)
    p.add_argument("--max-rounds", type=int, default=0)
    p.add_argument("--engine", default=os.environ.get("QWEN_ENGINE", "auto"))
    p.add_argument("--quant", default=os.environ.get("QWEN_QUANT", "auto"))
    p.add_argument("--model-id", default=os.environ.get("QWEN_MODEL_ID", DEFAULT_MODEL_ID))
    p.add_argument("--router-url", default=os.environ.get("QWEN_ROUTER_URL", ""))
    p.add_argument("--idle-unassign-seconds", type=int, default=900)
    p.add_argument("--max-session-ttl-seconds", type=int, default=14400)
    args = p.parse_args(argv)

    if args.mode == "enroll":
        if not args.enroll_account:
            p.error("--enroll-account is required for --mode enroll")
        return run_enroll_account(
            args.enroll_account,
            accounts_root=args.accounts_root,
            egress_file=args.egress_file,
            colab_bin=args.colab_bin,
        )

    if args.mode == "list-accounts":
        accts = discover_enrolled_accounts(args.accounts_root, args.egress_file)
        wd = QwenMultiAccountWatchdog(
            tiers=[t.strip() for t in args.tiers.split(",") if t.strip()],
            accounts_root=args.accounts_root,
            egress_file=args.egress_file,
            colab_bin=args.colab_bin,
        )
        rows = [
            {"account_id": a.account_id, "egress_ip": a.egress_ip, "usage": wd.get_usage(a)}
            for a in accts
        ]
        print(json.dumps({"enrolled_count": len(rows), "accounts": rows}, indent=2))
        return 0

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    wd = QwenMultiAccountWatchdog(
        tiers=tiers,
        session_prefix=args.session_prefix,
        accounts_root=args.accounts_root,
        egress_file=args.egress_file,
        colab_bin=args.colab_bin,
        min_cu_balance=args.min_cu_balance,
        poll_interval_seconds=args.poll_interval,
    )
    win = wd.wait_for_allocation(max_rounds=args.max_rounds)
    if win is None:
        log("No GPU allocated before stopping.")
        return 1

    # Immediately deploy Qwen4-35B onto the winning already-allocated Colab session!
    mgr = QwenColabFleetManager(
        colab_bin=args.colab_bin,
        account=win.account.account_id,
        egress_file=args.egress_file,
        colab_home_root=args.accounts_root,
        verify_proxy=bool(win.account.proxy_url),
    )
    gpu_flag = GPU_TIER_ARGS[win.tier][1]
    spec = QwenSessionSpec(
        session=win.session,
        gpu=gpu_flag,
        high_mem="--high-mem" in GPU_TIER_ARGS[win.tier],
        fallback_gpus=(),
        engine=args.engine,
        quant=args.quant,
        model_id=args.model_id,
        api_key=(os.environ.get("QWEN_API_KEY") or "").strip(),
        router_url=args.router_url,
        worker_key=(os.environ.get("QWEN_WORKER_KEY") or os.environ.get("QWEN_API_KEY") or "").strip(),
        hf_token=(os.environ.get("HF_TOKEN") or "").strip() or None,
        colab_account=win.account.account_id,
        enable_cloudflared=True,
        idle_unassign_seconds=args.idle_unassign_seconds,
        max_session_ttl_seconds=args.max_session_ttl_seconds,
        wait_ready=True,
    )
    res = mgr.start_session(spec, reuse_existing=True, rollback_on_failure=True)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
