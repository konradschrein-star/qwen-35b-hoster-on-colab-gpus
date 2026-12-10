# Qwen4-35B Colab GPU Production Operations Runbook

## 1. Compute-Unit (CU) Anti-Burn Watchdogs

Three independent safeguards prevent idle or broken Colab GPUs from draining Compute Units:

| Watchdog | Flag / Env | Default | Behavior |
| :--- | :--- | :---: | :--- |
| **Max Session TTL** | `--max-session-ttl-seconds` / `MAX_SESSION_TTL_SECONDS` | `14400` (`4h`) | Deregisters from Router and calls `google.colab.runtime.unassign()` (grants `300s` grace if requests are actively streaming) |
| **Idle Auto-Unassign** | `--idle-unassign-seconds` / `IDLE_UNASSIGN_SECONDS` | `900` (`15m`) | Watches `/metrics` token/request counters; unassigns when `in_flight == 0` and no new tokens have been generated for `15m` (`0` disables) |
| **Unhealthy Engine** | `--unhealthy-unassign-seconds` / `UNHEALTHY_UNASSIGN_SECONDS` | `600` (`10m`) | Unassigns if local `/health != 200` past threshold |
| **Start Failure Rollback** | `rollback_on_failure=True` | Always on | `qwen_colab_fleet.py start` runs `colab stop -s <session>` automatically if upload, bootstrap, or `--wait-ready` fails |
| **Supervisor Budget Caps** | `daily_cu_cap` / `min_cu_reserve` | `120 CU/day` / `5 CU` | Enforced on BOTH new launches and already-running runtimes, even if Router is unreachable |

---

## 2. Routine Fleet CLI Commands

```bash
# Provision with GPU priority fallback and wait until live HTTPS URL is ready:
python3 scripts/colab/qwen_colab_fleet.py start \
  -s qwen4-01 --gpu G4 --fallback-gpus H100,A100,L4 \
  --router-url https://qwen.yourdomain.com \
  --wait-ready

# Inspect live GPU VRAM, public URL, engine/quant, and active requests:
python3 scripts/colab/qwen_colab_fleet.py fleet-health --prefix qwen4-

# Live chat completion verification:
python3 scripts/colab/qwen_colab_fleet.py smoke-chat -s qwen4-01

# Dry-run sweep, then reap stale/idle/over-TTL Qwen4 sessions (cron every 5m):
python3 scripts/colab/qwen_colab_fleet.py reap --prefix qwen4- --dry-run
python3 scripts/colab/qwen_colab_fleet.py reap --prefix qwen4-

# Explicit graceful stop:
python3 scripts/colab/qwen_colab_fleet.py stop -s qwen4-01
```

---

## 3. Running the Shared Multi-Colab Router (`services/qwen-router/router.py`)

### Systemd Example (Linux VPS)

```ini
[Unit]
Description=Qwen4-35B Multi-Colab OpenAI/Anthropic Router
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/qwen-35b-hoster-on-colab-gpus
EnvironmentFile=/etc/qwen-colab/router.env
ExecStart=/opt/qwen-venv/bin/python3 services/qwen-router/router.py --host 127.0.0.1 --port 8080
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Put your secrets in `/etc/qwen-colab/router.env` (mode `0600`):

```bash
QWEN_WORKER_KEY=strong-shared-worker-hmac-secret
QWEN_CLIENT_API_KEY=konrad-key,friend-key
ALLOW_PRIVATE_WORKER_URLS=0
```

> **Nginx SSE Tip:** Disable proxy buffering (`proxy_buffering off; proxy_read_timeout 600s;`) on the reverse proxy location forwarding to `:8080` so token streaming arrives immediately with zero chunk delay.

---

## 4. Enrolling Additional Google Accounts (You + Your Friend)

```bash
./scripts/colab/enroll_colab_fleet_wizard.sh konrad-colab-01 friend-colab-01
```

Each account stores isolated OAuth tokens under `$QWEN_COLAB_HOME_ROOT/<account_id>/.config/colab-cli/`. Both `qwen_fleet_supervisor.py` and `qwen_gpu_watchdog.py` automatically discover newly enrolled accounts on the next poll cycle with zero daemon restart.

---

## 5. Zero-CU Verification Before Going Live

```bash
# 1. Deterministic zero-CU auto-scaler soak simulation:
python3 scripts/colab/qwen_fleet_supervisor.py --simulate-soak

# 2. Zero-CU preflight (checks Router HMAC auth + enrolled account OAuth & CU balances):
python3 scripts/colab/qwen_fleet_supervisor.py \
  --config configs/fleet.json \
  --preflight --allow-partial-preflight
```
