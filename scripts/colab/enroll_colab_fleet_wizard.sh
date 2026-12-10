#!/usr/bin/env bash
# ==============================================================================
# Resumable Google Colab Fleet OAuth Enrollment Wizard (Qwen4-35B)
# ==============================================================================
# Walks you and your friend through one-time Google OAuth consent for each
# Colab account under `ACCOUNTS_ROOT/<account_id>/.config/colab-cli/`, optionally
# routing each account strictly through its pinned proxy in `EGRESS_FILE`.
#
# Usage:
#   ./scripts/colab/enroll_colab_fleet_wizard.sh [account_id_1 account_id_2 ...]
# ==============================================================================

set -euo pipefail

if [[ -t 1 ]] && command -v tput >/dev/null 2>&1 && [[ "$(tput colors 2>/dev/null || echo 0)" -ge 8 ]]; then
  BOLD=$(tput bold); DIM=$(tput dim); RESET=$(tput sgr0)
  BLUE=$(tput setaf 4); GREEN=$(tput setaf 2); YELLOW=$(tput setaf 3)
else
  BOLD=""; DIM=""; RESET=""; BLUE=""; GREEN=""; YELLOW=""
fi

FLEET_CONFIG="${QWEN_FLEET_CONFIG:-configs/fleet.json}"
EGRESS_FILE="${GOOGLE_ACCOUNT_EGRESS_FILE:-}"
ACCOUNTS_ROOT="${QWEN_COLAB_HOME_ROOT:-${HOME}/.config/qwen-colab/accounts}"
COLAB_PYTHON="${COLAB_PYTHON:-$(command -v python3)}"
COLAB_BIN="${COLAB_CLI_BIN:-$(command -v colab || echo /opt/colab-venv/bin/colab)}"
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

say()  { printf '  %s\n' "$1"; }
step() { printf '  %s•%s %s\n' "$BLUE" "$RESET" "$1"; }
note() { printf '  %s%s%s\n' "$DIM" "$1" "$RESET"; }
warn() { printf '  %s! %s%s\n' "$YELLOW" "$1" "$RESET"; }

confirm() {
  local reply=""
  printf '  %s? %s [y/N] ' "$YELLOW" "$1"
  read -r reply || true
  [[ "$reply" =~ ^[Yy] ]]
}

if [[ ! -x "$COLAB_BIN" ]]; then
  warn "google-colab-cli not found at ${COLAB_BIN}. Install with: pip install google-colab-cli"
  exit 1
fi

FILTER_ARGS=("$@")
ROSTER_LINES="$("$COLAB_PYTHON" - "$FLEET_CONFIG" "$EGRESS_FILE" "$ACCOUNTS_ROOT" "${FILTER_ARGS[@]}" <<'PYEOF'
import json, sys
from pathlib import Path

fleet_cfg = Path(sys.argv[1])
egress_file = Path(sys.argv[2]) if sys.argv[2] else None
accounts_root = Path(sys.argv[3])
filters = [a.strip() for a in sys.argv[4:] if a.strip()]

egress_map = {}
if egress_file and egress_file.is_file():
    raw = json.loads(egress_file.read_text(encoding="utf-8"))
    egress_map = dict(raw.get("accounts") or {})

def has_token(home: Path) -> bool:
    for rel in ((".config", "colab-cli"), (".config", "google-colab-cli")):
        d = home.joinpath(*rel)
        if not d.is_dir():
            continue
        for item in d.iterdir():
            if item.is_file() and item.name not in ("colab.log", "settings.json"):
                if item.stat().st_size > 20 and item.suffix in (".json", ".pickle", ".db", ""):
                    return True
    return False

seen = set()
rows = []
if fleet_cfg.is_file():
    cfg = json.loads(fleet_cfg.read_text(encoding="utf-8"))
    root = Path(cfg.get("accounts_root") or accounts_root)
    for item in cfg.get("accounts") or []:
        aid = str(item.get("account_id") or "").strip()
        if not aid or not item.get("enabled", True):
            continue
        if filters and aid not in filters:
            continue
        home = Path(item.get("oauth_home_dir") or (root / aid))
        ip = item.get("expected_exit_ip") or (egress_map.get(aid) or {}).get("ip") or "direct"
        rows.append((aid, str(home), str(ip), "1" if has_token(home) else "0"))
        seen.add(aid)

for aid in filters:
    if aid not in seen:
        home = accounts_root / aid
        ip = (egress_map.get(aid) or {}).get("ip") or "direct"
        rows.append((aid, str(home), str(ip), "1" if has_token(home) else "0"))

for r in rows:
    print("\t".join(r))
PYEOF
)"

printf '\n%s%s  Qwen4-35B Google Colab Fleet OAuth Enrollment%s\n\n' "$BOLD" "$BLUE" "$RESET"

ENROLLED=()
PENDING=()
PENDING_IPS=()

while IFS=$'\t' read -r aid ahome aip aenrolled; do
  [[ -z "$aid" ]] && continue
  if [[ "$aenrolled" == "1" ]]; then
    ENROLLED+=("${aid} (${aip})")
  else
    PENDING+=("${aid}")
    PENDING_IPS+=("${aip}")
  fi
done <<< "${ROSTER_LINES}"

say "Already enrolled accounts: ${#ENROLLED[@]}"
for e in "${ENROLLED[@]}"; do
  printf '  %sOK%s %s\n' "$GREEN" "$RESET" "$e"
done
printf '\n'

if (( ${#PENDING[@]} == 0 )); then
  say "No pending accounts to enroll. Pass an account id explicitly to add one:"
  note "  ./scripts/colab/enroll_colab_fleet_wizard.sh friend-colab-01"
  exit 0
fi

say "Pending accounts awaiting one-time Google OAuth consent: ${#PENDING[@]}"
for idx in "${!PENDING[@]}"; do
  step "${PENDING[$idx]} (egress: ${PENDING_IPS[$idx]})"
done
printf '\n'

for idx in "${!PENDING[@]}"; do
  acct="${PENDING[$idx]}"
  ip="${PENDING_IPS[$idx]}"
  if ! confirm "Enroll ${acct} (${ip}) now?"; then
    warn "Skipped ${acct}."
    continue
  fi
  step "Open a browser signed into Google account '${acct}', open the OAuth URL below, click Allow, and paste the code."
  ENROLL_ARGS=(
    --mode enroll
    --enroll-account "${acct}"
    --accounts-root "${ACCOUNTS_ROOT}"
    --colab-bin "${COLAB_BIN}"
  )
  if [[ -n "${EGRESS_FILE}" && -f "${EGRESS_FILE}" ]]; then
    ENROLL_ARGS+=(--egress-file "${EGRESS_FILE}")
  fi
  if "$COLAB_PYTHON" "$SCRIPTS_DIR/qwen_gpu_watchdog.py" "${ENROLL_ARGS[@]}"; then
    printf '  %sOK%s enrolled %s (auto-discovered by supervisor & watchdog on next tick)\n' "$GREEN" "$RESET" "$acct"
  else
    warn "Enrollment did not complete for ${acct}; re-run: $0 ${acct}"
  fi
done

printf '\n%s%s  Enrollment pass complete.%s\n' "$BOLD" "$GREEN" "$RESET"
