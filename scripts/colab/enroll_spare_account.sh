#!/usr/bin/env bash
# Helper to enroll a Google Colab account into an isolated OAuth HOME directory
# with optional fixed-ISP proxy routing from an egress JSON file.
#
# Usage:
#   ./scripts/colab/enroll_spare_account.sh <account_id> [accounts_root] [egress_json] [colab_bin]
#
# Example:
#   ./scripts/colab/enroll_spare_account.sh acct-02 ~/.config/qwen-colab/accounts ./egress.json

set -euo pipefail

ACCOUNT_ID="${1:-}"
ACCOUNTS_ROOT="${2:-${QWEN_COLAB_HOME_ROOT:-$HOME/.config/qwen-colab/accounts}}"
EGRESS_FILE="${3:-${GOOGLE_ACCOUNT_EGRESS_FILE:-}}"
COLAB_BIN="${4:-${COLAB_CLI_BIN:-$(command -v colab || echo /opt/colab-venv/bin/colab)}}"

if [[ -z "${ACCOUNT_ID}" ]]; then
  echo "Usage: $0 <account_id> [accounts_root] [egress_json] [colab_bin]" >&2
  exit 1
fi
if [[ ! "${ACCOUNT_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$ ]]; then
  echo "ERROR: Invalid account_id '${ACCOUNT_ID}'" >&2
  exit 1
fi

ACCT_HOME="${ACCOUNTS_ROOT%/}/${ACCOUNT_ID}"
mkdir -p "${ACCT_HOME}/.config/colab-cli" "${ACCT_HOME}/.cache"
chmod 700 "${ACCT_HOME}"

PROXY_URL=""
if [[ -n "${EGRESS_FILE}" && -f "${EGRESS_FILE}" ]]; then
  PROXY_URL="$(python3 - "${EGRESS_FILE}" "${ACCOUNT_ID}" <<'PY'
import json, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
accounts = data.get("accounts") if isinstance(data, dict) and isinstance(data.get("accounts"), dict) else data
entry = (accounts or {}).get(sys.argv[2]) or {}
print(str(entry.get("proxy_url") or entry.get("egress") or "").strip())
PY
)"
fi

export HOME="${ACCT_HOME}"
export XDG_CONFIG_HOME="${ACCT_HOME}/.config"
export XDG_CACHE_HOME="${ACCT_HOME}/.cache"

if [[ -n "${PROXY_URL}" ]]; then
  export HTTP_PROXY="${PROXY_URL}" HTTPS_PROXY="${PROXY_URL}" ALL_PROXY="${PROXY_URL}"
  export http_proxy="${PROXY_URL}" https_proxy="${PROXY_URL}" all_proxy="${PROXY_URL}"
  export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
  echo "[enroll] Using fixed egress proxy for '${ACCOUNT_ID}'"
fi

echo "[enroll] Starting isolated Colab OAuth login for '${ACCOUNT_ID}' (HOME=${ACCT_HOME})"
"${COLAB_BIN}" auth login
echo "[enroll] Verifying account balance & active assignments:"
"${COLAB_BIN}" usage
