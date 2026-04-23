#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
# shellcheck source=tools/remote/common.sh
source "${script_dir}/common.sh"

steptron_remote::require_env REMOTE_HOST REMOTE_USER REMOTE_ROOT REMOTE_PYTHON
steptron_remote::require_local_cmd git rsync ssh base64

"${script_dir}/bootstrap_host.sh"

remote_repo_dir="$(steptron_remote::remote_repo_dir)"
local_python="$(steptron_remote::local_python)"

cd "${repo_root}"

rsync \
  -az \
  --delete \
  --exclude '.git/' \
  --exclude '.context/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude '.mypy_cache/' \
  --exclude '.ruff_cache/' \
  --exclude 'artifacts/' \
  -e "$(steptron_remote::rsync_ssh_arg)" \
  "${repo_root}/" \
  "$(steptron_remote::remote_login):${remote_repo_dir}/"

source_metadata_json="$("${local_python}" - <<'PY'
import json
import subprocess
from datetime import datetime, timezone

sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
dirty = bool(subprocess.check_output(["git", "status", "--short"], text=True).strip())
branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()

print(
    json.dumps(
        {
            "git_sha": sha,
            "git_branch": branch,
            "git_dirty": dirty,
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        sort_keys=True,
    )
)
PY
)"
source_metadata_b64="$(printf '%s' "${source_metadata_json}" | base64 | tr -d '\n')"

steptron_remote::ssh env \
  REMOTE_REPO_DIR="${remote_repo_dir}" \
  SOURCE_METADATA_B64="${source_metadata_b64}" \
  bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "${REMOTE_REPO_DIR}/.context"
printf '%s' "${SOURCE_METADATA_B64}" | base64 --decode > "${REMOTE_REPO_DIR}/.context/remote_sync_metadata.json"

cd "${REMOTE_REPO_DIR}"
export PATH="${REMOTE_REPO_DIR}/.venv/bin:${PATH}"

if "${REMOTE_REPO_DIR}/.venv/bin/uv" sync; then
  echo "Remote dependencies synchronized with uv."
else
  "${REMOTE_REPO_DIR}/.venv/bin/python" -m pip install -e .
  echo "Fell back to pip install -e . on the remote host."
fi

echo "Remote repo sync complete."
echo "  remote repo: ${REMOTE_REPO_DIR}"
REMOTE
