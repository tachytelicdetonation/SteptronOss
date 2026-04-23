#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=tools/remote/common.sh
source "${script_dir}/common.sh"

steptron_remote::require_env REMOTE_HOST REMOTE_USER REMOTE_ROOT REMOTE_PYTHON
steptron_remote::require_local_cmd ssh

remote_repo_dir="$(steptron_remote::remote_repo_dir)"
remote_meet_dir="$(steptron_remote::remote_meet_dir)"

steptron_remote::ssh env \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REMOTE_REPO_DIR="${remote_repo_dir}" \
  REMOTE_MEET_DIR="${remote_meet_dir}" \
  REMOTE_PYTHON="${REMOTE_PYTHON}" \
  bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "${REMOTE_ROOT}" "${REMOTE_REPO_DIR}" "${REMOTE_MEET_DIR}" "${REMOTE_ROOT}/runs"

if command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
  if sudo -n true >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get update -y
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y git rsync redis-server
  else
    echo "Skipping apt-based package install because passwordless sudo is unavailable."
    echo "Ensure git, rsync, and redis-server exist on the remote host."
  fi
else
  echo "Skipping apt-based package install. Ensure git, rsync, and redis-server exist on the remote host."
fi

if [[ ! -x "${REMOTE_REPO_DIR}/.venv/bin/python" ]]; then
  "${REMOTE_PYTHON}" -m venv "${REMOTE_REPO_DIR}/.venv"
fi

"${REMOTE_REPO_DIR}/.venv/bin/python" -m pip install --upgrade pip wheel uv

echo "Remote bootstrap complete."
echo "  repo: ${REMOTE_REPO_DIR}"
echo "  meet: ${REMOTE_MEET_DIR}"
echo "  venv: ${REMOTE_REPO_DIR}/.venv"
REMOTE
