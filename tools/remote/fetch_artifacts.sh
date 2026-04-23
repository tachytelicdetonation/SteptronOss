#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
# shellcheck source=tools/remote/common.sh
source "${script_dir}/common.sh"

steptron_remote::require_env REMOTE_HOST REMOTE_USER REMOTE_ROOT STEPTRON_RUN_NAME
steptron_remote::require_local_cmd rsync

local_fetch_root="${1:-${repo_root}/.context/remote_dipo}"
mkdir -p "${local_fetch_root}"

remote_run_root="$(steptron_remote::remote_run_root)"
local_run_root="${local_fetch_root}/${STEPTRON_RUN_NAME}"

rsync \
  -az \
  -e "$(steptron_remote::rsync_ssh_arg)" \
  "$(steptron_remote::remote_login):${remote_run_root}/" \
  "${local_run_root}/"

echo "Fetched remote artifacts."
echo "  remote: ${remote_run_root}"
echo "  local : ${local_run_root}"
