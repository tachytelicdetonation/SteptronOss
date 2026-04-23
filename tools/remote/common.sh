#!/usr/bin/env bash

set -euo pipefail

steptron_remote::require_env() {
  local name
  for name in "$@"; do
    if [[ -z "${!name:-}" ]]; then
      echo "Missing required environment variable: ${name}" >&2
      exit 1
    fi
  done
}

steptron_remote::require_local_cmd() {
  local cmd
  for cmd in "$@"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "Missing required local command: ${cmd}" >&2
      exit 1
    fi
  done
}

steptron_remote::local_python() {
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return 0
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python
    return 0
  fi
  echo "python3 or python is required locally." >&2
  exit 1
}

steptron_remote::remote_port() {
  printf '%s' "${REMOTE_PORT:-22}"
}

steptron_remote::remote_login() {
  printf '%s@%s' "${REMOTE_USER}" "${REMOTE_HOST}"
}

steptron_remote::remote_repo_dir() {
  printf '%s/repo' "${REMOTE_ROOT}"
}

steptron_remote::remote_run_root() {
  printf '%s/runs/%s' "${REMOTE_ROOT}" "${STEPTRON_RUN_NAME}"
}

steptron_remote::remote_meet_dir() {
  printf '%s' "${STEPTRON_MEET_DIR:-${REMOTE_ROOT}/meet}"
}

steptron_remote::ssh() {
  ssh -p "$(steptron_remote::remote_port)" "$(steptron_remote::remote_login)" "$@"
}

steptron_remote::rsync_ssh_arg() {
  printf 'ssh -p %s' "$(steptron_remote::remote_port)"
}
