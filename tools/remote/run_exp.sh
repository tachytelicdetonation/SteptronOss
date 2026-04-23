#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=tools/remote/common.sh
source "${script_dir}/common.sh"

steptron_remote::require_env REMOTE_HOST REMOTE_USER REMOTE_ROOT REMOTE_PYTHON STEPTRON_RUN_NAME
steptron_remote::require_local_cmd ssh base64

variant="${1:-}"
if [[ -z "${variant}" ]]; then
  echo "Usage: tools/remote/run_exp.sh <baseline|dipo> [exp overrides...]" >&2
  exit 1
fi
shift || true

case "${variant}" in
  baseline)
    dipo_alpha="0.0"
    ;;
  dipo)
    dipo_alpha="1.0"
    ;;
  *)
    echo "Unknown variant: ${variant}. Expected 'baseline' or 'dipo'." >&2
    exit 1
    ;;
esac

remote_repo_dir="$(steptron_remote::remote_repo_dir)"
remote_variant_root="$(steptron_remote::remote_run_root)/${variant}"
remote_variant_meet_dir="$(steptron_remote::remote_meet_dir)/${STEPTRON_RUN_NAME}/${variant}"

extra_overrides_b64=""
if [[ $# -gt 0 ]]; then
  extra_overrides_b64="$(printf '%s\n' "$@" | base64 | tr -d '\n')"
fi

steptron_remote::ssh env \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REMOTE_REPO_DIR="${remote_repo_dir}" \
  REMOTE_VARIANT_ROOT="${remote_variant_root}" \
  REMOTE_VARIANT_MEET_DIR="${remote_variant_meet_dir}" \
  STEPTRON_RUN_NAME="${STEPTRON_RUN_NAME}" \
  STEPTRON_MODEL_ID="${STEPTRON_MODEL_ID:-Qwen/Qwen3-1.7B-Base}" \
  STEPTRON_MODEL_DIR="${STEPTRON_MODEL_DIR:-}" \
  VARIANT="${variant}" \
  DIPO_ALPHA="${dipo_alpha}" \
  EXTRA_OVERRIDES_B64="${extra_overrides_b64}" \
  bash -s <<'REMOTE'
set -euo pipefail

if [[ ! -x "${REMOTE_REPO_DIR}/.venv/bin/python" ]]; then
  echo "Remote virtualenv missing at ${REMOTE_REPO_DIR}/.venv. Run tools/remote/sync_repo.sh first." >&2
  exit 1
fi

cd "${REMOTE_REPO_DIR}"
export PATH="${REMOTE_REPO_DIR}/.venv/bin:${PATH}"
mkdir -p "${REMOTE_VARIANT_ROOT}" "${REMOTE_VARIANT_MEET_DIR}"

resolved_model_dir="${STEPTRON_MODEL_DIR:-}"
if [[ -z "${resolved_model_dir}" ]]; then
  resolved_model_dir="$("${REMOTE_REPO_DIR}/.venv/bin/python" tools/remote/resolve_model_snapshot.py \
    --model-id "${STEPTRON_MODEL_ID}" \
    --cache-root "${REMOTE_ROOT}/hf_models")"
fi
export STEPTRON_MODEL_DIR="${resolved_model_dir}"
echo "Resolved model path: ${STEPTRON_MODEL_DIR}"

mapfile -t extra_overrides < <(
  if [[ -n "${EXTRA_OVERRIDES_B64:-}" ]]; then
    printf '%s' "${EXTRA_OVERRIDES_B64}" | base64 --decode
  fi
)

exp_path="playground/rlvr/qwen3_1p7b_rlvr_math_portable.py"
stdout_log="${REMOTE_VARIANT_ROOT}/stdout.log"
start_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

overrides=(
  "suffix=${VARIANT}"
  "log_dir=${REMOTE_VARIANT_ROOT}/tensorboard"
  "checkpoint_cfg.save_path=${REMOTE_VARIANT_ROOT}/checkpoints"
  "actor_model_cfg.vllm_cfg.hot_path=${REMOTE_VARIANT_ROOT}/hot"
  "trainer_cfg.alpha=${DIPO_ALPHA}"
)
if [[ ${#extra_overrides[@]} -gt 0 ]]; then
  overrides+=("${extra_overrides[@]}")
fi

command=(
  "${REMOTE_REPO_DIR}/.venv/bin/python"
  "tools/mp_run.py"
  "${exp_path}"
  "${overrides[@]}"
)

export STEPTRON_MEET_DIR="${REMOTE_VARIANT_MEET_DIR}"

set +e
(
  printf 'Start: %s\n' "${start_ts}"
  printf 'Command:'
  printf ' %q' "${command[@]}"
  printf '\n'
  "${command[@]}"
) 2>&1 | tee "${stdout_log}"
exit_code=${PIPESTATUS[0]}
set -e

end_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

"${REMOTE_REPO_DIR}/.venv/bin/python" tools/remote/write_run_summary.py \
  --run-dir "${REMOTE_VARIANT_ROOT}" \
  --exp-path "${exp_path}" \
  --variant "${VARIANT}" \
  --exit-code "${exit_code}" \
  --stdout-log "${stdout_log}" \
  --start-ts "${start_ts}" \
  --end-ts "${end_ts}" \
  -- \
  "${overrides[@]}"

echo "Remote run complete."
echo "  variant: ${VARIANT}"
echo "  exit code: ${exit_code}"
echo "  summary: ${REMOTE_VARIANT_ROOT}/summary.json"
exit "${exit_code}"
REMOTE
