#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from steptronoss.utils.dev_utils import TBRecord

SUMMARY_METRICS = (
    "reward_mean",
    "reward_pass_rate",
    "dipo_tau",
    "dipo_queue_size",
    "dipo_candidate_threshold_count",
    "dipo_psd_enabled_rate",
    "dipo_group_hard_eis_count",
    "dipo_group_easy_ers_count",
    "dipo_group_easy_eis_count",
    "dipo_group_hard_ers_count",
    "dipo_group_normal_count",
    "dipo_brr_positive_reallocations",
    "dipo_brr_negative_reallocations",
    "dipo_loss",
    "dipo_loss_raw",
    "dipo_loss_brr",
    "dipo_alpha",
    "dipo_threshold",
    "dipo_candidate_count",
    "dipo_reallocated_samples",
    "dipo_reallocated_groups/hard_in_exploitation",
    "dipo_reallocated_groups/easy_in_exploration",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a portable remote-run summary JSON.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--exp-path", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--exit-code", required=True, type=int)
    parser.add_argument("--stdout-log", required=True)
    parser.add_argument("--start-ts", required=True)
    parser.add_argument("--end-ts", required=True)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    return parser.parse_args()


def parse_overrides(raw_overrides: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for raw in raw_overrides:
        if raw == "--" or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        try:
            parsed[key] = ast.literal_eval(value)
        except Exception:
            parsed[key] = value
    return parsed


def repo_root_from_this_file() -> Path:
    return Path(__file__).resolve().parents[2]


def load_exp(repo_root: Path, exp_path: str, overrides: dict[str, Any]):
    exp_abs_path = (repo_root / exp_path).resolve()
    module_name = f"_remote_summary_{exp_abs_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, exp_abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load experiment module from {exp_abs_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    spec.loader.exec_module(module)
    exp = getattr(module, "Exp")()
    exp.merge(overrides, exists_only=True)
    return exp, exp_abs_path


def load_git_metadata(repo_root: Path) -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--short"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {
            "git_sha": sha,
            "git_dirty": dirty,
        }
    except Exception:
        metadata_path = repo_root / ".context" / "remote_sync_metadata.json"
        if metadata_path.exists():
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        return {}


def collect_tensorboard_metrics(log_path: Path) -> dict[str, dict[str, float | int]]:
    if not log_path.exists():
        return {}
    try:
        record = TBRecord(path=str(log_path))
    except Exception:
        return {}

    metrics = {}
    for key in SUMMARY_METRICS:
        if key not in record:
            continue
        events = record[key]
        if not events:
            continue
        last_event = events[-1]
        metrics[key] = {
            "step": int(last_event.step),
            "value": float(last_event.value),
        }
    return metrics


def main() -> int:
    args = parse_args()
    repo_root = repo_root_from_this_file()
    overrides = parse_overrides(args.overrides)
    exp, exp_abs_path = load_exp(repo_root, args.exp_path, overrides)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(exp.log_path)
    checkpoint_path = Path(exp.checkpoint_cfg.save_path)
    latest_ckpt_path = checkpoint_path / "latest_ckpt"

    summary = {
        "variant": args.variant,
        "experiment_path": str(exp_abs_path),
        "run_name": os.environ.get("STEPTRON_RUN_NAME", ""),
        "timestamps": {
            "start_utc": args.start_ts,
            "end_utc": args.end_ts,
        },
        "exit_code": args.exit_code,
        "git": load_git_metadata(repo_root),
        "model": {
            "env_model_id": os.environ.get("STEPTRON_MODEL_ID"),
            "env_model_dir": os.environ.get("STEPTRON_MODEL_DIR"),
            "model_config_path": getattr(exp.actor_model_cfg.vllm_cfg, "model_config_path", None),
            "tokenizer_path": getattr(exp.tokenizer_cfg, "tokenizer_path", None),
        },
        "resolved_cli_overrides": overrides,
        "artifact_paths": {
            "run_dir": str(run_dir),
            "stdout_log": args.stdout_log,
            "tensorboard_dir": str(log_path),
            "checkpoint_dir": str(checkpoint_path),
            "latest_checkpoint_marker": str(latest_ckpt_path) if latest_ckpt_path.exists() else None,
        },
        "key_metrics": collect_tensorboard_metrics(log_path),
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
