#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve a Hugging Face model id to a local snapshot path.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--cache-root", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_download(
        repo_id=args.model_id,
        cache_dir=str(cache_root),
    )
    print(snapshot_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
