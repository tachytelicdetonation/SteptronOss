# Remote GPU DiPO Workflow

This is the portable SSH + rsync loop for validating a cheap actor-only baseline against DiPO on a Linux GPU host without relying on `/oss`.

## When To Use It

Use this workflow when you want a fast remote smoke test before investing in a larger benchmark run.

- Default smoke-test model: `Qwen/Qwen3-1.7B-Base`
- Paper-aligned follow-up target: `Qwen/Qwen3-4B-Base`
- First credible hardware target: `2 GPUs`

Important:

- `playground/rlvr/qwen3_1p7b_rlvr_math_portable.py` is intentionally a `1.7B` portable smoke config.
- The remote scripts are reusable, but moving to `Qwen/Qwen3-4B-Base` requires the corresponding `4B` training config instead of swapping weights into the `1.7B` config blindly.

## Environment Variables

Required:

- `REMOTE_HOST`: remote Linux host reachable over SSH
- `REMOTE_USER`: SSH username
- `REMOTE_ROOT`: root directory on the remote host for repo syncs and run artifacts
- `REMOTE_PYTHON`: Python interpreter used to create the remote virtualenv
- `STEPTRON_RUN_NAME`: stable name for the baseline/DiPO pair

Supported and commonly used:

- `REMOTE_PORT`: SSH port, default `22`
- `STEPTRON_MEET_DIR`: shared rendezvous root on the remote host, default `${REMOTE_ROOT}/meet`
- `STEPTRON_MODEL_ID`: HF model id, default `Qwen/Qwen3-1.7B-Base`
- `STEPTRON_MODEL_DIR`: local remote path to mirrored model/tokenizer files; overrides `STEPTRON_MODEL_ID`

## Remote Host Prerequisites

Expected host shape:

- Linux
- NVIDIA GPUs with CUDA working
- At least `2` visible GPUs
- SSH access from your local machine

The bootstrap script tries to install:

- `git`
- `rsync`
- `redis-server`

If passwordless `sudo` is unavailable, bootstrap skips apt-based install and tells you to provision those packages manually.

## Bootstrap And Sync

From the repo root:

```bash
export REMOTE_HOST=your-host
export REMOTE_USER=your-user
export REMOTE_ROOT=/data/steptronoss-remote
export REMOTE_PYTHON=/usr/bin/python3
export STEPTRON_RUN_NAME=qwen3-1p7b-dipo-smoke
export STEPTRON_MODEL_ID=Qwen/Qwen3-1.7B-Base

tools/remote/bootstrap_host.sh
tools/remote/sync_repo.sh
```

`sync_repo.sh` uses `rsync --delete`, excludes `.git`, and writes local git provenance into:

```text
<remote repo>/.context/remote_sync_metadata.json
```

That metadata is what lets remote run summaries record git SHA and dirty state even though the remote copy is not a full git checkout.

## Launch Baseline And DiPO

Baseline:

```bash
tools/remote/run_exp.sh baseline
```

DiPO:

```bash
tools/remote/run_exp.sh dipo
```

Both commands run:

- experiment: `playground/rlvr/qwen3_1p7b_rlvr_math_portable.py`
- topology: trainer on GPU `0`, generator/vLLM on GPU `1`, CPU router
- same dataset: `playground/rlvr/data/portable_boxed_math_tiny.jsonl`
- same sampling policy: multi-sample boxed-answer math prompts
- same actor-only trainer stack: baseline sets `trainer_cfg.alpha=0.0`, DiPO sets `trainer_cfg.alpha=1.0`

Per-variant artifacts land under:

```text
${REMOTE_ROOT}/runs/${STEPTRON_RUN_NAME}/baseline/
${REMOTE_ROOT}/runs/${STEPTRON_RUN_NAME}/dipo/
```

Each variant writes:

- `stdout.log`
- `summary.json`
- `tensorboard/...`
- `checkpoints/`

## Result Summary Format

Each `summary.json` includes:

- git SHA
- dirty-state marker
- model id/path
- experiment path
- resolved CLI overrides
- start/end timestamps
- exit code
- artifact paths
- latest available DiPO metrics from TensorBoard when present

The current key metrics are:

- `reward_mean`
- `reward_pass_rate`
- `dipo_tau`
- `dipo_queue_size`
- `dipo_candidate_threshold_count`
- `dipo_group_hard_eis_count`
- `dipo_group_easy_ers_count`
- `dipo_brr_positive_reallocations`
- `dipo_brr_negative_reallocations`
- `dipo_loss`
- `dipo_loss_raw`
- `dipo_loss_brr`
- `dipo_alpha`

## Fetch Artifacts Back Locally

Default fetch target:

```text
.context/remote_dipo/${STEPTRON_RUN_NAME}/
```

Command:

```bash
tools/remote/fetch_artifacts.sh
```

Note:

- `fetch_artifacts.sh` copies the full run tree, including checkpoints, so it can be tens of GB even for a 1-iteration smoke test.
- If you only need quick inspection, pull `summary.json` and `stdout.log` first and fetch checkpoints later.

Optional explicit destination:

```bash
tools/remote/fetch_artifacts.sh .context/remote_dipo_results
```

## Compare Baseline vs DiPO

After fetching:

```bash
jq '.exit_code, .key_metrics' .context/remote_dipo/${STEPTRON_RUN_NAME}/baseline/summary.json
jq '.exit_code, .key_metrics' .context/remote_dipo/${STEPTRON_RUN_NAME}/dipo/summary.json
```

The first smoke-test comparison is not about leaderboard numbers. It is about confirming that:

- both runs finish
- rollout logprobs are present for grouped sampling
- DiPO thresholding executes after the queue fills
- BRR / PSD metrics are emitted
- checkpoint/resume metadata persists `DiPOState`

## What Counts As A Successful Validation

The run is successful enough to justify a larger follow-up when:

- baseline and DiPO both exit `0`
- both variants produce `summary.json`
- DiPO summary includes at least queue/threshold-related metrics once warmup is over
- fetched artifacts are sufficient to inspect logs, TensorBoard, and checkpoints locally

## Common Failure Cases

`Remote virtualenv missing`

- Run `tools/remote/sync_repo.sh` first.

`redis-server` missing on the remote host

- Install it manually if bootstrap could not use `sudo`.

`Connection refused` from the controller while vLLM starts

- Early retries are expected while vLLM loads weights and opens `/health`.

`summary.json` exists but DiPO metrics are empty

- Check that the DiPO variant actually used `trainer_cfg.alpha=1.0`.
- Check TensorBoard under the variant artifact directory.
- If the queue never fills, increase rollout budget rather than assuming the algorithm path is broken.

`RuntimeError: Could not infer dtype of NoneType` from grad metrics

- On the portable CPU master-param path, `grad_norm` can be `None`.
- Guard trainer logging and metric insertion on `grad_norm is not None` instead of assuming CUDA grad-norm reporting is always available.

`STEPTRON_MODEL_ID` points at a non-1.7B model

- The portable experiment in this first milestone is architecture-matched to `Qwen3-1.7B`.
- For `Qwen/Qwen3-4B-Base`, keep the same remote scripts and create or switch to a `4B` portable training config.

## Minimal Happy Path

```bash
export REMOTE_HOST=your-host
export REMOTE_USER=your-user
export REMOTE_ROOT=/data/steptronoss-remote
export REMOTE_PYTHON=/usr/bin/python3
export STEPTRON_RUN_NAME=qwen3-1p7b-dipo-smoke
export STEPTRON_MODEL_ID=Qwen/Qwen3-1.7B-Base

tools/remote/bootstrap_host.sh
tools/remote/sync_repo.sh
tools/remote/run_exp.sh baseline
tools/remote/run_exp.sh dipo
tools/remote/fetch_artifacts.sh
```
