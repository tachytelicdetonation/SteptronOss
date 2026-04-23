# DiPO Trainer

`DiPOTrainer` is a separate actor-only RL trainer. It does not reuse the PPO critic path or GAE.

## What It Does

- Collects `group_size` responses per prompt through the existing rollout controller.
- Adapts each prompt-group into DiPO binary labels through a reward adapter.
- Maintains a rolling PPL queue and solves for `tau*` with the paper's Wald-CI PSD rule.
- Builds two reward streams:
  - raw reward `R`
  - BRR reward `R_r`
- Optimizes `J_DAPO(R) + alpha * J_DAPO(R_r)` with asymmetric ratio clipping.

## Trainable Contract

DiPO still uses `TrainableItem.generate_for_train() -> list[EnvTrajectory]`.

The required behavior is:

- one trainable corresponds to one prompt
- it returns exactly `group_size` trajectories
- every returned trajectory belongs to the same prompt-group

`playground/rlvr/multi_sample_trainable.py` provides a reusable helper that issues a single `n=group_size` vLLM request.

## Reward Modes

Use `BinaryRewardAdapterConfig` when rewards are already pass/fail, for example math exact-match.

Use `GroupArgmaxRewardAdapterConfig` when the task emits scalar group rewards. It marks the max-reward sample(s) in each group as correct and uses configurable BRR endpoints.

## Main Config Knobs

- `trainer_cfg.group_size`: number of samples per prompt-group
- `trainer_cfg.alpha`: BRR loss weight
- `trainer_cfg.clip_ratio_low`
- `trainer_cfg.clip_ratio_high`
- `trainer_cfg.queue_num_batches`
- `trainer_cfg.min_queue_size`
- `trainer_cfg.reward_adapter_cfg`

DiPO v1 is intentionally `on-policy` only.

## Example Experiments

- `playground/rlvr/dipo/qwen3_1p5b_dipo_math.py`
- `playground/rlvr/dipo/qwen3_1p5b_dipo_tool_like.py`

The math example uses the binary adapter. The tool-like example keeps a scalar reward but adapts it through `GroupArgmaxRewardAdapterConfig`.
