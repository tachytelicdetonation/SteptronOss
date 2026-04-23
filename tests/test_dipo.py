from types import SimpleNamespace

import pytest
import torch

from playground.rlvr.dipo.qwen3_1p5b_dipo_math import Exp as MathDiPOExp
from playground.rlvr.dipo.qwen3_1p5b_dipo_tool_like import Exp as ToolLikeDiPOExp
from steptronoss.exp.dipo import (
    BinaryRewardAdapterConfig,
    DiPOFlowConfig,
    DiPOTrainerConfig,
    GroupArgmaxRewardAdapterConfig,
)
from steptronoss.utils.dipo import (
    BinaryRewardAdapter,
    DiPOState,
    GroupArgmaxRewardAdapter,
    apply_reward_reallocation,
    compute_group_reallocated_rewards,
    compute_group_relative_advantages,
    compute_perplexity,
    solve_psd_threshold,
    update_threshold,
)

pytestmark = pytest.mark.cpu


def test_compute_perplexity_uses_mean_negative_logprob():
    perplexity = compute_perplexity([-0.69314718056, -0.69314718056])
    assert perplexity == pytest.approx(2.0, rel=1e-5)


def test_dipo_state_round_trip_preserves_queue_and_threshold():
    state = DiPOState(recent_batches=[[(1.0, 1), (2.0, 0)]], threshold=1.5, summary_counters={"groups": 3})
    restored = DiPOState.from_state_dict(state.state_dict())
    assert restored.recent_batches == [[(1.0, 1), (2.0, 0)]]
    assert restored.threshold == pytest.approx(1.5)
    assert restored.summary_counters == {"groups": 3}


def test_update_threshold_finds_separator_between_correct_and_error_clusters():
    state = DiPOState()
    stats = update_threshold(
        state,
        [
            (1.10, 1),
            (1.20, 1),
            (1.30, 1),
            (3.10, 0),
            (3.20, 0),
            (3.30, 0),
        ],
        queue_num_batches=2,
        min_queue_size=4,
        confidence_z=1.96,
    )

    assert stats["candidate_count"] >= 1
    assert state.threshold is not None
    assert 1.30 < state.threshold < 3.10


def test_solve_psd_threshold_returns_none_when_wald_filter_fails():
    stats = solve_psd_threshold(
        [
            (1.0, 1),
            (1.1, 0),
            (2.0, 1),
            (2.1, 0),
        ],
        confidence_z=1.96,
    )
    assert stats["candidate_count"] == 0
    assert stats["threshold"] is None


def test_binary_reward_adapter_rejects_unsupported_rewards_in_strict_mode():
    adapter = BinaryRewardAdapter(positive_reward=1.0, negative_reward=0.0, strict=True)
    with pytest.raises(ValueError):
        adapter.adapt_group(torch.tensor([1.0, 0.5, 0.0]))


def test_binary_reward_adapter_accepts_custom_endpoints():
    adapter = BinaryRewardAdapter(positive_reward=4.0, negative_reward=-3.0, strict=True)
    adapted = adapter.adapt_group(torch.tensor([4.0, -3.0, 4.0]))
    assert adapted.binary_labels.tolist() == [1, 0, 1]
    assert adapted.positive_reward == pytest.approx(4.0)
    assert adapted.negative_reward == pytest.approx(-3.0)


def test_group_argmax_adapter_maps_max_reward_samples_to_correct():
    adapter = GroupArgmaxRewardAdapter()
    adapted = adapter.adapt_group(torch.tensor([0.2, 0.8, 0.8, -0.1]))
    assert adapted.binary_labels.tolist() == [0, 1, 1, 0]
    assert adapted.positive_reward == pytest.approx(0.8)
    assert adapted.negative_reward == pytest.approx(-0.1)


def test_group_argmax_adapter_marks_all_equal_rewards_as_correct():
    adapter = GroupArgmaxRewardAdapter()
    adapted = adapter.adapt_group(torch.tensor([2.0, 2.0, 2.0]))
    assert adapted.binary_labels.tolist() == [1, 1, 1]


def test_compute_group_relative_advantages_zeroes_uniform_groups():
    advantages = compute_group_relative_advantages(torch.tensor([1.0, 1.0, 1.0]))
    assert advantages.tolist() == [0.0, 0.0, 0.0]


def test_compute_group_reallocated_rewards_only_activates_target_quadrants():
    hard_rewards, hard_kind = compute_group_reallocated_rewards(
        raw_rewards=torch.tensor([0.0, 0.0, 0.0]),
        binary_labels=torch.tensor([0, 0, 0]),
        perplexities=torch.tensor([1.10, 1.20, 1.40]),
        threshold=2.0,
        positive_reward=1.0,
        negative_reward=0.0,
        inactive_mode="zeros",
    )
    easy_rewards, easy_kind = compute_group_reallocated_rewards(
        raw_rewards=torch.tensor([1.0, 1.0, 1.0]),
        binary_labels=torch.tensor([1, 1, 1]),
        perplexities=torch.tensor([2.70, 2.80, 3.00]),
        threshold=2.0,
        positive_reward=1.0,
        negative_reward=0.0,
        inactive_mode="zeros",
    )
    normal_rewards, normal_kind = compute_group_reallocated_rewards(
        raw_rewards=torch.tensor([0.0, 1.0]),
        binary_labels=torch.tensor([0, 1]),
        perplexities=torch.tensor([1.40, 2.90]),
        threshold=2.0,
        positive_reward=1.0,
        negative_reward=0.0,
        inactive_mode="zeros",
    )

    assert hard_rewards.tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert easy_rewards.tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert normal_rewards.tolist() == pytest.approx([0.0, 0.0])
    assert hard_kind == "hard_eis"
    assert easy_kind == "easy_ers"
    assert normal_kind == "normal"


def test_compute_group_reallocated_rewards_uses_first_max_ppl_on_ties():
    rewards, kind = compute_group_reallocated_rewards(
        raw_rewards=torch.tensor([0.0, 0.0, 0.0]),
        binary_labels=torch.tensor([0, 0, 0]),
        perplexities=torch.tensor([1.5, 1.5, 1.4]),
        threshold=2.0,
        positive_reward=1.0,
        negative_reward=0.0,
        inactive_mode="zeros",
    )
    assert rewards.tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert kind == "hard_eis"


def test_apply_reward_reallocation_only_changes_extreme_groups_in_target_quadrants():
    samples = [
        SimpleNamespace(prompt_id="hard", raw_reward=0.0, perplexity=1.10),
        SimpleNamespace(prompt_id="hard", raw_reward=0.0, perplexity=1.20),
        SimpleNamespace(prompt_id="hard", raw_reward=0.0, perplexity=1.40),
        SimpleNamespace(prompt_id="easy", raw_reward=1.0, perplexity=2.70),
        SimpleNamespace(prompt_id="easy", raw_reward=1.0, perplexity=2.80),
        SimpleNamespace(prompt_id="easy", raw_reward=1.0, perplexity=3.00),
        SimpleNamespace(prompt_id="normal", raw_reward=0.0, perplexity=1.40),
        SimpleNamespace(prompt_id="normal", raw_reward=1.0, perplexity=2.90),
    ]

    stats = apply_reward_reallocation(
        samples,
        threshold=2.0,
        reward_mix_alpha=1.0,
        positive_reward=1.0,
        negative_reward=0.0,
        reward_epsilon=1e-6,
    )

    hard_rewards = [sample.train_reward for sample in samples if sample.prompt_id == "hard"]
    easy_rewards = [sample.train_reward for sample in samples if sample.prompt_id == "easy"]
    normal_rewards = [sample.train_reward for sample in samples if sample.prompt_id == "normal"]

    assert hard_rewards == [0.0, 0.0, 1.0]
    assert easy_rewards == [1.0, 1.0, 0.0]
    assert normal_rewards == [0.0, 1.0]

    assert stats["hard_groups_reallocated"] == 1
    assert stats["easy_groups_reallocated"] == 1
    assert stats["samples_reallocated"] == 2


def test_dipo_flow_config_rejects_non_on_policy():
    cfg = DiPOFlowConfig()
    cfg.async_strategy = "one-step-off"
    with pytest.raises(ValueError):
        cfg.sanity_check()


def test_dipo_trainer_config_builds_binary_adapter_by_default():
    cfg = DiPOTrainerConfig()
    adapter = cfg.build_reward_adapter()
    assert isinstance(adapter, BinaryRewardAdapter)


def test_adapter_config_builders_construct_expected_adapters():
    binary_cfg = BinaryRewardAdapterConfig()
    argmax_cfg = GroupArgmaxRewardAdapterConfig()
    assert isinstance(binary_cfg.build_adapter(), BinaryRewardAdapter)
    assert isinstance(argmax_cfg.build_adapter(), GroupArgmaxRewardAdapter)


def test_example_experiments_bind_expected_reward_adapters():
    math_exp = MathDiPOExp()
    tool_exp = ToolLikeDiPOExp()

    assert isinstance(math_exp.trainer_cfg.reward_adapter_cfg, BinaryRewardAdapterConfig)
    assert isinstance(tool_exp.trainer_cfg.reward_adapter_cfg, GroupArgmaxRewardAdapterConfig)
    assert math_exp.trainer_cfg.group_size == 8
    assert tool_exp.trainer_cfg.group_size == 8
