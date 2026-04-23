from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

DiPOGroupKind = str


@dataclass
class DiPOState:
    recent_batches: list[list[tuple[float, int]]] = field(default_factory=list)
    threshold: float | None = None
    summary_counters: dict[str, int] = field(default_factory=dict)

    @property
    def tau_star(self) -> float | None:
        return self.threshold

    def state_dict(self) -> dict[str, Any]:
        return {
            "recent_batches": [[(float(ppl), int(label)) for ppl, label in batch] for batch in self.recent_batches],
            "threshold": self.threshold,
            "summary_counters": {str(key): int(value) for key, value in self.summary_counters.items()},
        }

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any] | None) -> DiPOState:
        if not state_dict:
            return cls()
        recent_batches = []
        for batch in state_dict.get("recent_batches", []):
            recent_batches.append([(float(ppl), int(label)) for ppl, label in batch])
        threshold = state_dict.get("threshold")
        summary_counters = {str(key): int(value) for key, value in state_dict.get("summary_counters", {}).items()}
        return cls(
            recent_batches=recent_batches,
            threshold=None if threshold is None else float(threshold),
            summary_counters=summary_counters,
        )


@dataclass
class DiPORewardGroup:
    binary_labels: torch.Tensor
    positive_reward: float
    negative_reward: float


class DiPORewardAdapter(Protocol):
    def adapt_group(self, raw_rewards: torch.Tensor) -> DiPORewardGroup:
        pass


class BinaryRewardAdapter:
    def __init__(
        self,
        *,
        positive_reward: float = 1.0,
        negative_reward: float = 0.0,
        reward_epsilon: float = 1e-6,
        strict: bool = True,
    ) -> None:
        self.positive_reward = float(positive_reward)
        self.negative_reward = float(negative_reward)
        self.reward_epsilon = float(reward_epsilon)
        self.strict = bool(strict)

    def adapt_group(self, raw_rewards: torch.Tensor) -> DiPORewardGroup:
        rewards = _as_float_tensor(raw_rewards)
        positive_mask = (rewards - self.positive_reward).abs() <= self.reward_epsilon
        negative_mask = (rewards - self.negative_reward).abs() <= self.reward_epsilon
        if self.strict and not bool((positive_mask | negative_mask).all()):
            unsupported = rewards[~(positive_mask | negative_mask)].tolist()
            raise ValueError(
                "BinaryRewardAdapter received rewards outside the configured endpoints: "
                f"{unsupported}. Expected {self.negative_reward} or {self.positive_reward}."
            )

        midpoint = (self.positive_reward + self.negative_reward) / 2.0
        binary_labels = torch.where(
            positive_mask,
            torch.ones_like(rewards, dtype=torch.long),
            torch.where(
                negative_mask,
                torch.zeros_like(rewards, dtype=torch.long),
                (rewards >= midpoint).to(dtype=torch.long),
            ),
        )
        return DiPORewardGroup(
            binary_labels=binary_labels,
            positive_reward=self.positive_reward,
            negative_reward=self.negative_reward,
        )


class GroupArgmaxRewardAdapter:
    def __init__(
        self,
        *,
        positive_reward: float | None = None,
        negative_reward: float | None = None,
        reward_epsilon: float = 1e-6,
    ) -> None:
        self.positive_reward = None if positive_reward is None else float(positive_reward)
        self.negative_reward = None if negative_reward is None else float(negative_reward)
        self.reward_epsilon = float(reward_epsilon)

    def adapt_group(self, raw_rewards: torch.Tensor) -> DiPORewardGroup:
        rewards = _as_float_tensor(raw_rewards)
        if rewards.numel() == 0:
            return DiPORewardGroup(
                binary_labels=torch.zeros_like(rewards, dtype=torch.long),
                positive_reward=1.0,
                negative_reward=0.0,
            )

        max_reward = rewards.max()
        binary_labels = ((max_reward - rewards).abs() <= self.reward_epsilon).to(dtype=torch.long)
        positive_reward = self.positive_reward
        negative_reward = self.negative_reward
        if positive_reward is None:
            positive_reward = float(max_reward.item())
        if negative_reward is None:
            negative_reward = float(rewards.min().item())
        return DiPORewardGroup(
            binary_labels=binary_labels,
            positive_reward=positive_reward,
            negative_reward=negative_reward,
        )


def compute_perplexity(logprobs: torch.Tensor | list[float] | tuple[float, ...] | None) -> float | None:
    if logprobs is None:
        return None
    tensor = torch.as_tensor(logprobs, dtype=torch.float32)
    if tensor.numel() == 0:
        return None
    mean_neg_logprob = float((-tensor).mean().item())
    if not math.isfinite(mean_neg_logprob):
        return None
    return float(math.exp(mean_neg_logprob))


def compute_group_relative_advantages(
    rewards: torch.Tensor | list[float] | tuple[float, ...],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    reward_tensor = _as_float_tensor(rewards)
    if reward_tensor.numel() == 0:
        return reward_tensor
    if reward_tensor.numel() == 1:
        return torch.zeros_like(reward_tensor)
    std = reward_tensor.std(unbiased=False)
    if not torch.isfinite(std) or float(std.item()) <= eps:
        return torch.zeros_like(reward_tensor)
    return (reward_tensor - reward_tensor.mean()) / std


def solve_psd_threshold(
    queue_entries: list[tuple[float, int]],
    *,
    confidence_z: float = 1.96,
) -> dict[str, float | int | None]:
    stats: dict[str, float | int | None] = {
        "queue_size": len(queue_entries),
        "candidate_count": 0,
        "threshold": None,
    }
    if len(queue_entries) < 2:
        return stats

    perplexities = torch.tensor([entry[0] for entry in queue_entries], dtype=torch.float64)
    labels = torch.tensor([entry[1] for entry in queue_entries], dtype=torch.float64)
    unique_ppls = torch.unique(perplexities, sorted=True)
    if unique_ppls.numel() < 2:
        return stats

    thresholds = ((unique_ppls[:-1] + unique_ppls[1:]) / 2).tolist()
    best_threshold = None
    best_error = None
    candidate_count = 0

    for threshold in thresholds:
        lower_mask = perplexities < threshold
        upper_mask = perplexities > threshold
        if not bool(lower_mask.any()) or not bool(upper_mask.any()):
            continue

        lower_stats = _region_stats(labels[lower_mask], confidence_z)
        upper_stats = _region_stats(labels[upper_mask], confidence_z)

        delta_eis = lower_stats["correct_low"] - lower_stats["error_high"]
        delta_ers = upper_stats["error_low"] - upper_stats["correct_high"]
        if delta_eis <= 0 or delta_ers <= 0:
            continue

        candidate_count += 1
        prediction = (perplexities < threshold).to(dtype=torch.float64)
        classification_error = float((labels - prediction).abs().mean().item())
        if best_error is None or classification_error < best_error:
            best_error = classification_error
            best_threshold = float(threshold)

    stats["candidate_count"] = candidate_count
    stats["threshold"] = best_threshold
    return stats


def update_threshold(
    state: DiPOState,
    batch_entries: list[tuple[float, int]],
    *,
    queue_num_batches: int,
    min_queue_size: int,
    confidence_z: float,
) -> dict[str, float | int | None]:
    if batch_entries:
        state.recent_batches.append([(float(ppl), int(label)) for ppl, label in batch_entries])
        if len(state.recent_batches) > queue_num_batches:
            state.recent_batches = state.recent_batches[-queue_num_batches:]

    queue_entries = [entry for batch in state.recent_batches for entry in batch]
    stats: dict[str, float | int | None] = {
        "queue_size": len(queue_entries),
        "candidate_count": 0,
        "threshold": None,
    }
    if len(queue_entries) < min_queue_size:
        state.threshold = None
        return stats

    stats = solve_psd_threshold(queue_entries, confidence_z=confidence_z)
    state.threshold = None if stats["threshold"] is None else float(stats["threshold"])
    return stats


def compute_group_reallocated_rewards(
    *,
    raw_rewards: torch.Tensor | list[float] | tuple[float, ...],
    binary_labels: torch.Tensor | list[int] | tuple[int, ...],
    perplexities: torch.Tensor | list[float] | tuple[float, ...] | None,
    threshold: float | None,
    positive_reward: float,
    negative_reward: float,
    inactive_mode: str = "zeros",
) -> tuple[torch.Tensor, DiPOGroupKind]:
    rewards = _as_float_tensor(raw_rewards)
    labels = torch.as_tensor(binary_labels, dtype=torch.long)
    group_kind: DiPOGroupKind = "normal"
    if inactive_mode == "zeros":
        reallocated = torch.zeros_like(rewards)
    elif inactive_mode == "raw":
        reallocated = rewards.clone()
    else:
        raise ValueError(f"Unsupported inactive_mode: {inactive_mode}")

    if threshold is None or perplexities is None:
        return reallocated, group_kind

    ppl = _as_float_tensor(perplexities)
    if ppl.numel() != rewards.numel() or labels.numel() != rewards.numel():
        raise ValueError("Rewards, binary labels, and perplexities must have the same group length.")
    if ppl.numel() == 0 or not bool(torch.isfinite(ppl).all()):
        return reallocated, group_kind

    mean_ppl = float(ppl.mean().item())
    max_ppl_index = int(torch.argmax(ppl).item())

    if bool((labels == 0).all()):
        if mean_ppl < threshold:
            group_kind = "hard_eis"
            reallocated = rewards.clone()
            reallocated[max_ppl_index] = float(positive_reward)
        else:
            group_kind = "hard_ers"
    elif bool((labels == 1).all()):
        if mean_ppl > threshold:
            group_kind = "easy_ers"
            reallocated = rewards.clone()
            reallocated[max_ppl_index] = float(negative_reward)
        else:
            group_kind = "easy_eis"

    return reallocated, group_kind


def apply_reward_reallocation(
    samples: list[Any],
    *,
    threshold: float | None,
    reward_mix_alpha: float,
    positive_reward: float,
    negative_reward: float,
    reward_epsilon: float,
) -> dict[str, float | int | None]:
    groups = defaultdict(list)
    for sample in samples:
        sample.dipo_reallocated_reward = float(sample.raw_reward)
        sample.train_reward = float(sample.raw_reward)
        groups[getattr(sample, "prompt_id", None)].append(sample)

    stats: dict[str, float | int | None] = {
        "groups_total": len(groups),
        "hard_groups_reallocated": 0,
        "easy_groups_reallocated": 0,
        "samples_reallocated": 0,
    }

    if threshold is None:
        return stats

    reward_adapter = BinaryRewardAdapter(
        positive_reward=positive_reward,
        negative_reward=negative_reward,
        reward_epsilon=reward_epsilon,
        strict=True,
    )

    for grouped_samples in groups.values():
        if not grouped_samples:
            continue

        perplexities = [getattr(sample, "perplexity", None) for sample in grouped_samples]
        if any(ppl is None for ppl in perplexities):
            continue

        raw_rewards = torch.tensor([float(sample.raw_reward) for sample in grouped_samples], dtype=torch.float32)
        try:
            reward_group = reward_adapter.adapt_group(raw_rewards)
        except ValueError:
            continue

        reallocated_rewards, group_kind = compute_group_reallocated_rewards(
            raw_rewards=raw_rewards,
            binary_labels=reward_group.binary_labels,
            perplexities=perplexities,
            threshold=threshold,
            positive_reward=reward_group.positive_reward,
            negative_reward=reward_group.negative_reward,
            inactive_mode="raw",
        )

        if group_kind == "hard_eis":
            stats["hard_groups_reallocated"] += 1
            stats["samples_reallocated"] += 1
        elif group_kind == "easy_ers":
            stats["easy_groups_reallocated"] += 1
            stats["samples_reallocated"] += 1

        for sample, reward in zip(grouped_samples, reallocated_rewards.tolist()):
            sample.dipo_reallocated_reward = float(reward)
            sample.train_reward = float(sample.raw_reward + reward_mix_alpha * (reward - float(sample.raw_reward)))

    return stats


def _as_float_tensor(values: torch.Tensor | list[float] | tuple[float, ...]) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


def _region_stats(labels: torch.Tensor, confidence_z: float) -> dict[str, float]:
    correct_prob = float(labels.mean().item())
    error_prob = 1.0 - correct_prob
    correct_low, correct_high = _wald_interval(correct_prob, labels.numel(), confidence_z)
    error_low, error_high = _wald_interval(error_prob, labels.numel(), confidence_z)
    return {
        "correct_low": correct_low,
        "correct_high": correct_high,
        "error_low": error_low,
        "error_high": error_high,
    }


def _wald_interval(probability: float, count: int, confidence_z: float) -> tuple[float, float]:
    if count <= 0:
        return 0.0, 0.0
    std_error = math.sqrt(max(probability * (1.0 - probability), 0.0) / count)
    margin = confidence_z * std_error
    return max(0.0, probability - margin), min(1.0, probability + margin)
