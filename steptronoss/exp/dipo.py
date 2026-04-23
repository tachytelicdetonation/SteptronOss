from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

import torch
from configurize import Config, DataClass, Ref
from loguru import logger

from steptronoss.core.parallel_state import PM
from steptronoss.exp.base_exp import (
    BaseExp,
    DataConfig,
    GradientManagerConfig,
    MetricConfig,
    ProfilerConfig,
    TrainerConfig,
)
from steptronoss.exp.checkpointing import CheckpointConfig, LoadOptions, SaveOptions
from steptronoss.exp.lr_schedulers import SchedulerConfig
from steptronoss.exp.rl import ActorModelConfig, EnvTrajectory, FlowControllerConfig, RoleCheckpointConfig
from steptronoss.utils.dipo import BinaryRewardAdapter, GroupArgmaxRewardAdapter
from steptronoss.utils.metrics import Metric


class DiPOSample(EnvTrajectory):
    prompt_id: str = None
    old_logprobs: torch.Tensor | None = None
    binary_label: int | None = None
    ppl: float | None = None
    brr_reward: float = 0.0
    group_kind: str = "normal"
    advantages_raw: float | None = None
    advantages_brr: float | None = None
    input_ids: torch.LongTensor | None = None
    labels: torch.LongTensor | None = None


class PackedDiPOSamples(DataClass):
    input_ids: torch.Tensor = None
    labels: torch.Tensor = None
    cu_seqlens: torch.Tensor = None
    cu_valid_sizes: torch.Tensor = None
    max_seq_len: torch.Tensor = None
    trajectory: torch.Tensor = None
    is_gen_mask: torch.Tensor = None
    old_logprobs: torch.Tensor = None
    advantages_raw: torch.Tensor = None
    advantages_brr: torch.Tensor = None
    sample_has_rollout_logprobs: torch.Tensor = None
    samples: list[DiPOSample] = None

    @classmethod
    def from_samples(cls, samples: list[DiPOSample]) -> PackedDiPOSamples:
        from steptronoss.utils.general import pad_tensor, shift_left

        if not samples:
            raise ValueError("PackedDiPOSamples.from_samples() requires at least one sample.")

        packed_data = cls()
        labels, trajectories, label_is_gen_masks, old_logprobs = [], [], [], []
        sample_has_rollout_logprobs = []
        for sample in samples:
            idxes = torch.as_tensor(sample.trajectory, dtype=torch.long)
            sample_is_gen_mask = torch.as_tensor(sample.is_gen_mask, dtype=torch.bool)
            response_len = int(sample_is_gen_mask.sum().item())

            labels.append(shift_left(idxes))
            trajectories.append(idxes)
            label_is_gen_masks.append(shift_left(sample_is_gen_mask))

            if sample.old_logprobs is None:
                old_logprobs.append(torch.zeros(response_len, dtype=torch.float32))
            else:
                sample_old_logprobs = torch.as_tensor(sample.old_logprobs, dtype=torch.float32)
                if sample_old_logprobs.numel() != response_len:
                    raise ValueError(
                        "Each sample.old_logprobs must match the number of generated tokens. "
                        f"Expected {response_len}, got {sample_old_logprobs.numel()}."
                    )
                old_logprobs.append(sample_old_logprobs)
            sample_has_rollout_logprobs.append(bool(sample.has_rollout_logprobs))

        tp_size = PM.size_of("TP")
        cp_size = PM.size_of("CP")

        packed_labels = torch.cat(labels, 0)
        seq_lens = torch.tensor([len(sample.trajectory) for sample in samples], device=packed_labels.device, dtype=torch.int32)
        cu_seqlens = torch.cat([packed_labels.new_zeros((1,), dtype=torch.int32), torch.cumsum(seq_lens, 0)], 0)

        num_pad = cu_seqlens[-1] % (tp_size * cp_size * 2)
        if num_pad != 0:
            num_pad = tp_size * cp_size * 2 - num_pad

        packed_data.cu_valid_sizes = cu_seqlens.clone()
        cu_seqlens[-1] += num_pad
        packed_data.cu_seqlens = cu_seqlens
        packed_data.max_seq_len = packed_data.cu_seqlens.diff().max()

        def pad(tensor: torch.Tensor, *, dim: int = 0, value: int | float = 0):
            return pad_tensor(tensor, dim=dim, to=tensor.shape[dim] + num_pad, value=value)

        packed_data.trajectory = pad(torch.cat(trajectories)[None], dim=1)
        packed_data.input_ids = packed_data.trajectory
        packed_data.labels = pad(packed_labels[None], dim=1)
        packed_data.is_gen_mask = pad(torch.cat(label_is_gen_masks)[None], dim=1, value=False)
        packed_data.old_logprobs = torch.cat(old_logprobs)
        packed_data.sample_has_rollout_logprobs = torch.tensor(sample_has_rollout_logprobs, dtype=torch.bool)
        packed_data.samples = samples
        return packed_data


class DiPOCheckpointCfg(CheckpointConfig):
    actor = RoleCheckpointConfig


class DiPORewardAdapterConfig(Config):
    def build_adapter(self):
        raise NotImplementedError


class BinaryRewardAdapterConfig(DiPORewardAdapterConfig):
    positive_reward: float = 1.0
    """Reward treated as correct when adapting DiPO groups."""

    negative_reward: float = 0.0
    """Reward treated as incorrect when adapting DiPO groups."""

    reward_epsilon: float = 1e-6
    """Tolerance used when matching rewards to the configured endpoints."""

    strict: bool = True
    """Reject unsupported rewards instead of coercing them to the nearest endpoint."""

    def build_adapter(self):
        return BinaryRewardAdapter(
            positive_reward=self.positive_reward,
            negative_reward=self.negative_reward,
            reward_epsilon=self.reward_epsilon,
            strict=self.strict,
        )


class GroupArgmaxRewardAdapterConfig(DiPORewardAdapterConfig):
    positive_reward: float | None = None
    """Optional BRR positive endpoint; defaults to the group maximum reward."""

    negative_reward: float | None = None
    """Optional BRR negative endpoint; defaults to the group minimum reward."""

    reward_epsilon: float = 1e-6
    """Tolerance used when deciding which samples tie for the group maximum."""

    def build_adapter(self):
        return GroupArgmaxRewardAdapter(
            positive_reward=self.positive_reward,
            negative_reward=self.negative_reward,
            reward_epsilon=self.reward_epsilon,
        )


class DiPOFlowConfig(FlowControllerConfig):
    async_strategy: str = "on-policy"
    """DiPO v1 is locked to on-policy rollout scheduling."""

    prompt_per_iter: int = 16
    """Number of prompt-groups collected per training iteration."""

    def __init__(self):
        super().__init__()
        self.async_strategy = "on-policy"
        self.prompt_per_iter = 16

    def sanity_check(self):
        super().sanity_check()
        if self.async_strategy != "on-policy":
            raise ValueError("DiPOFlowConfig only supports async_strategy='on-policy'.")


class DiPOMetricConfig(MetricConfig):
    reward_mean = Metric().mean("time").mean("dp")
    """Mean raw reward over all generated samples."""

    reward_max = Metric().max("time").max("dp")
    """Max raw reward over all generated samples."""

    reward_min = Metric().min("time").min("dp")
    """Min raw reward over all generated samples."""

    reward_pass_rate = Metric().mean("time").mean("dp")
    """Fraction of samples marked correct by the DiPO reward adapter."""

    rollout_samples = Metric().mean("time")
    """Number of generated samples in the rollout batch."""

    rollout_avg_tokens = Metric().mean("time")
    """Average number of generated tokens per sample."""

    rollout_missing_logprob_fraction = Metric().mean("time")
    """Fraction of rollout samples missing generator-provided token logprobs."""

    unpacked_samples = Metric().mean("time")
    """Number of unpacked rollout samples before DiPO packing."""

    packed_samples = Metric().mean("time")
    """Number of packed DiPO samples after prompt-group-preserving packing."""

    dipo_tau = Metric().mean("time")
    """Current PSD threshold tau* when the threshold is available."""

    dipo_queue_size = Metric().mean("time")
    """Number of cached `(ppl, binary_label)` pairs used by PSD."""

    dipo_candidate_threshold_count = Metric().mean("time")
    """Number of candidate PSD thresholds that passed Wald-CI filtering."""

    dipo_psd_enabled_rate = Metric().mean("time")
    """Indicator rate for whether PSD produced a usable threshold this step."""

    dipo_group_hard_eis_count = Metric().mean("time").sum("world")
    """Count of all-error groups whose mean PPL falls below tau*."""

    dipo_group_easy_ers_count = Metric().mean("time").sum("world")
    """Count of all-correct groups whose mean PPL falls above tau*."""

    dipo_group_easy_eis_count = Metric().mean("time").sum("world")
    """Count of all-correct groups on the expected low-PPL side of tau*."""

    dipo_group_hard_ers_count = Metric().mean("time").sum("world")
    """Count of all-error groups on the expected high-PPL side of tau*."""

    dipo_group_normal_count = Metric().mean("time").sum("world")
    """Count of mixed or otherwise non-extreme groups."""

    dipo_brr_positive_reallocations = Metric().mean("time").sum("world")
    """Number of BRR positive reallocations applied to hard EiS groups."""

    dipo_brr_negative_reallocations = Metric().mean("time").sum("world")
    """Number of BRR negative reallocations applied to easy ErS groups."""

    dipo_loss = Metric().mean("time").mean("dp")
    """Total DiPO actor loss."""

    dipo_loss_raw = Metric().mean("time").mean("dp")
    """Raw DAPO loss built from the original reward stream."""

    dipo_loss_brr = Metric().mean("time").mean("dp")
    """BRR DAPO loss built from the reallocated reward stream."""

    dipo_alpha = Metric().mean("time")
    """Scalar alpha used to weight the BRR objective."""

    dipo_mean_ppl_correct = Metric().mean("time")
    """Mean response perplexity among adapter-labeled correct samples."""

    dipo_mean_ppl_error = Metric().mean("time")
    """Mean response perplexity among adapter-labeled error samples."""

    dipo_advantage_raw_abs_mean = Metric().mean("time").mean("dp")
    """Mean absolute token-level advantage for the raw reward objective."""

    dipo_advantage_brr_abs_mean = Metric().mean("time").mean("dp")
    """Mean absolute token-level advantage for the BRR objective."""

    dipo_clip_lower_fraction = Metric().mean("time").mean("dp")
    """Fraction of DiPO ratios clipped at the lower asymmetric bound."""

    dipo_clip_upper_fraction = Metric().mean("time").mean("dp")
    """Fraction of DiPO ratios clipped at the upper asymmetric bound."""

    actor_grad_norm = Metric().mean("time")
    """Gradient norm of the actor update."""


class DiPOTrainerConfig(TrainerConfig):
    flow_cfg: DiPOFlowConfig = DiPOFlowConfig
    """Flow controller config for DiPO rollout collection."""

    reward_adapter_cfg: DiPORewardAdapterConfig = BinaryRewardAdapterConfig
    """Adapter that derives DiPO binary labels and BRR endpoints per group."""

    micro_batch_size: int = 1
    """Micro batch size used by the packed actor model."""

    global_batch_size: int = Ref(".flow_cfg.prompt_per_iter")
    """Effective batch size used for scheduler bookkeeping."""

    global_seq_length: int
    """Max packed sequence length per DiPO actor forward/backward."""

    train_iters: int | None = None
    """Number of outer DiPO training iterations."""

    actor_epoch: int = 1
    """Number of actor optimization passes over the packed rollout batch."""

    fix_iters: int = 1
    """Number of packed actor chunks per iteration."""

    group_size: int = 8
    """Required number of sampled responses returned per prompt-group."""

    alpha: float = 1.0
    """Weight applied to the BRR DAPO objective."""

    clip_ratio_low: float = 0.2
    """Lower asymmetric clipping distance used by the DAPO ratio."""

    clip_ratio_high: float = 0.28
    """Upper asymmetric clipping distance used by the DAPO ratio."""

    queue_num_batches: int = 2
    """Number of recent rollout batches cached in the PSD PPL queue."""

    min_queue_size: int = 32
    """Minimum queue size before PSD attempts to solve for tau*."""

    confidence_z: float = 1.96
    """Wald confidence interval z-score used by PSD threshold selection."""

    group_advantage_eps: float = 1e-6
    """Minimum per-group std before group-relative advantages stay non-zero."""

    policy_actor_temperature: float = 1.0
    """Temperature applied when recomputing old-policy or current-policy logprobs."""

    offload_data: bool = False
    """Offload packed rollout batches to CPU between model passes."""

    offload_optimizer_state: bool = False
    """Offload actor optimizer state while running actor forwards."""

    dump_sample_keys: list[str] | None = None
    """Reserved for parity with other trainers; DiPO does not dump rollout samples by default."""

    def get_trainer_cls(self) -> type:
        from steptronoss.core.trainers.dipo_trainer import DiPOTrainer

        return DiPOTrainer

    def build_reward_adapter(self):
        return self.reward_adapter_cfg.build_adapter()

    def preprocess_generated(self, data: PackedDiPOSamples) -> PackedDiPOSamples:
        from steptronoss.utils import recur_to

        if data:
            data = recur_to(data, "cuda")
        return data

    def is_data_source(self):
        return PM.i_am("PP", 0) or PM.i_am("PP", -1)

    def sync_get_data(self, data_iterator):
        from steptronoss.core.parallel_state import get_vpp_rank, get_vpp_size
        from steptronoss.timers import timeit
        from steptronoss.utils.dist_utils import broadcast_tensors

        pp_sync_data = None
        if PM.i_am("PP", 0) or PM.i_am("PP", -1):
            data = next(data_iterator)
        else:
            data = dict()

        if self.global_data_keys:
            vpp_rank = get_vpp_rank()
            vpp_size = get_vpp_size()
            with timeit("broadcast-tensors-pp", log_level=2):
                if vpp_rank == 0:
                    pp_sync_data = [data.__class__] + [data.get(key) for key in self.global_data_keys]
                    pp_sync_data = broadcast_tensors(
                        pp_sync_data,
                        src_rank=PM.ranks_of("PP")[0],
                        group=PM.group_of("PP"),
                    )
                    if not hasattr(self, "_cached_pp_sync_data"):
                        self._cached_pp_sync_data = [[] for _ in range(vpp_size - 1)]
                    for _vp in range(vpp_size - 1):
                        self._cached_pp_sync_data[_vp].append(deepcopy(pp_sync_data))
                else:
                    pp_sync_data = self._cached_pp_sync_data[vpp_rank - 1].pop(0)
        if not data and pp_sync_data is not None:
            data_class = pp_sync_data.pop(0)
            data_items = dict(zip(self.global_data_keys, pp_sync_data))
            data = data_class(**data_items)
        return data

    def make_logs(self, iteration: int, metrics: dict[str, Any], tb_writer: Any = None) -> dict[str, Any]:
        logs = super().make_logs(iteration, metrics, tb_writer)
        if "reward_mean" in metrics:
            logs["reward_mean"] = f"{metrics['reward_mean']:.4f}"
        if "dipo_loss" in metrics:
            logs["dipo_loss"] = f"{metrics['dipo_loss']:.4e}"
        if "dipo_tau" in metrics:
            logs["dipo_tau"] = f"{metrics['dipo_tau']:.4f}"
        return logs

    def sanity_check(self):
        super().sanity_check()
        if self.flow_cfg.async_strategy != "on-policy":
            raise ValueError("DiPOTrainerConfig only supports on-policy rollout collection.")
        if self.group_size <= 1:
            raise ValueError("DiPOTrainerConfig.group_size must be greater than 1.")
        if self.global_seq_length <= 0:
            raise ValueError("DiPOTrainerConfig.global_seq_length must be positive.")
        if self.clip_ratio_low < 0 or self.clip_ratio_high < 0:
            raise ValueError("DiPO clipping distances must be non-negative.")
        if self.alpha < 0:
            raise ValueError("DiPO alpha must be non-negative.")
        if self.queue_num_batches < 1:
            raise ValueError("DiPO queue_num_batches must be at least 1.")
        if self.min_queue_size < 1:
            raise ValueError("DiPO min_queue_size must be at least 1.")
        if "wandb" in self.writer_backend and os.getenv("WANDB_API_KEY") is None:
            raise ValueError("writer_backend includes wandb, but WANDB_API_KEY is not set")


class DiPOExp(BaseExp):
    data_cfg: DataConfig
    tokenizer_cfg: Any
    actor_model_cfg: ActorModelConfig
    actor_grad_manager_cfg: GradientManagerConfig
    actor_scheduler_cfg: SchedulerConfig
    checkpoint_cfg: DiPOCheckpointCfg
    trainer_cfg: DiPOTrainerConfig
    metric_cfg: DiPOMetricConfig
    profiler_cfg: ProfilerConfig

    def train(self):
        self.update_from_args()
        self.sanity_check()

        trainer = self.trainer_cfg.get_trainer_cls()(self)
        trainer.train()
