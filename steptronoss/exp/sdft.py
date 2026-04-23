from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal

import torch
from configurize import Config, Ref

from steptronoss.exp.base_exp import (
    BaseExp,
    DataConfig,
    GradientManagerConfig,
    Megatron3DParallelModelConfig,
    MetricConfig,
    ProfilerConfig,
    TrainerConfig,
)
from steptronoss.exp.checkpointing import CheckpointConfig
from steptronoss.exp.lr_schedulers import SchedulerConfig
from steptronoss.utils import Metric

if TYPE_CHECKING:
    from steptronoss.data.datasets.base_language_dataset import Dataset


class SDFTDatasetsConfig(Config):
    def build_datasets(self) -> dict[str, tuple[Dataset, float]]:
        """Build datasets and their sampling weights."""
        pass


class SDFTDataConfig(DataConfig):
    dataset_cfg: SDFTDatasetsConfig = SDFTDatasetsConfig
    """Dataset builder used for self-distillation training."""

    dataset_sampling: Literal["sequential", "random"] | list[Literal["sequential", "random"]] = "random"
    """In-domain sampling strategy used before DP sharding."""

    tokenizer_path: str | None = Ref(".dataset_cfg.tokenizer_path", None)
    """Optional tokenizer path used to recover stop tokens for rollout."""

    def build_dataloader(self, dp_rank=0, dp_size=1):
        from steptronoss.data.dataloader import MixedSampleDataloader
        from steptronoss.data.nextable import DPMux, async_accelearte_slowfast

        datasets = self.dataset_cfg.build_datasets()
        dataloader = MixedSampleDataloader(
            datasets=[dataset for dataset, _epoch in datasets.values()],
            epochs=[epoch for _dataset, epoch in datasets.values()],
            dataset_sampling=self.dataset_sampling,
        )
        dataloader = DPMux(dataloader, dp_size=dp_size, dp_rank=dp_rank)
        dataloader = async_accelearte_slowfast(dataloader, num_workers=16)
        return dataloader

    def preprocess(self, batch: dict):
        return {
            "student_prompt_ids": torch.as_tensor(batch["student_prompt_tokens"], dtype=torch.long, device="cuda")[
                None
            ],
            "teacher_prompt_ids": torch.as_tensor(batch["teacher_prompt_tokens"], dtype=torch.long, device="cuda")[
                None
            ],
            "target_completion_tokens": int(batch["target_completion_tokens"]),
            "data_path": batch.get("data_path", ""),
        }

    def build_tokenizer(self):
        if not self.tokenizer_path:
            raise ValueError("SDFTDataConfig.tokenizer_path must be set to load rollout stop tokens.")

        from steptronoss.tokenizer.hf_compat_tokenizer import load_hf_tokenizer

        return load_hf_tokenizer(self.tokenizer_path, trust_remote_code=True)


class SDFTMetricConfig(MetricConfig):
    def __init__(self):
        super().__init__()

        self.sdft_loss = Metric().mean("time").mean("dp")
        self.teacher_kl = Metric().mean("time").mean("dp")
        self.rollout_tokens = Metric().mean("time").mean("dp")

        self.grad_norm = Metric().mean("time")
        self.grad_zeros = Metric().mean("time")


class SDFTTrainerConfig(TrainerConfig):
    micro_batch_size: int = 1
    """Number of prompts processed per micro-step. Only `1` is supported today."""

    global_batch_size: int = 1
    """Number of prompts contributing to one optimizer step across DP."""

    global_seq_length: int = 2048
    """Scheduler token unit proxy: prompt plus rollout budget upper bound."""

    train_iters: int | None = None
    """Optional explicit training-iteration cap."""

    offload_optimizer_state: bool = False
    """Enable optimizer-state CPU offload during forward passes."""

    empty_unused_memory_level: int = 0
    """`0`, `1`, `2` match the existing trainer cache-release policy."""

    log_detailed_grad_norms: bool = False
    """Whether to retain per-layer grad-norm detail."""

    log_num_zeros_in_grad: bool = True
    """Whether to track gradient sparsity stats."""

    log_interval: int = 1
    """Log every N outer training iterations."""

    writer_backend: list[str] = ["tensorboard"]
    """Logging backends used by the experiment writer."""

    rollout_temperature: float = 1.0
    """Sampling temperature used for on-policy student rollouts."""

    rollout_top_p: float = 1.0
    """Top-p nucleus cutoff used for on-policy student rollouts."""

    rollout_top_k: int = -1
    """Top-k cutoff used for on-policy student rollouts. `-1` disables it."""

    max_completion_tokens: int | None = None
    """Rollout generation budget. When unset, fall back to the demo-derived target length."""

    max_prompt_tokens: int | None = None
    """Optional left-truncation budget applied to both student and teacher prompts before rollout/loss."""

    stop_on_eos: bool = True
    """Stop rollout when the tokenizer EOS token is generated."""

    kl_mode: Literal["forward", "reverse"] = "forward"
    """Teacher-student divergence. The reference repo defaults to forward KL."""

    num_loss_tokens_to_skip: int = 3
    """Heuristic prefix mask used by the released SDFT code to suppress context-copy artifacts."""

    teacher_mixup_alpha: float = 0.01
    """EMA mixup weight: `teacher = (1-alpha) * teacher + alpha * student`."""

    teacher_sync_steps: int = 1
    """How often to refresh the EMA teacher after optimizer updates."""

    teacher_checkpoint_subdir: str = "teacher_ema"
    """Checkpoint subdirectory used to persist the EMA teacher state."""

    def get_trainer_cls(self):
        from steptronoss.core.trainers.sdft_trainer import SelfDistillationTrainer

        return SelfDistillationTrainer

    def make_logs(self, iteration, metrics, tb_writer=None):
        logs = super().make_logs(iteration, metrics, tb_writer)
        if "sdft_loss" in metrics:
            logs["sdft_loss"] = f"{metrics['sdft_loss']:.6E}"
        if "teacher_kl" in metrics:
            logs["teacher_kl"] = f"{metrics['teacher_kl']:.6E}"
        if "rollout_tokens" in metrics:
            logs["rollout_tokens"] = f"{metrics['rollout_tokens']:.1f}"
        return logs

    def sanity_check(self):
        super().sanity_check()
        assert self.global_batch_size > 0
        assert self.micro_batch_size == 1, "SDFT currently supports only micro_batch_size=1."
        assert self.global_batch_size % self.micro_batch_size == 0
        if self.max_completion_tokens is not None:
            assert self.max_completion_tokens > 0
        if self.max_prompt_tokens is not None:
            assert self.max_prompt_tokens > 0
        assert self.num_loss_tokens_to_skip >= 0
        assert self.teacher_sync_steps > 0
        assert 0.0 < self.teacher_mixup_alpha <= 1.0


class SDFTExp(BaseExp):
    trainer_cfg: SDFTTrainerConfig
    model_cfg: Megatron3DParallelModelConfig
    optimizer_cfg: GradientManagerConfig
    scheduler_cfg: SchedulerConfig
    data_cfg: SDFTDataConfig
    checkpoint_cfg: CheckpointConfig

    metric_cfg: SDFTMetricConfig
    profiler_cfg: ProfilerConfig

    def sanity_check(self):
        super().sanity_check()
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        model_parallel_size = (
            self.model_cfg.parallel_cfg.pipeline_model_parallel_size
            * self.model_cfg.parallel_cfg.tensor_model_parallel_size
            * self.model_cfg.parallel_cfg.expert_model_parallel_size
        )
        assert world_size >= model_parallel_size
        assert world_size % model_parallel_size == 0
