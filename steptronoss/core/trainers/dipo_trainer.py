#!/usr/bin/env python3

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable

import megfile
import torch
import torch.distributed
from loguru import logger

from steptronoss.checkpointing.local_checkpoint import Checkpointer
from steptronoss.core import parallel_state as mpu
from steptronoss.core.context_parallel.context_parallel import (
    gather_from_balanced_cp_region,
    scatter_to_balanced_cp_region,
)
from steptronoss.core.parallel_state import PM, get_vpp_size
from steptronoss.core.tensor_parallel import vocab_parallel_cross_entropy
from steptronoss.core.trainers.base_trainer import BaseTrainer
from steptronoss.core.trainers.packed_model import PackedModel
from steptronoss.data.nextable.nextable import Nextable
from steptronoss.exp.dipo import (
    DiPOExp,
    DiPOMetricConfig,
    DiPOSample,
    PackedDiPOSamples,
)
from steptronoss.generation.base_generatable import GenableItem
from steptronoss.initialize import set_mpu_random_seed
from steptronoss.timers import init_timers, timeit
from steptronoss.utils import (
    balanced_list_split,
    broadcast_tensors,
    recur_to,
    sync_point,
)
from steptronoss.utils.dipo import (
    DiPORewardGroup,
    DiPOState,
    compute_group_reallocated_rewards,
    compute_group_relative_advantages,
    compute_perplexity,
    update_threshold,
)
from steptronoss.utils.general import list_split
from steptronoss.utils.logger import setup_logger
from steptronoss.utils.memory_tracker import CMT
from steptronoss.utils.metrics import GlobalMetrics

GlobalMetrics: DiPOMetricConfig


class TrainerPromptStream(Nextable):
    def __init__(self, dataloader: Nextable, proc):
        super().__init__()
        self.dataloader = dataloader
        self.proc = proc

    def __next__(self):
        while True:
            new_genable: GenableItem = self.proc(next(self.dataloader))
            if not new_genable:
                logger.info("Meet None for processed_item, just skip for now...")
                continue
            return new_genable

    def state_dict(self):
        return self.dataloader.state_dict()

    def load_state_dict(self, sd):
        return self.dataloader.load_state_dict(sd)


class DiPOTrainer(BaseTrainer):
    exp: DiPOExp

    def __init__(self, exp: DiPOExp):
        self.exp = exp
        self.seed = self.exp.seed

        self.checkpointer = Checkpointer()
        self.flow_controller = None

        self.start_iteration = 0
        self.actor_iteration = 0
        self.dipo_state = DiPOState()

        self.dipo_cfg = self.exp.trainer_cfg
        self.reward_adapter = self.dipo_cfg.build_reward_adapter()

        self.build_hooks(self.exp.trainer_cfg)

    @timeit()
    def initialize_dist(self):
        setup_logger(self.exp.log_path, filename="train_log", mode="a")

        PM.initialize(backend="nccl")
        PM.set_mesh(self.exp.actor_model_cfg.parallel_cfg)
        set_mpu_random_seed(self.exp.seed)

        self.timers = init_timers(self.exp.profiler_cfg)

        self.exp.metric_cfg.register()

        self.log_ranks = [PM.world_size - 1]

        self.tb_writer = None
        if PM.world_rank in self.log_ranks:
            self.tb_writer = self.exp.build_log_writer()

        logger.info(f"Printing training log to: {self.log_ranks}", at=0)

        for hook in self._after_init_hooks:
            hook(self)

    def train(self):
        self.before_train()
        self.train_loop()
        self.after_train()

    @timeit()
    def before_train(self):
        self.initialize_dist()
        self.build_models_and_flow_controller()

        for hook in self._before_train_hooks:
            hook(self)

    def after_train(self):
        if self.exp.checkpoint_cfg.save_path and self.iteration != 0:
            with self.exp.checkpoint_cfg.modify(async_dump=False):
                self.save_checkpoint()

        for hook in self._after_train_hooks:
            hook(self)

        logger.complete()

    def train_loop(self):
        self.iteration = self.start_iteration

        sync_point("before the start of training step")
        self.timers("interval-time", log_level=-1).start(barrier=True)

        while self.iteration < self.exp.trainer_cfg.train_iters:
            for hook in self._before_step_hooks:
                hook(self)

            self.train_step()

            for hook in self._after_step_hooks:
                hook(self)

            elapsed_time = self.timers("interval-time").elapsed(barrier=False, sync_device=True)
            GlobalMetrics.add("iteration_time", elapsed_time)

            self.training_log()

            if (
                self.exp.checkpoint_cfg.save_path
                and self.exp.checkpoint_cfg.save_interval
                and self.iteration % self.exp.checkpoint_cfg.save_interval == 0
                and self.iteration > self.start_iteration
            ):
                self.save_checkpoint()
                torch.cuda.empty_cache()

            if self.iteration == self.start_iteration:
                torch.cuda.empty_cache()

            self.iteration += 1

    def adapt_trajs_to_samples(self, rollouts: list) -> list[DiPOSample]:
        all_samples = []
        for sample in rollouts:
            sample.trajectory = torch.tensor(sample.trajectory, dtype=torch.long)
            if sample.logprobs is not None:
                sample.logprobs = torch.tensor(sample.logprobs, dtype=torch.float32)
                sample.old_logprobs = sample.logprobs.clone()
                sample.has_rollout_logprobs = True
            else:
                sample.logprobs = None
                sample.old_logprobs = None
                sample.has_rollout_logprobs = False
            sample.is_gen_mask = torch.tensor(sample.is_gen_mask, dtype=torch.bool)
            if sample.meta is None:
                sample.meta = {}
            all_samples.append(DiPOSample(**sample))
        return all_samples

    @timeit(level=1)
    def generate_trajectory(self) -> list[DiPOSample]:
        all_samples = self.flow_controller.get_train_samples()
        if PM.world_rank == 0:
            all_samples = self.adapt_trajs_to_samples(all_samples)
        all_samples = broadcast_tensors(all_samples, src_rank=0, group=None)
        return all_samples

    def group_samples_by_prompt(self, all_samples: list[DiPOSample]) -> list[list[DiPOSample]]:
        prompt_groups: OrderedDict[str, list[DiPOSample]] = OrderedDict()
        for sample in all_samples:
            prompt_id = sample.prompt_id
            prompt_groups.setdefault(prompt_id, []).append(sample)

        for prompt_id, grouped_samples in prompt_groups.items():
            if len(grouped_samples) != self.dipo_cfg.group_size:
                raise ValueError(
                    "DiPO requires every prompt-group to return exactly group_size trajectories. "
                    f"prompt_id={prompt_id!r} produced {len(grouped_samples)} samples; "
                    f"expected {self.dipo_cfg.group_size}."
                )
        return list(prompt_groups.values())

    def log_generation_metrics(self, all_samples: list[DiPOSample]):
        if not all_samples:
            return
        total_generated_tokens = float(sum(int(sample.is_gen_mask.sum().item()) for sample in all_samples))
        GlobalMetrics.rollout_samples.add(float(len(all_samples)))
        GlobalMetrics.rollout_avg_tokens.add(total_generated_tokens / len(all_samples))
        missing_logprobs = sum(0 if sample.has_rollout_logprobs else 1 for sample in all_samples)
        GlobalMetrics.rollout_missing_logprob_fraction.add(float(missing_logprobs) / len(all_samples))

    def log_reward_metrics(self, all_samples: list[DiPOSample]):
        if not all_samples:
            return
        positive_labels = 0
        labeled_samples = 0
        for sample in all_samples:
            reward = float(sample.raw_reward)
            GlobalMetrics.reward_mean.add(reward)
            GlobalMetrics.reward_min.add(reward)
            GlobalMetrics.reward_max.add(reward)
            if sample.binary_label is not None:
                positive_labels += int(sample.binary_label)
                labeled_samples += 1
        if labeled_samples:
            GlobalMetrics.reward_pass_rate.add(float(positive_labels) / labeled_samples)

    def _pack_prompt_groups(
        self,
        prompt_groups: list[list[DiPOSample]],
        *,
        max_seq_len: int,
        divisible_by: int,
    ) -> tuple[list[list[DiPOSample]], list[int]]:
        packed_groups: list[list[DiPOSample]] = []
        packed_sizes: list[int] = []
        current_chunk: list[DiPOSample] = []
        current_tokens = 0

        for prompt_group in prompt_groups:
            group_tokens = sum(len(sample.trajectory) for sample in prompt_group)
            if group_tokens > max_seq_len:
                continue

            if current_chunk and current_tokens + group_tokens > max_seq_len:
                packed_groups.append(current_chunk)
                packed_sizes.append(current_tokens)
                current_chunk = []
                current_tokens = 0

            current_chunk.extend(prompt_group)
            current_tokens += group_tokens

        if current_chunk:
            packed_groups.append(current_chunk)
            packed_sizes.append(current_tokens)

        extra_chunk = len(packed_groups) % divisible_by
        if extra_chunk != 0:
            packed_groups = packed_groups[:-extra_chunk]
            packed_sizes = packed_sizes[:-extra_chunk]

        return packed_groups, packed_sizes

    @timeit(level=1)
    def data_balance_and_pack(self, prompt_groups: list[list[DiPOSample]]) -> list[PackedDiPOSamples]:
        GlobalMetrics.unpacked_samples.add(float(sum(len(group) for group in prompt_groups)))

        if get_vpp_size() > 1:
            divisible_by = PM.size_of("DP") // PM.size_of("CP") * PM.size_of("PP")
        else:
            divisible_by = PM.size_of("DP") // PM.size_of("CP")

        grouped_all_samples, sizes = self._pack_prompt_groups(
            prompt_groups,
            max_seq_len=self.exp.trainer_cfg.global_seq_length,
            divisible_by=divisible_by,
        )

        logger.info(
            f"Global Rollout: pack({sum(len(group) for group in prompt_groups)}) -> {len(grouped_all_samples)}",
            at=-1,
        )
        GlobalMetrics.packed_samples.add(float(len(grouped_all_samples)))

        if len(grouped_all_samples) <= mpu.get_data_world_size():
            raise RuntimeError("Not enough packed DiPO samples for the current data parallel world size.")

        grouped_my_samples = balanced_list_split(grouped_all_samples, sizes, mpu.get_data_world_size())[mpu.get_data_rank()]
        logger.info(f"Keeping {len(grouped_my_samples)} packed DiPO samples.", at=PM.i_am("MP", 0))
        return [PackedDiPOSamples.from_samples(group) for group in grouped_my_samples]

    def _extract_logprobs(self, data: PackedDiPOSamples, outputs: torch.Tensor) -> torch.Tensor:
        labels = data.labels
        labels = scatter_to_balanced_cp_region(labels, dim=1)
        new_logprobs = -vocab_parallel_cross_entropy(
            vocab_parallel_logits=outputs / self.dipo_cfg.policy_actor_temperature,
            target=labels.T.contiguous(),
        )[0].T
        new_logprobs = gather_from_balanced_cp_region(new_logprobs, dim=1)
        return new_logprobs[data.is_gen_mask].contiguous()

    @torch.no_grad()
    @timeit(level=1)
    def recompute_old_logprobs(self, packed_samples: list[PackedDiPOSamples]):
        def loss_fn(data: PackedDiPOSamples, outputs: torch.Tensor):
            data._recomputed_old_logprobs = self._extract_logprobs(data, outputs)
            return 0

        self.actor.forward_backward(
            data_list=packed_samples,
            data_proc_fn=self.dipo_cfg.preprocess_generated,
            loss_fn=loss_fn,
            training=False,
        )

    def finalize_old_logprobs(self, packed_samples: list[PackedDiPOSamples]):
        needs_recompute = any(not bool(data.sample_has_rollout_logprobs.all()) for data in packed_samples)
        if needs_recompute:
            self.actor.backload_model()
            self.recompute_old_logprobs(packed_samples)
            self.actor.offload_model()

        for data in packed_samples:
            recomputed = getattr(data, "_recomputed_old_logprobs", None)
            device = None if recomputed is None else recomputed.device
            cursor = 0
            final_chunks = []
            for sample in data.samples:
                response_len = int(sample.is_gen_mask.sum().item())
                sample_old_logprobs = None
                if sample.old_logprobs is not None:
                    sample_old_logprobs = torch.as_tensor(sample.old_logprobs, dtype=torch.float32)
                if sample_old_logprobs is None:
                    if recomputed is None:
                        raise RuntimeError("Missing rollout logprobs require DiPO old-logprob recomputation.")
                    sample_old_logprobs = recomputed[cursor : cursor + response_len].detach().cpu()
                    sample.old_logprobs = sample_old_logprobs
                sample.ppl = compute_perplexity(sample_old_logprobs)
                sample.perplexity = sample.ppl
                final_chunks.append(sample_old_logprobs if device is None else sample_old_logprobs.to(device))
                cursor += response_len
            data.old_logprobs = torch.cat(final_chunks, dim=0)
            if hasattr(data, "_recomputed_old_logprobs"):
                delattr(data, "_recomputed_old_logprobs")

    def apply_dipo_processing(self, prompt_groups: list[list[DiPOSample]], packed_samples: list[PackedDiPOSamples]):
        batch_entries: list[tuple[float, int]] = []
        group_payloads: list[tuple[list[DiPOSample], DiPORewardGroup | None]] = []

        for prompt_group in prompt_groups:
            raw_rewards = torch.tensor([float(sample.raw_reward) for sample in prompt_group], dtype=torch.float32)
            reward_group: DiPORewardGroup | None = None
            try:
                reward_group = self.reward_adapter.adapt_group(raw_rewards)
                for sample, label in zip(prompt_group, reward_group.binary_labels.tolist()):
                    sample.binary_label = int(label)
                    if sample.ppl is not None:
                        batch_entries.append((float(sample.ppl), int(label)))
            except ValueError:
                for sample in prompt_group:
                    sample.binary_label = None
            group_payloads.append((prompt_group, reward_group))

        threshold_stats = update_threshold(
            self.dipo_state,
            batch_entries,
            queue_num_batches=self.dipo_cfg.queue_num_batches,
            min_queue_size=self.dipo_cfg.min_queue_size,
            confidence_z=self.dipo_cfg.confidence_z,
        )

        GlobalMetrics.dipo_queue_size.add(float(threshold_stats["queue_size"]))
        GlobalMetrics.dipo_candidate_threshold_count.add(float(threshold_stats["candidate_count"]))
        GlobalMetrics.dipo_psd_enabled_rate.add(1.0 if threshold_stats["threshold"] is not None else 0.0)
        GlobalMetrics.dipo_alpha.add(float(self.dipo_cfg.alpha))
        if threshold_stats["threshold"] is not None:
            GlobalMetrics.dipo_tau.add(float(threshold_stats["threshold"]))

        ppl_correct, ppl_error = [], []
        for prompt_group, reward_group in group_payloads:
            raw_rewards = torch.tensor([float(sample.raw_reward) for sample in prompt_group], dtype=torch.float32)
            raw_advantages = compute_group_relative_advantages(raw_rewards, eps=self.dipo_cfg.group_advantage_eps)
            if reward_group is None:
                brr_rewards = torch.zeros_like(raw_rewards)
                group_kind = "normal"
            else:
                for sample, label in zip(prompt_group, reward_group.binary_labels.tolist()):
                    if sample.ppl is not None:
                        if label == 1:
                            ppl_correct.append(float(sample.ppl))
                        else:
                            ppl_error.append(float(sample.ppl))
                group_perplexities = [sample.ppl for sample in prompt_group]
                if any(ppl is None for ppl in group_perplexities):
                    brr_rewards = torch.zeros_like(raw_rewards)
                    group_kind = "normal"
                else:
                    brr_rewards, group_kind = compute_group_reallocated_rewards(
                        raw_rewards=raw_rewards,
                        binary_labels=reward_group.binary_labels,
                        perplexities=group_perplexities,
                        threshold=self.dipo_state.threshold,
                        positive_reward=reward_group.positive_reward,
                        negative_reward=reward_group.negative_reward,
                        inactive_mode="zeros",
                    )
            brr_advantages = compute_group_relative_advantages(brr_rewards, eps=self.dipo_cfg.group_advantage_eps)

            if group_kind == "hard_eis":
                GlobalMetrics.dipo_group_hard_eis_count.add(1.0)
                GlobalMetrics.dipo_brr_positive_reallocations.add(1.0)
            elif group_kind == "easy_ers":
                GlobalMetrics.dipo_group_easy_ers_count.add(1.0)
                GlobalMetrics.dipo_brr_negative_reallocations.add(1.0)
            elif group_kind == "easy_eis":
                GlobalMetrics.dipo_group_easy_eis_count.add(1.0)
            elif group_kind == "hard_ers":
                GlobalMetrics.dipo_group_hard_ers_count.add(1.0)
            else:
                GlobalMetrics.dipo_group_normal_count.add(1.0)

            for index, sample in enumerate(prompt_group):
                sample.brr_reward = float(brr_rewards[index].item())
                sample.group_kind = group_kind
                sample.advantages_raw = float(raw_advantages[index].item())
                sample.advantages_brr = float(brr_advantages[index].item())

        if ppl_correct:
            GlobalMetrics.dipo_mean_ppl_correct.add(sum(ppl_correct) / len(ppl_correct))
        if ppl_error:
            GlobalMetrics.dipo_mean_ppl_error.add(sum(ppl_error) / len(ppl_error))

        self.log_reward_metrics([sample for group in prompt_groups for sample in group])
        self.populate_token_level_advantages(packed_samples)

    def populate_token_level_advantages(self, packed_samples: list[PackedDiPOSamples]):
        for data in packed_samples:
            device = data.old_logprobs.device
            raw_advantages = []
            brr_advantages = []
            for sample in data.samples:
                response_len = int(sample.is_gen_mask.sum().item())
                raw_advantages.append(
                    torch.full((response_len,), float(sample.advantages_raw or 0.0), dtype=torch.float32, device=device)
                )
                brr_advantages.append(
                    torch.full((response_len,), float(sample.advantages_brr or 0.0), dtype=torch.float32, device=device)
                )
            data.advantages_raw = torch.cat(raw_advantages, dim=0)
            data.advantages_brr = torch.cat(brr_advantages, dim=0)

    def make_div_pp(self, data: list):
        if get_vpp_size() > 1:
            pp = PM.size_of("PP")
            assert len(data) >= pp, "Not enough data for the configured pipeline parallel size."
            data = data[: len(data) // pp * pp]
        return data

    def chunk_my_samples(
        self,
        my_samples: list[PackedDiPOSamples],
        *,
        fix_iters: int,
    ) -> list[list[PackedDiPOSamples]]:
        min_chunk_size = PM.size_of("PP") if get_vpp_size() > 1 else 1
        return list_split(my_samples, split=min(fix_iters, len(my_samples) // min_chunk_size))

    def _compute_dapo_loss(
        self,
        *,
        ratio: torch.Tensor,
        clipped_ratio: torch.Tensor,
        advantages: torch.Tensor | None,
    ) -> torch.Tensor:
        if advantages is None or advantages.numel() == 0:
            return ratio.new_zeros(())
        surrogate = ratio * advantages
        surrogate_clipped = clipped_ratio * advantages
        objective = torch.where(
            advantages >= 0,
            torch.minimum(surrogate, surrogate_clipped),
            torch.maximum(surrogate, surrogate_clipped),
        )
        token_count = max(objective.numel(), 1)
        return -objective.sum() / token_count

    def actor_loss_func(self, data: PackedDiPOSamples, outputs: torch.Tensor) -> torch.Tensor:
        new_logprobs = self._extract_logprobs(data, outputs)
        data.actor_logprobs = new_logprobs

        old_logprobs = data.old_logprobs
        ratio = torch.exp(new_logprobs - old_logprobs)
        clipped_ratio = torch.clamp(
            ratio,
            1.0 - self.dipo_cfg.clip_ratio_low,
            1.0 + self.dipo_cfg.clip_ratio_high,
        )

        loss_raw = self._compute_dapo_loss(ratio=ratio, clipped_ratio=clipped_ratio, advantages=data.advantages_raw)
        loss_brr = self._compute_dapo_loss(ratio=ratio, clipped_ratio=clipped_ratio, advantages=data.advantages_brr)
        loss = loss_raw + self.dipo_cfg.alpha * loss_brr

        GlobalMetrics.dipo_loss.add(loss.detach())
        GlobalMetrics.dipo_loss_raw.add(loss_raw.detach())
        GlobalMetrics.dipo_loss_brr.add(loss_brr.detach())
        GlobalMetrics.dipo_advantage_raw_abs_mean.add(data.advantages_raw.abs().mean().detach())
        GlobalMetrics.dipo_advantage_brr_abs_mean.add(data.advantages_brr.abs().mean().detach())
        GlobalMetrics.dipo_clip_lower_fraction.add((ratio < (1.0 - self.dipo_cfg.clip_ratio_low)).float().mean().detach())
        GlobalMetrics.dipo_clip_upper_fraction.add((ratio > (1.0 + self.dipo_cfg.clip_ratio_high)).float().mean().detach())
        GlobalMetrics.consumed_tokens.add(float(new_logprobs.numel()))
        return loss

    def train_step(self):
        CMT.mark("start_of_iter")
        self.actor.offload_model()
        self.actor.offload_state()

        all_samples = self.generate_trajectory()
        self.log_generation_metrics(all_samples)
        prompt_groups = self.group_samples_by_prompt(all_samples)
        CMT.mark("after_generate_trajectory")

        logger.info(f"Start packing {len(all_samples)} DiPO samples...", at=-1)
        my_samples = self.data_balance_and_pack(prompt_groups)
        logger.info(f"Get {len(my_samples)} packed DiPO samples for each DP.", at=-1)
        CMT.mark("after_packing")

        self.finalize_old_logprobs(my_samples)
        self.apply_dipo_processing(prompt_groups, my_samples)
        CMT.mark("after_dipo_processing")

        if self.dipo_cfg.offload_data:
            with self.timers.record("offload_data", log_level=1):
                my_samples = recur_to(my_samples, "cpu")
                torch.cuda.empty_cache()

        self.actor.backload_model()
        self.actor.backload_state()

        actor_chunks = self.chunk_my_samples(my_samples, fix_iters=self.dipo_cfg.fix_iters)
        GlobalMetrics.grad_norms.enabled = self.exp.trainer_cfg.log_detailed_grad_norms
        with self.timers.record("actor_train", log_level=1):
            for actor_epoch in range(self.dipo_cfg.actor_epoch):
                logger.info(f"DiPO ActorTrain: Ep={actor_epoch} iters={len(actor_chunks)}", at=-1)
                for iter_data in actor_chunks:
                    self.actor.forward_backward(
                        data_list=self.make_div_pp(iter_data),
                        data_proc_fn=self.dipo_cfg.preprocess_generated,
                        loss_fn=self.actor_loss_func,
                        training=True,
                        offload_opt_while_forward=self.dipo_cfg.offload_optimizer_state,
                        non_blocking_offload=True,
                        offload_data=self.dipo_cfg.offload_data,
                    )
                    update_successful, grad_norm, num_zeros_in_grad = self.actor.optimizer_step()
                    loss = GlobalMetrics.dipo_loss.reduce()
                    lr = GlobalMetrics.learning_rate.reduce()
                    self.step_log(
                        "DiPO-actor",
                        self.actor_iteration,
                        dipo_loss=loss,
                        grad_norm=grad_norm,
                        grad_zeros=num_zeros_in_grad,
                        lr=lr,
                    )
                    if update_successful and grad_norm is not None:
                        GlobalMetrics.actor_grad_norm.add(grad_norm)
                    self.actor_iteration += 1

        self.actor.offload_model()
        self.actor.offload_state()

    def step_log(self, prefix, step, **kwargs):
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        if self.tb_writer:
            for key, value in kwargs.items():
                self.tb_writer.add_scalar(f"{prefix}/{key}", value, global_step=step)
        log_str = " | ".join(f"{key}: {value:.3e}" for key, value in kwargs.items())
        logger.info(f"{prefix}@it{step}: {log_str}", at=-1)

    def training_log(self):
        writer = self.tb_writer
        timers_prefix = f"iteration {self.iteration:8d}/{self.exp.trainer_cfg.train_iters:8d}"
        self.timers.log(
            self.iteration,
            reset=True,
            prefix=timers_prefix,
        )

        metrics = GlobalMetrics.reduce()
        if writer:
            metrics["world-size"] = PM.world_size

        if PM.world_rank in self.log_ranks:
            user_logs = self.exp.trainer_cfg.make_logs(self.iteration, metrics, writer)
            logs = {"iter": f"{self.iteration:8d}/{self.exp.trainer_cfg.train_iters:8d}"}
            if user_logs:
                logs.update(user_logs)
            log_string = " | ".join(f"{key}: {value}" for key, value in logs.items())
            logger.info(log_string)
        CMT.report_over_world()

    def set_autoresume(self):
        cfg = self.exp.checkpoint_cfg
        if cfg.auto_resume and cfg.save_path:
            latest_ckpt_file = os.path.join(cfg.save_path, "latest_ckpt")
            if megfile.smart_exists(latest_ckpt_file):
                with megfile.smart_open(latest_ckpt_file, "r") as handle:
                    latest_ckpt = handle.read().strip()
                logger.info(f"AutoResume from: {latest_ckpt_file}", at=0)
                if cfg.load_path is not None and PM.world_rank == 0:
                    logger.warning(f'AutoResume is overwriting exp.load! Raw: "{cfg.load_path}"')
                from os.path import join

                cfg.load_path = latest_ckpt
                cfg.load_option.all()
                cfg.load_safetensors = None
                cfg.actor.load_path = join(latest_ckpt, "actor")
                cfg.actor.load_option.all()
                cfg.actor.load_safetensors = None

    def load_checkpoint(self):
        return self.checkpointer.load_ckpt(self.exp.checkpoint_cfg.load_path, self.exp.checkpoint_cfg)

    def build_models_and_flow_controller(self):
        self.set_autoresume()

        cfg = self.exp.checkpoint_cfg
        with timeit("build_actor_model"):
            with cfg.modify(**cfg.actor):
                state_dicts = self.load_checkpoint()
                self.actor_iteration = state_dicts.get("iteration", 0)
                self.actor = PackedModel(
                    model_config=self.exp.actor_model_cfg,
                    trainer_config=self.exp.trainer_cfg,
                    grad_manager_config=self.exp.actor_grad_manager_cfg,
                    scheduler_config=self.exp.actor_scheduler_cfg,
                    training=True,
                    state_dicts=state_dicts,
                    strict_load_model=cfg.strict_load_model,
                    name="actor",
                )
            self.actor.offload_model()
            self.actor.offload_state()
        CMT.mark("after_build_actor")

        if PM.world_rank == 0 and self.exp.checkpoint_cfg.save_path:
            os.makedirs(self.exp.checkpoint_cfg.save_path, exist_ok=True)

        with timeit("build_flow_controller"):
            state_dicts = self.load_checkpoint()
            self.start_iteration = state_dicts.get("iteration", -1) + 1
            extra_info = state_dicts.get("extra_info", {})
            self.dipo_state = DiPOState.from_state_dict(extra_info.get("dipo"))
            if PM.world_rank == 0:
                dataloader = self.exp.data_cfg.build_dataloader()
                prompt_stream = TrainerPromptStream(dataloader=dataloader, proc=self.exp.data_cfg.preprocess)
            else:
                prompt_stream = None

            self.flow_controller = self.dipo_cfg.flow_cfg.build_flow_controller()
            self.flow_controller.start(
                dataloader=prompt_stream,
                model=self.actor.models,
                state_dict=state_dicts.get("data", None),
            )

    def save_checkpoint(self):
        self.checkpointer.join_dumping_thread()

        sync_point("ready for dump")
        cfg = self.exp.checkpoint_cfg
        with cfg.modify(**cfg.actor):
            self.checkpointer.dump_ckpt(
                cfg=cfg,
                iter_path=os.path.join(cfg.save_path, f"it{self.iteration}"),
                sub_name="actor",
                mark_latest=False,
                iteration=self.actor_iteration,
                model=self.actor.models,
                optimizer=self.actor.grad_manager,
                opt_param_scheduler=self.actor.scheduler,
            )

        if self.flow_controller is not None:
            self.flow_controller.weight_dumped()

        self.checkpointer.dump_ckpt(
            cfg=cfg,
            mark_latest=True,
            iteration=self.iteration,
            dataloader=self.flow_controller,
            extra_info={
                "exp": self.exp.to_dict(),
                "dipo": self.dipo_state.state_dict(),
                "dipo_reward_adapter": self.dipo_cfg.reward_adapter_cfg.to_dict(),
            },
        )
