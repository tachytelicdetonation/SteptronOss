from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

import megfile
import torch
import torch.distributed
from loguru import logger

from steptronoss.core import parallel_state as mpu
from steptronoss.core.parallel_state import PM
from steptronoss.core.tensor_parallel import (
    gather_from_tensor_model_parallel_region,
)
from steptronoss.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
from steptronoss.core.trainers.lm_trainer import DecoderPretrainTrainer, sync_point
from steptronoss.core.trainers.packed_model import PackedModel
from steptronoss.exp.sdft import SDFTExp
from steptronoss.initialize import set_mpu_random_seed
from steptronoss.model.common.moe_block import MoEBlock
from steptronoss.timers import init_timers
from steptronoss.utils import broadcast_tensors, setup_logger
from steptronoss.utils.memory_tracker import CMT
from steptronoss.utils.metrics import GlobalMetrics


def vocab_parallel_log_probs(vocab_parallel_logits: torch.Tensor) -> torch.Tensor:
    logits_max = torch.max(vocab_parallel_logits, dim=-1).values
    logits_max = logits_max.clone()
    torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=PM.group_of("TP"))

    shifted_logits = vocab_parallel_logits - logits_max.unsqueeze(dim=-1)
    exp_logits = torch.exp(shifted_logits)
    exp_logits_sum = exp_logits.sum(dim=-1)
    torch.distributed.all_reduce(exp_logits_sum, op=torch.distributed.ReduceOp.SUM, group=PM.group_of("TP"))

    return shifted_logits - exp_logits_sum.log().unsqueeze(dim=-1)


def vocab_parallel_kl_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mode: str,
    temperature: float,
) -> torch.Tensor:
    if temperature > 0 and temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature

    student_log_probs = vocab_parallel_log_probs(student_logits)
    teacher_log_probs = vocab_parallel_log_probs(teacher_logits)

    if mode == "forward":
        local_kl = teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)
    elif mode == "reverse":
        local_kl = student_log_probs.exp() * (student_log_probs - teacher_log_probs)
    else:
        raise ValueError(f"Unsupported KL mode: {mode!r}")

    local_kl = local_kl.sum(dim=-1)
    return reduce_from_tensor_model_parallel_region(local_kl)


def build_loss_token_mask(
    completion_len: int,
    num_loss_tokens_to_skip: int,
    device: torch.device,
) -> torch.Tensor:
    token_positions = torch.arange(completion_len, device=device)
    return (token_positions >= num_loss_tokens_to_skip).to(dtype=torch.float32)


def truncate_prompt_ids(prompt_ids: torch.Tensor, max_prompt_tokens: int | None) -> torch.Tensor:
    if max_prompt_tokens is None or prompt_ids.shape[1] <= max_prompt_tokens:
        return prompt_ids
    return prompt_ids[:, -max_prompt_tokens:]


def update_ema_state_(teacher_model: torch.nn.Module, student_model: torch.nn.Module, alpha: float) -> None:
    with torch.no_grad():
        teacher_state = teacher_model.state_dict(keep_vars=True)
        student_state = student_model.state_dict(keep_vars=True)
        for name, teacher_tensor in teacher_state.items():
            student_tensor = student_state[name].detach().to(device=teacher_tensor.device, dtype=teacher_tensor.dtype)
            if torch.is_floating_point(teacher_tensor):
                teacher_tensor.mul_(1.0 - alpha).add_(student_tensor, alpha=alpha)
            else:
                teacher_tensor.copy_(student_tensor)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    logits = logits.float()
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    if temperature != 1.0:
        logits = logits / temperature

    if top_k > 0 and top_k < logits.numel():
        kth_values = torch.topk(logits, k=top_k).values[..., -1, None]
        logits = torch.where(logits < kth_values, torch.full_like(logits, float("-inf")), logits)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 0] = False
        sorted_logits = torch.where(sorted_mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@contextmanager
def temporary_eval(module: torch.nn.Module):
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        if was_training:
            module.train()


class SelfDistillationTrainer(DecoderPretrainTrainer):
    exp: SDFTExp

    def before_train(self):
        setup_logger(self.exp.log_path, filename="train_log", mode="a")

        PM.initialize(backend="nccl")
        PM.set_mesh(self.exp.model_cfg.parallel_cfg)
        set_mpu_random_seed(self.exp.seed)

        if PM.size_of("CP") != 1:
            raise NotImplementedError("SDFT currently supports only context_parallel_size=1.")

        self.timers = init_timers(self.exp.profiler_cfg)

        self.exp.metric_cfg.register()

        self.log_ranks = [PM.world_size - 1]

        self.tb_writer = None
        if PM.world_rank in self.log_ranks:
            self.tb_writer = self.exp.build_log_writer()

        logger.info(f"Printing training log to: {self.log_ranks}", at=0)

        for hook in self._after_init_hooks:
            hook(self)

        self.set_autoresume()
        state_dicts = self.load_checkpoint()

        if "iteration" in state_dicts:
            self.start_iteration = state_dicts["iteration"] + 1
        else:
            self.start_iteration = 0

        self.student = PackedModel(
            trainer_config=self.exp.trainer_cfg,
            model_config=self.exp.model_cfg,
            grad_manager_config=self.exp.optimizer_cfg,
            scheduler_config=self.exp.scheduler_cfg,
            training=True,
            state_dicts=state_dicts,
            strict_load_model=self.exp.checkpoint_cfg.strict_load_model,
            name="student",
        )
        self.models = self.student.models
        self.grad_manager = self.student.grad_manager
        self.opt_param_scheduler = self.student.scheduler

        self.teacher = PackedModel(
            trainer_config=self.exp.trainer_cfg,
            model_config=self.exp.model_cfg,
            training=False,
            strict_load_model=self.exp.checkpoint_cfg.strict_load_model,
            name="teacher",
        )
        self._load_teacher_state_or_copy_student()
        self.teacher.models.eval()
        self.teacher.offload_model()

        self.train_data_iterators = self.build_dataloader(self.exp.data_cfg)
        if self.exp.trainer_cfg.train_iters is None:
            self.train_iters = self._compute_and_broadcast_train_iters()
        else:
            self.train_iters = self.exp.trainer_cfg.train_iters

        if self.exp.scheduler_cfg.total_schedule is None:
            self.exp.scheduler_cfg.total_schedule = self.train_iters

        if "data" in state_dicts:
            for dataloader in self.train_data_iterators:
                if hasattr(dataloader, "load_state_dict"):
                    dataloader.load_state_dict(state_dicts["data"])

        self.tokenizer = self.exp.data_cfg.build_tokenizer()
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is None:
            self.stop_token_ids = set()
        elif isinstance(eos_token_id, (list, tuple, set)):
            self.stop_token_ids = {int(token_id) for token_id in eos_token_id}
        else:
            self.stop_token_ids = {int(eos_token_id)}

        for hook in self._before_train_hooks:
            hook(self)

    def _teacher_checkpoint_path(self) -> str | None:
        load_path = self.exp.checkpoint_cfg.load_path
        if not load_path:
            return None
        teacher_path = os.path.join(load_path, self.exp.trainer_cfg.teacher_checkpoint_subdir)
        if megfile.smart_exists(teacher_path):
            return teacher_path
        return None

    def _load_teacher_state_or_copy_student(self) -> None:
        teacher_load_path = self._teacher_checkpoint_path()
        if teacher_load_path:
            with self.exp.checkpoint_cfg.modify(load_safetensors=False):
                teacher_state = self.checkpointer.load_ckpt(teacher_load_path, self.exp.checkpoint_cfg)
            if "model" in teacher_state:
                from steptronoss.model.utils import load_model_checkpoint

                load_model_checkpoint(
                    self.teacher.models,
                    teacher_state,
                    strict_load_model=self.exp.checkpoint_cfg.strict_load_model,
                )
                return

        with torch.no_grad():
            self.teacher.models.load_state_dict(self.student.models.state_dict())

    def _next_preprocessed_batch(self) -> dict[str, Any]:
        if PM.i_am("MP", 0):
            batch = next(self.train_data_iterators[0])
        else:
            batch = None

        batch = broadcast_tensors(
            batch,
            src_rank=PM.ranks_of("MP")[0],
            group=PM.group_of("MP"),
            move_to_cuda=False,
        )
        return self.exp.data_cfg.preprocess(batch)

    @staticmethod
    def _build_model_inputs(token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        seq_len = token_ids.shape[1]
        return {
            "input_ids": token_ids,
            "cu_seqlens": torch.tensor([0, seq_len], dtype=torch.int32, device=token_ids.device),
            "position_id": torch.arange(seq_len, dtype=torch.int32, device=token_ids.device),
            "max_seq_len": seq_len,
        }

    def _broadcast_sampled_token(self, sampled_token: torch.Tensor) -> torch.Tensor:
        if PM.i_am("PP", -1):
            if PM.size_of("TP") > 1:
                torch.distributed.broadcast(
                    sampled_token,
                    src=PM.ranks_of("TP")[0],
                    group=PM.group_of("TP"),
                )
        else:
            sampled_token = torch.zeros((1,), dtype=torch.long, device=torch.cuda.current_device())

        if PM.size_of("PP") > 1:
            torch.distributed.broadcast(
                sampled_token,
                src=PM.ranks_of("PP")[-1],
                group=PM.group_of("PP"),
            )

        return sampled_token

    @torch.no_grad()
    def _rollout_completion(self, prompt_ids: torch.Tensor, max_completion_tokens: int) -> torch.Tensor:
        max_completion_tokens = max(1, int(max_completion_tokens))
        generated: list[torch.Tensor] = []
        current_ids = prompt_ids

        with temporary_eval(self.student.models):
            for _step in range(max_completion_tokens):
                model_inputs = self._build_model_inputs(current_ids)
                outputs = self.student.forward_backward(
                    data_list=[model_inputs],
                    data_proc_fn=lambda x: x,
                    loss_fn=None,
                    training=False,
                    collect_output=True,
                )

                if PM.i_am("PP", -1):
                    local_logits = outputs[0][-1, 0, :]
                    full_logits = gather_from_tensor_model_parallel_region(local_logits)
                    if PM.i_am("TP", 0):
                        sampled_token = sample_from_logits(
                            logits=full_logits,
                            temperature=self.exp.trainer_cfg.rollout_temperature,
                            top_p=self.exp.trainer_cfg.rollout_top_p,
                            top_k=self.exp.trainer_cfg.rollout_top_k,
                        ).view(1)
                    else:
                        sampled_token = torch.zeros((1,), dtype=torch.long, device=torch.cuda.current_device())
                else:
                    sampled_token = torch.zeros((1,), dtype=torch.long, device=torch.cuda.current_device())

                sampled_token = self._broadcast_sampled_token(sampled_token)
                generated.append(sampled_token)
                current_ids = torch.cat([current_ids, sampled_token.view(1, 1)], dim=1)

                if self.exp.trainer_cfg.stop_on_eos and int(sampled_token.item()) in self.stop_token_ids:
                    break

        return torch.cat(generated, dim=0)[None]

    @torch.no_grad()
    def _compute_teacher_completion_logits(
        self,
        teacher_prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        teacher_input_ids = torch.cat([teacher_prompt_ids, completion_ids], dim=1)
        model_inputs = self._build_model_inputs(teacher_input_ids)

        self.teacher.backload_model()
        try:
            outputs = self.teacher.forward_backward(
                data_list=[model_inputs],
                data_proc_fn=lambda x: x,
                loss_fn=None,
                training=False,
                collect_output=True,
            )
        finally:
            self.teacher.offload_model()

        if not PM.i_am("PP", -1):
            return None

        teacher_logits = outputs[0]
        prompt_len = teacher_prompt_ids.shape[1]
        completion_len = completion_ids.shape[1]
        start = prompt_len - 1
        stop = start + completion_len
        return teacher_logits[start:stop].detach()

    def _train_on_rollout(
        self,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
        teacher_logits_local: torch.Tensor | None,
        grad_accumulation_steps: int,
    ) -> None:
        student_input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        model_inputs = self._build_model_inputs(student_input_ids)
        prompt_len = prompt_ids.shape[1]
        completion_len = completion_ids.shape[1]

        def loss_fn(_data, student_logits):
            if not PM.i_am("PP", -1):
                return student_logits.new_zeros(())

            start = prompt_len - 1
            stop = start + completion_len
            student_completion_logits = student_logits[start:stop]
            per_token_kl = vocab_parallel_kl_divergence(
                student_logits=student_completion_logits,
                teacher_logits=teacher_logits_local,
                mode=self.exp.trainer_cfg.kl_mode,
                temperature=self.exp.trainer_cfg.rollout_temperature,
            )
            loss_mask = build_loss_token_mask(
                completion_len=completion_len,
                num_loss_tokens_to_skip=self.exp.trainer_cfg.num_loss_tokens_to_skip,
                device=per_token_kl.device,
            )
            raw_loss = (per_token_kl * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
            GlobalMetrics.sdft_loss.add(raw_loss.detach())
            GlobalMetrics.teacher_kl.add(raw_loss.detach())
            GlobalMetrics.rollout_tokens.add(float(completion_len))
            GlobalMetrics.consumed_tokens.add(float(prompt_len + completion_len))
            return raw_loss / grad_accumulation_steps

        self.student.models.train()
        self.student.forward_backward(
            data_list=[model_inputs],
            data_proc_fn=lambda x: x,
            loss_fn=loss_fn,
            training=True,
            zero_grad=False,
            offload_opt_while_forward=self.exp.trainer_cfg.offload_optimizer_state,
        )

    def _sync_teacher(self) -> None:
        update_ema_state_(
            teacher_model=self.teacher.models,
            student_model=self.student.models,
            alpha=self.exp.trainer_cfg.teacher_mixup_alpha,
        )

    def train_step(self) -> bool:
        self.grad_manager.zero_grad()

        grad_accumulation_steps = (
            self.exp.trainer_cfg.global_batch_size // mpu.get_data_world_size() // self.exp.trainer_cfg.micro_batch_size
        )

        for _micro_step in range(grad_accumulation_steps):
            batch = self._next_preprocessed_batch()
            rollout_completion_tokens = batch["target_completion_tokens"]
            if self.exp.trainer_cfg.max_completion_tokens is not None:
                rollout_completion_tokens = self.exp.trainer_cfg.max_completion_tokens
            student_prompt_ids = truncate_prompt_ids(
                batch["student_prompt_ids"],
                max_prompt_tokens=self.exp.trainer_cfg.max_prompt_tokens,
            )
            teacher_prompt_ids = truncate_prompt_ids(
                batch["teacher_prompt_ids"],
                max_prompt_tokens=self.exp.trainer_cfg.max_prompt_tokens,
            )

            completion_ids = self._rollout_completion(student_prompt_ids, rollout_completion_tokens)
            teacher_logits_local = self._compute_teacher_completion_logits(teacher_prompt_ids, completion_ids)
            self._train_on_rollout(
                prompt_ids=student_prompt_ids,
                completion_ids=completion_ids,
                teacher_logits_local=teacher_logits_local,
                grad_accumulation_steps=grad_accumulation_steps,
            )

        if self.exp.trainer_cfg.empty_unused_memory_level >= 1:
            torch.cuda.empty_cache()

        with self.timers.record("optimizer-step", log_level=1):
            update_successful, grad_norm, num_zeros_in_grad = self.student.optimizer_step()
        CMT.mark("after_optimizer_step")

        MoEBlock.update_router_balance_bias_per_gbs(self.models)

        GlobalMetrics.grad_norm.add(grad_norm)
        GlobalMetrics.grad_zeros.add(num_zeros_in_grad)

        if update_successful and (self.iteration + 1) % self.exp.trainer_cfg.teacher_sync_steps == 0:
            self._sync_teacher()

        if self.exp.trainer_cfg.empty_unused_memory_level >= 2:
            torch.cuda.empty_cache()

        with self.timers.record("after-step-hooks", log_level=1):
            for hook in self._after_step_hooks:
                hook(self)
        CMT.mark("after_step_hooks")

        return update_successful

    def save_checkpoint(self):
        self.checkpointer.join_dumping_thread()

        sync_point("ready for dump")

        iter_path = os.path.join(self.exp.checkpoint_cfg.save_path, f"it{self.iteration}")
        extra_info = {"exp": self.exp.to_dict(), "history": self.history}
        self.checkpointer.dump_ckpt(
            cfg=self.exp.checkpoint_cfg,
            iter_path=iter_path,
            iteration=self.iteration,
            model=self.student.models,
            optimizer=self.student.grad_manager,
            opt_param_scheduler=self.student.scheduler,
            dataloader=self.train_data_iterators[0],
            extra_info=extra_info,
        )
        with self.exp.checkpoint_cfg.modify(save_safetensors=False):
            self.checkpointer.dump_ckpt(
                cfg=self.exp.checkpoint_cfg,
                iter_path=iter_path,
                sub_name=self.exp.trainer_cfg.teacher_checkpoint_subdir,
                mark_latest=False,
                iteration=self.iteration,
                model=self.teacher.models,
                extra_info=extra_info,
            )
