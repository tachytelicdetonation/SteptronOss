"""Portable 2-GPU DiPO smoke test for cheap remote Linux boxes.

This experiment avoids `/oss` dependencies and is intended for SSH + rsync
validation on a single 2-GPU machine:

- trainer: 1 GPU
- generator/vLLM worker: 1 GPU
- router: CPU

The portable remote pair uses the same actor-only DiPO experiment for both
variants:

- `baseline`: raw actor objective only (`trainer_cfg.alpha = 0.0`)
- `dipo`: raw actor objective + BRR (`trainer_cfg.alpha = 1.0`)

This stays within the memory budget of 24 GB cards such as RTX 4090s while
still exercising grouped rollouts, rollout logprobs, PSD thresholding, BRR
metrics, and checkpoint/resume state.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from configurize import Ref

from playground.pretrain.qwen3.qwen3_1p7b import Qwen3_1p7BConfig, Qwen3ParallelConfig
from playground.rlvr.qwen3_1p5b_rlvr_math import RLVRActorGradManagerConfig
from playground.rlvr.simple_trainable import SimpleTrainable
from steptronoss.data.nextable import Nextable
from steptronoss.exp.base_exp import DataConfig, ProfilerConfig, TokenizerConfig
from steptronoss.exp.dipo import (
    DiPOCheckpointCfg,
    DiPOExp,
    DiPOFlowConfig,
    DiPOMetricConfig,
    DiPOSample,
    DiPOTrainerConfig,
)
from steptronoss.exp.inference import VLLMDeployConfig
from steptronoss.exp.lr_schedulers import ConstantSchedulerConfig
from steptronoss.exp.resources import ResourceConfig, TaskSpec
from steptronoss.exp.rl import ActorModelConfig, StopType
from steptronoss.generation.base_generatable import EndpointGetter, ModelNameGetter
from steptronoss.generation.vllm.vllm_router import VLLMRouterConfig


def _portable_dataset_path() -> str:
    return str(Path(__file__).resolve().parent / "data" / "portable_boxed_math_tiny.jsonl")


def _portable_artifact_root() -> str:
    return os.environ.get("STEPTRON_PORTABLE_ARTIFACT_ROOT", "./artifacts/remote_dipo")


def _resolve_model_path() -> str:
    return os.environ.get("STEPTRON_MODEL_DIR") or os.environ.get("STEPTRON_MODEL_ID") or "Qwen/Qwen3-1.7B-Base"


class PortableMathDiPOTrainable(SimpleTrainable):
    """Grouped boxed-math trainable for the portable actor-only DiPO loop."""

    def __init__(
        self,
        *,
        prompt_id: str,
        dataset_id: str,
        group_size: int,
        prompt_text: str,
        gt: str,
        endpoint_getter,
        model_name_getter,
        sampling_params: dict[str, Any],
        max_tokens: int,
        meta: dict[str, Any] | None = None,
    ):
        super().__init__(
            prompt_text=prompt_text,
            gt=gt,
            endpoint_getter=endpoint_getter,
            model_name_getter=model_name_getter,
            sampling_params=sampling_params | {"n": group_size},
            max_tokens=max_tokens,
            meta=meta,
        )
        self.prompt_id = prompt_id
        self.dataset_id = dataset_id
        self.group_size = group_size

    async def generate_for_train(self):
        generated = await self.generate()
        choices = generated["choices"]
        if len(choices) != self.group_size:
            raise ValueError(
                "PortableMathDiPOTrainable requires exactly group_size completions per prompt. "
                f"Expected {self.group_size}, got {len(choices)}."
            )

        trajectories = []
        for choice in choices:
            prompt_ids = choice.get("prompt_token_ids") or generated.get("prompt_token_ids")
            if prompt_ids is None:
                raise ValueError(f"Missing prompt_token_ids in generation response: {choice}")
            decode_ids = choice["token_ids"]
            token_logprobs = None
            if isinstance(choice.get("logprobs"), dict):
                token_logprobs = choice["logprobs"].get("token_logprobs")
                if token_logprobs is not None and len(token_logprobs) != len(decode_ids):
                    token_logprobs = None
            finish_reason = choice.get("finish_reason", "")
            decoded_text = choice.get("text") or ""

            predicted = self._extract_boxed(decoded_text)
            if finish_reason == "length":
                raw_reward = 0.0
            else:
                raw_reward = 1.0 if predicted == self.gt.strip() else 0.0

            trajectory = prompt_ids + decode_ids
            is_gen_mask = [0] * len(prompt_ids) + [1] * len(decode_ids)
            stop_type = StopType.MAX_LEN if finish_reason == "length" else StopType.STOP_STRING

            trajectories.append(
                DiPOSample(
                    trajectory=trajectory,
                    logprobs=token_logprobs,
                    is_gen_mask=is_gen_mask,
                    meta={
                        **self.meta,
                        "ground_truth": self.gt,
                        "prompt_text": self.prompt_text,
                        "predicted_boxed_answer": predicted,
                        "prompt_id": self.prompt_id,
                    },
                    prompt_id=self.prompt_id,
                    raw_reward=raw_reward,
                    has_rollout_logprobs=token_logprobs is not None,
                    stop_type=stop_type,
                )
            )

        return trajectories


class PortableMathPromptGenerator(Nextable):
    def __init__(
        self,
        prompt_records: list[dict[str, str]],
        endpoint_getter,
        model_name_getter,
        sampling_params: dict[str, Any],
        max_tokens: int,
        group_size: int,
        seed: int,
        shuffle: bool,
        dataset_path: str,
    ):
        super().__init__()
        self.prompt_records = prompt_records
        self.endpoint_getter = endpoint_getter
        self.model_name_getter = model_name_getter
        self.sampling_params = dict(sampling_params)
        self.max_tokens = max_tokens
        self.group_size = group_size
        self.seed = seed
        self.shuffle = shuffle
        self.dataset_path = dataset_path
        self.position = 0
        self.epoch = 0
        self.total_yielded = 0
        self.order = list(range(len(self.prompt_records)))
        self._refresh_order()

    def _refresh_order(self):
        self.order = list(range(len(self.prompt_records)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(self.order)

    def __next__(self) -> PortableMathDiPOTrainable:
        if not self.prompt_records:
            raise StopIteration("PortableMathPromptGenerator has no prompts to serve.")
        if self.position >= len(self.order):
            self.position = 0
            self.epoch += 1
            self._refresh_order()

        record_index = self.order[self.position]
        record = self.prompt_records[record_index]
        prompt_instance = self.total_yielded

        self.position += 1
        self.total_yielded += 1

        return PortableMathDiPOTrainable(
            prompt_id=f"{record['id']}:request:{prompt_instance}",
            dataset_id=record["id"],
            group_size=self.group_size,
            endpoint_getter=self.endpoint_getter,
            model_name_getter=self.model_name_getter,
            sampling_params=self.sampling_params
            | {
                "seed": self.seed + prompt_instance,
            },
            prompt_text=record["prompt_text"],
            gt=record["answer"],
            max_tokens=self.max_tokens,
            meta={
                "dataset_id": record["id"],
                "dataset_path": self.dataset_path,
            },
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "epoch": self.epoch,
            "order": list(self.order),
            "total_yielded": self.total_yielded,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        self.position = int(state_dict.get("position", 0))
        self.epoch = int(state_dict.get("epoch", 0))
        self.total_yielded = int(state_dict.get("total_yielded", 0))
        loaded_order = state_dict.get("order")
        if isinstance(loaded_order, list) and len(loaded_order) == len(self.prompt_records):
            self.order = [int(index) for index in loaded_order]
        else:
            self._refresh_order()


class PortableMathPromptDataConfig(DataConfig):
    dataset_path: str = _portable_dataset_path()
    """Repo-local JSONL dataset for the portable boxed-math smoke test."""

    shuffle: bool = True
    """Shuffle prompts deterministically between passes through the tiny dataset."""

    seed: int = 1234
    """Base seed used for prompt ordering and per-request generation seeds."""

    samples_per_prompt: int = 4
    """Number of completions sampled for each prompt-group."""

    max_tokens: int = 96
    """Decode budget per completion."""

    temperature: float = 0.8
    """Sampling temperature for the portable rollout groups."""

    top_p: float = 0.95
    """Nucleus sampling parameter for the portable rollout groups."""

    top_k: int = -1
    """Top-k sampling parameter for the portable rollout groups."""

    build_tokenizer = Ref("..tokenizer_cfg.build_tokenizer")
    """Tokenizer builder borrowed from the experiment tokenizer config."""

    vllm_cfg = Ref("..actor_model_cfg.vllm_cfg")
    """Shared VLLM deploy config used by the trainer and generation workers."""

    def build_dataloader(self, dp_rank=0, dp_size=1):
        del dp_rank
        del dp_size

        dataset_path = Path(self.dataset_path)
        tokenizer = self.build_tokenizer()

        prompt_records = []
        with dataset_path.open("r", encoding="utf-8") as dataset_file:
            for raw_line in dataset_file:
                record = json.loads(raw_line)
                messages = [
                    {
                        "role": "user",
                        "content": (
                            f"{record['prompt']}\n"
                            "Give only the final answer and wrap it in \\boxed{...}."
                        ),
                    }
                ]
                prompt_records.append(
                    {
                        "id": record["id"],
                        "answer": str(record["answer"]).strip(),
                        "prompt_text": tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        ),
                    }
                )

        return PortableMathPromptGenerator(
            prompt_records=prompt_records,
            endpoint_getter=EndpointGetter(self.vllm_cfg.router_addr_key),
            model_name_getter=ModelNameGetter(self.vllm_cfg.model_name_template),
            sampling_params={
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
            },
            max_tokens=self.max_tokens,
            group_size=self.samples_per_prompt,
            seed=self.seed,
            shuffle=self.shuffle,
            dataset_path=str(dataset_path),
        )


class PortableQwen3TokenizerConfig(TokenizerConfig):
    tokenizer_path: str = "Qwen/Qwen3-1.7B-Base"
    """HF tokenizer identifier or local path for the portable smoke test."""

    def __init__(self):
        super().__init__()
        self.tokenizer_path = _resolve_model_path()

    def build_tokenizer(self):
        from steptronoss.tokenizer.hf_compat_tokenizer import load_hf_tokenizer

        return load_hf_tokenizer(self.tokenizer_path, trust_remote_code=True)


class PortableRLVRResourceConfig(ResourceConfig):
    def __init__(self):
        super().__init__()
        self.replica = 1
        self.gpu = 2
        self.node_type = "gpu"

        self.task_specs = {
            "trainer": TaskSpec(
                envs={
                    "ROLE": "trainer",
                    "CUDA_VISIBLE_DEVICES": "0",
                },
                is_critical=True,
                command="{TORCHRUN} {COMMAND}",
            ),
            "generator": TaskSpec(
                envs={
                    "ROLE": "generator",
                    "CUDA_VISIBLE_DEVICES": "1",
                }
            ),
            "router": TaskSpec(
                gpu=0,
                node_type="cpu",
                envs={"ROLE": "router"},
            ),
        }


class PortableRLVRVLLMDeployConfig(VLLMDeployConfig):
    model_config_path: str = "Qwen/Qwen3-1.7B-Base"
    """HF model identifier or local path for the portable smoke test."""

    router_addr_key: str = "portable_rlvr_math"
    """Redis key used to publish the portable router address."""

    def __init__(self):
        super().__init__()
        self.model_config_path = _resolve_model_path()
        self.tokenizer_path = self.model_config_path
        self.max_seq_len = 4096
        self.max_cache_size = 8
        self.vllm_tp = 1
        self.vllm_gpu_memory_utilization = 0.85
        self.vllm_max_num_batched_tokens = 2048
        self.model_name_template = "portable-dipo-{EXP_ID}"
        self.hot_path = os.path.join(_portable_artifact_root(), "hot")


class PortableRLVRVLLMRouterConfig(VLLMRouterConfig):
    router_addr_key: str = "portable_rlvr_math"
    """Redis key used by the portable router to publish its address."""


class PortableQwen3ParallelConfig(Qwen3ParallelConfig):
    def __init__(self):
        super().__init__()
        self.tensor_model_parallel_size = 1
        self.pipeline_model_parallel_size = 1
        self.virtual_pipeline_model_parallel_size = 1
        self.context_parallel_size = 1
        self.expert_model_parallel_size = 1
        self.expert_tensor_parallel_size = 1


class PortableRLVRActorModelConfig(ActorModelConfig, Qwen3_1p7BConfig):
    parallel_cfg = PortableQwen3ParallelConfig
    vllm_cfg = PortableRLVRVLLMDeployConfig


class PortableActorGradManagerConfig(RLVRActorGradManagerConfig):
    main_params_init_device: str = "cpu"
    """Create fp32 master parameters on CPU so the portable actor fits on 24 GB GPUs."""

    clip_grad: float = 0.0
    """Skip GPU-only grad clipping in the portable CPU-optimizer path."""

    log_num_zeros_in_grad: bool = False
    """Skip grad-zero counting because the portable master gradients stay on CPU."""


class PortableFlowControllerConfig(DiPOFlowConfig):
    def __init__(self):
        super().__init__()
        self.async_strategy = "on-policy"
        self.prompt_per_iter = 4
        self.max_concurrent_genables = 4


class PortableDiPOTrainerConfig(DiPOTrainerConfig):
    flow_cfg = PortableFlowControllerConfig


class Exp(DiPOExp):
    resource_cfg: PortableRLVRResourceConfig = PortableRLVRResourceConfig
    vllm_router_cfg: PortableRLVRVLLMRouterConfig = PortableRLVRVLLMRouterConfig

    tokenizer_cfg: PortableQwen3TokenizerConfig = PortableQwen3TokenizerConfig
    data_cfg: PortableMathPromptDataConfig = PortableMathPromptDataConfig

    actor_model_cfg: PortableRLVRActorModelConfig = PortableRLVRActorModelConfig
    actor_grad_manager_cfg: PortableActorGradManagerConfig = PortableActorGradManagerConfig
    actor_scheduler_cfg: ConstantSchedulerConfig = ConstantSchedulerConfig

    checkpoint_cfg: DiPOCheckpointCfg = DiPOCheckpointCfg
    trainer_cfg: PortableDiPOTrainerConfig = PortableDiPOTrainerConfig
    metric_cfg: DiPOMetricConfig = DiPOMetricConfig
    profiler_cfg: ProfilerConfig = ProfilerConfig

    def __init__(self):
        super().__init__()

        artifact_root = _portable_artifact_root()
        model_path = _resolve_model_path()

        self.log_dir = os.path.join(artifact_root, "tensorboard")
        self.suffix = os.environ.get("STEPTRON_RUN_NAME", "portable_smoke")

        self.data_cfg.samples_per_prompt = 4
        self.data_cfg.max_tokens = 96

        self.trainer_cfg.train_iters = 4
        self.trainer_cfg.global_seq_length = 768
        self.trainer_cfg.group_size = self.data_cfg.samples_per_prompt
        self.trainer_cfg.fix_iters = 1
        self.trainer_cfg.actor_epoch = 1
        self.trainer_cfg.alpha = 1.0
        self.trainer_cfg.queue_num_batches = 2
        self.trainer_cfg.min_queue_size = 16
        self.trainer_cfg.offload_data = True
        self.trainer_cfg.offload_optimizer_state = True
        self.trainer_cfg.flow_cfg.prompt_per_iter = 4
        self.trainer_cfg.flow_cfg.max_concurrent_genables = 4

        self.actor_model_cfg.vllm_cfg.model_config_path = model_path
        self.actor_model_cfg.vllm_cfg.tokenizer_path = model_path
        self.actor_model_cfg.vllm_cfg.hot_path = os.path.join(artifact_root, "hot")

        self.checkpoint_cfg.actor.load_safetensors = model_path
        self.checkpoint_cfg.save_path = os.path.join(artifact_root, "checkpoints")
        self.checkpoint_cfg.save_interval = 2

    def entrypoint(self):
        role = os.environ.get("ROLE", "trainer")
        if role == "router":
            self.vllm_router_cfg.run()
            return
        if role == "generator":
            self.actor_model_cfg.vllm_cfg.run_as_worker()
            return
        if role == "trainer":
            import importlib.util

            from steptronoss.utils.optimizable import set_optimization

            if importlib.util.find_spec("flash_attn") is not None:
                set_optimization(AttentionCore="flash-attn")
            self.train()
            return
        raise ValueError(f"Unknown ROLE: {role}")


if __name__ == "__main__":
    Exp().entrypoint()
