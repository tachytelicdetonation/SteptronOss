import os
import re
from typing import Any

from configurize import Ref

from playground.rlvr.multi_sample_trainable import MultiSampleTrainable
from playground.rlvr.qwen3_1p5b_rlvr_math import (
    Qwen3TokenizerConfig,
    RLVRActorGradManagerConfig,
    RLVRActorModelConfig,
    TinyRLVRResourceConfig,
    TinyRLVRVLLMRouterConfig,
)
from steptronoss.data.nextable import Nextable
from steptronoss.exp.base_exp import DataConfig, ProfilerConfig
from steptronoss.exp.dipo import (
    BinaryRewardAdapterConfig,
    DiPOCheckpointCfg,
    DiPOExp,
    DiPOMetricConfig,
    DiPOTrainerConfig,
)
from steptronoss.exp.lr_schedulers import ConstantSchedulerConfig
from steptronoss.generation.base_generatable import EndpointGetter, ModelNameGetter


class BoxedMathDiPOTrainable(MultiSampleTrainable):
    def __init__(
        self,
        *,
        prompt_text: str,
        gt: str,
        endpoint_getter,
        model_name_getter,
        sampling_params: dict[str, Any],
        max_tokens: int,
        group_size: int,
        meta: dict[str, Any] | None = None,
    ):
        super().__init__(
            prompt_text=prompt_text,
            endpoint_getter=endpoint_getter,
            model_name_getter=model_name_getter,
            sampling_params=sampling_params,
            max_tokens=max_tokens,
            group_size=group_size,
            meta=meta,
        )
        self.gt = gt

    @staticmethod
    def _extract_boxed(answer: str) -> str:
        matches = re.findall(r"\\boxed\{([^}]*)\}", answer)
        if not matches:
            return ""
        return matches[-1].strip()

    def score_response(self, decoded_text: str, *, finish_reason: str, choice: dict[str, Any]) -> float:
        if finish_reason == "length":
            return 0.0
        predicted = self._extract_boxed(decoded_text)
        return 1.0 if predicted == self.gt.strip() else 0.0


class MathDiPOGenerator(Nextable):
    def __init__(
        self,
        *,
        endpoint_getter,
        model_name_getter,
        prompt_text: str,
        gt: str,
        max_tokens: int,
        group_size: int,
    ):
        super().__init__()
        self.endpoint_getter = endpoint_getter
        self.model_name_getter = model_name_getter
        self.prompt_text = prompt_text
        self.gt = gt
        self.max_tokens = max_tokens
        self.group_size = group_size
        self.request_index = 0

    def __next__(self):
        request_index = self.request_index
        self.request_index += 1
        return BoxedMathDiPOTrainable(
            endpoint_getter=self.endpoint_getter,
            model_name_getter=self.model_name_getter,
            sampling_params={},
            prompt_text=self.prompt_text,
            gt=self.gt,
            max_tokens=self.max_tokens,
            group_size=self.group_size,
            meta={
                "dataset_id": "boxed_math_demo",
                "request_index": request_index,
            },
        )

    def state_dict(self):
        return {"request_index": self.request_index}

    def load_state_dict(self, state_dict):
        if state_dict:
            self.request_index = int(state_dict.get("request_index", 0))
        return None


class MathDiPOPromptDataConfig(DataConfig):
    build_tokenizer = Ref("..tokenizer_cfg.build_tokenizer")
    vllm_cfg = Ref("..actor_model_cfg.vllm_cfg")
    group_size = Ref("..trainer_cfg.group_size")

    def build_dataloader(self, dp_rank=0, dp_size=1):
        endpoint_getter = EndpointGetter(self.vllm_cfg.router_addr_key)
        model_name_getter = ModelNameGetter(self.vllm_cfg.model_name_template)
        max_tokens = 1024
        tokenizer = self.build_tokenizer()
        messages = [
            {
                "role": "user",
                "content": "Please answer: how many r letters are in strawberry? Return the final answer in \\boxed{...}.",
            }
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return MathDiPOGenerator(
            endpoint_getter=endpoint_getter,
            model_name_getter=model_name_getter,
            prompt_text=prompt_text,
            gt="3",
            max_tokens=max_tokens,
            group_size=self.group_size,
        )


class MathDiPOTrainerConfig(DiPOTrainerConfig):
    reward_adapter_cfg = BinaryRewardAdapterConfig


class Exp(DiPOExp):
    resource_cfg: TinyRLVRResourceConfig = TinyRLVRResourceConfig
    vllm_router_cfg: TinyRLVRVLLMRouterConfig = TinyRLVRVLLMRouterConfig

    tokenizer_cfg: Qwen3TokenizerConfig = Qwen3TokenizerConfig
    data_cfg: MathDiPOPromptDataConfig = MathDiPOPromptDataConfig

    actor_model_cfg: RLVRActorModelConfig = RLVRActorModelConfig
    actor_grad_manager_cfg: RLVRActorGradManagerConfig = RLVRActorGradManagerConfig
    actor_scheduler_cfg: ConstantSchedulerConfig = ConstantSchedulerConfig

    checkpoint_cfg: DiPOCheckpointCfg = DiPOCheckpointCfg
    trainer_cfg: MathDiPOTrainerConfig = MathDiPOTrainerConfig
    metric_cfg: DiPOMetricConfig = DiPOMetricConfig
    profiler_cfg: ProfilerConfig = ProfilerConfig

    def __init__(self):
        super().__init__()
        self.log_dir = "/oss/logs/tensorboard_logs"

        self.trainer_cfg.train_iters = 1000
        self.trainer_cfg.global_seq_length = 4096
        self.trainer_cfg.group_size = 8
        self.trainer_cfg.fix_iters = 1
        self.trainer_cfg.flow_cfg.prompt_per_iter = 16

        self.checkpoint_cfg.actor.load_safetensors = "/oss/opensources_model/Qwen3-1.7B/"
        self.checkpoint_cfg.save_path = "/oss/checkpoints/qwen3_1p5b_dipo_math"
        self.checkpoint_cfg.save_interval = 50

    def entrypoint(self):
        role = os.environ.get("ROLE", "trainer")
        if role == "router":
            self.vllm_router_cfg.run()
            return
        if role == "generator":
            self.actor_model_cfg.vllm_cfg.run_as_worker()
            return
        if role == "trainer":
            from steptronoss.utils.optimizable import set_optimization

            set_optimization(AttentionCore="flash-attn")
            self.train()
            return
        raise ValueError(f"Unknown ROLE: {role}")


if __name__ == "__main__":
    Exp().entrypoint()
