import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from steptronoss.exp.rl import EnvTrajectory, StopType
from steptronoss.generation.base_generatable import TrainableItem


class MultiSampleTrainable(TrainableItem, ABC):
    """Reusable DiPO trainable that requests `group_size` completions per prompt."""

    def __init__(
        self,
        *,
        prompt_text: str,
        endpoint_getter: Callable[[], str],
        model_name_getter: Callable[[], str],
        sampling_params: dict[str, Any],
        max_tokens: int,
        group_size: int,
        meta: dict[str, Any] | None = None,
    ):
        super().__init__(meta=meta)
        self.prompt_text = prompt_text
        self.endpoint_getter = endpoint_getter
        self.model_name_getter = model_name_getter
        self.max_tokens = max_tokens
        self.group_size = group_size
        self.sampling_params = {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": max_tokens,
            "n": group_size,
        }
        self.sampling_params.update(sampling_params)
        self.sampling_params["n"] = group_size

    async def generate(self) -> dict[str, Any]:
        import aiohttp

        payload = {
            "model": self.model_name,
            "prompt": self.prompt_text,
            "return_token_ids": True,
            "logprobs": 1,
            "n": self.group_size,
        }
        payload.update(self.sampling_params)

        async with aiohttp.request(
            method="POST",
            url=f"{self.endpoint}/v1/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=7200.0),
        ) as response:
            response = await response.json()
        if "choices" not in response:
            raise ValueError(f"Unexpected vLLM response: {response}")
        return response

    def fingerprint(self) -> str:
        payload = {
            "genable_type": type(self).__name__,
            "prompt": self.prompt_text,
            "sampling_params": self.sampling_params,
            "group_size": self.group_size,
        }
        serialized_payload = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(serialized_payload.encode("utf-8")).hexdigest()
        return f"{type(self).__name__}:v1:{digest}"

    async def generate_for_train(self):
        response = await self.generate()
        choices = response["choices"]
        if len(choices) != self.group_size:
            raise ValueError(
                f"Expected {self.group_size} completions for DiPO group sampling, got {len(choices)} completions."
            )

        trajectories: list[EnvTrajectory] = []
        for choice_index, choice in enumerate(choices):
            prompt_ids = choice.get("prompt_token_ids") or response.get("prompt_token_ids")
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

            raw_reward = float(self.score_response(decoded_text, finish_reason=finish_reason, choice=choice))
            trajectory = prompt_ids + decode_ids
            is_gen_mask = [0] * len(prompt_ids) + [1] * len(decode_ids)
            stop_type = StopType.MAX_LEN if finish_reason == "length" else StopType.STOP_STRING
            trajectories.append(
                EnvTrajectory(
                    trajectory=trajectory,
                    logprobs=token_logprobs,
                    is_gen_mask=is_gen_mask,
                    meta={
                        **self.meta,
                        "prompt_text": self.prompt_text,
                        "choice_index": choice_index,
                    },
                    raw_reward=raw_reward,
                    has_rollout_logprobs=token_logprobs is not None,
                    stop_type=stop_type,
                )
            )
        return trajectories

    @property
    def model_name(self) -> str:
        return self.model_name_getter()

    @property
    def endpoint(self) -> str:
        return self.endpoint_getter()

    @abstractmethod
    def score_response(self, decoded_text: str, *, finish_reason: str, choice: dict[str, Any]) -> float:
        pass
