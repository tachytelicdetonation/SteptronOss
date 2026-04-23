import asyncio

import pytest

from playground.rlvr.simple_trainable import SimpleTrainable
from steptronoss.exp.rl import StopType

pytestmark = pytest.mark.cpu


def test_generate_for_train_returns_one_trajectory_per_choice():
    trainable = SimpleTrainable(
        prompt_text="Compute 2 + 2 and answer in \\boxed{...}.",
        gt="4",
        endpoint_getter=lambda: "http://unused",
        model_name_getter=lambda: "unused-model",
        sampling_params={"n": 2},
        max_tokens=16,
        meta={"dataset_id": "math_1"},
    )

    async def fake_generate():
        return {
            "choices": [
                {
                    "prompt_token_ids": [11, 12],
                    "token_ids": [21, 22],
                    "logprobs": {"token_logprobs": [-0.1, -0.2]},
                    "finish_reason": "stop",
                    "text": "Reasoning... \\boxed{4}",
                },
                {
                    "prompt_token_ids": [11, 12],
                    "token_ids": [31],
                    "logprobs": {"token_logprobs": [-0.3]},
                    "finish_reason": "length",
                    "text": "Reasoning without a boxed answer",
                },
            ]
        }

    trainable.generate = fake_generate

    trajectories = asyncio.run(trainable.generate_for_train())

    assert len(trajectories) == 2

    first, second = trajectories
    assert first.raw_reward == pytest.approx(1.0)
    assert first.has_rollout_logprobs is True
    assert first.stop_type == StopType.STOP_STRING
    assert first.meta["dataset_id"] == "math_1"
    assert first.meta["predicted_boxed_answer"] == "4"

    assert second.raw_reward == pytest.approx(0.0)
    assert second.has_rollout_logprobs is True
    assert second.stop_type == StopType.MAX_LEN
    assert second.meta["predicted_boxed_answer"] == ""
