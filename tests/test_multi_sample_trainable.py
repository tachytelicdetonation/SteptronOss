import asyncio

import pytest

from playground.rlvr.multi_sample_trainable import MultiSampleTrainable
from steptronoss.exp.rl import StopType

pytestmark = pytest.mark.cpu


class DummyMultiSampleTrainable(MultiSampleTrainable):
    def score_response(self, decoded_text: str, *, finish_reason: str, choice: dict[str, object]) -> float:
        del choice
        if finish_reason == "length":
            return 0.0
        return 1.0 if "correct" in decoded_text else -1.0


def test_generate_for_train_uses_top_level_prompt_ids_and_preserves_meta():
    trainable = DummyMultiSampleTrainable(
        prompt_text="Solve this.",
        endpoint_getter=lambda: "http://unused",
        model_name_getter=lambda: "unused-model",
        sampling_params={"n": 2},
        max_tokens=16,
        group_size=2,
        meta={"dataset_id": "demo"},
    )

    async def fake_generate():
        return {
            "prompt_token_ids": [11, 12],
            "choices": [
                {
                    "token_ids": [21, 22],
                    "logprobs": {"token_logprobs": [-0.1, -0.2]},
                    "finish_reason": "stop",
                    "text": "correct answer",
                },
                {
                    "token_ids": [31],
                    "logprobs": {"token_logprobs": [-0.3]},
                    "finish_reason": "length",
                    "text": "partial answer",
                },
            ],
        }

    trainable.generate = fake_generate

    trajectories = asyncio.run(trainable.generate_for_train())

    assert len(trajectories) == 2

    first, second = trajectories
    assert first.trajectory == [11, 12, 21, 22]
    assert first.raw_reward == pytest.approx(1.0)
    assert first.stop_type == StopType.STOP_STRING
    assert first.meta["dataset_id"] == "demo"
    assert first.meta["choice_index"] == 0

    assert second.trajectory == [11, 12, 31]
    assert second.raw_reward == pytest.approx(0.0)
    assert second.stop_type == StopType.MAX_LEN
    assert second.meta["choice_index"] == 1
