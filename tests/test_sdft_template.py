import pytest
import torch

from steptronoss.core.trainers.sdft_trainer import (
    build_loss_token_mask,
    sample_from_logits,
    truncate_prompt_ids,
    update_ema_state_,
)
from steptronoss.data.chat_templates.self_distillation_template import SelfDistillationTemplate

pytestmark = pytest.mark.cpu


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=True, tools=None, add_generation_prompt=False):
        self.calls.append([dict(message) for message in messages])
        rendered = []
        for message in messages:
            text = "".join(part.get("value", "") for part in message.get("content", []))
            rendered.append(f"<{message['role']}>{text}</{message['role']}>")
        if add_generation_prompt:
            rendered.append("<assistant>")
        text = "".join(rendered)
        if tokenize:
            return {"input_ids": list(range(1, len(text) + 1))}
        return text


class ToyModule(torch.nn.Module):
    def __init__(self, weight_value: float, counter_value: int):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        torch.nn.init.constant_(self.proj.weight, weight_value)
        self.register_buffer("counter", torch.tensor([counter_value], dtype=torch.int64))


def test_self_distillation_template_builds_teacher_prompt_from_demo():
    tokenizer = FakeTokenizer()
    template = SelfDistillationTemplate(tokenizer=tokenizer)

    sample = {
        "conversations": [
            {"role": "system", "content": [{"type": "text", "value": "Be concise."}]},
            {"role": "user", "content": [{"type": "text", "value": "What is 2+2?"}]},
            {"role": "assistant", "content": [{"type": "text", "value": "The answer is 4."}]},
        ]
    }

    rendered = template(sample)

    teacher_messages = tokenizer.calls[1]
    teacher_prompt = teacher_messages[-1]["content"][0]["value"]

    assert "This is an example for a response to the question:" in teacher_prompt
    assert "What is 2+2?" in teacher_prompt
    assert "The answer is 4." in teacher_prompt
    assert rendered["target_completion_tokens"] > 0
    assert len(rendered["teacher_prompt_tokens"]) > len(rendered["student_prompt_tokens"])


def test_update_ema_state_updates_float_tensors_and_copies_non_float_buffers():
    student = ToyModule(weight_value=1.0, counter_value=7)
    teacher = ToyModule(weight_value=0.0, counter_value=0)

    update_ema_state_(teacher, student, alpha=0.25)

    assert torch.allclose(teacher.proj.weight, torch.full_like(teacher.proj.weight, 0.25))
    assert teacher.counter.item() == 7


def test_sample_from_logits_supports_greedy_temperature_zero():
    logits = torch.tensor([0.0, 3.0, 1.0], dtype=torch.float32)

    sampled = sample_from_logits(logits=logits, temperature=0.0, top_p=1.0, top_k=-1)

    assert sampled.item() == 1


def test_build_loss_token_mask_skips_prefix_tokens():
    mask = build_loss_token_mask(completion_len=5, num_loss_tokens_to_skip=3, device=torch.device("cpu"))

    assert mask.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]


def test_truncate_prompt_ids_keeps_rightmost_tokens():
    prompt_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    truncated = truncate_prompt_ids(prompt_ids, max_prompt_tokens=3)

    assert truncated.tolist() == [[3, 4, 5]]
