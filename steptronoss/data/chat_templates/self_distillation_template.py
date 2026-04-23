from __future__ import annotations

import copy
import json
from string import Template
from typing import Any

import numpy as np

from steptronoss.data.datasets.base_language_dataset import Dialog, MessageItem
from steptronoss.tokenizer.hf_compat_tokenizer import HFCompatTokenizer

DEFAULT_TEACHER_PROMPT_TEMPLATE = Template(
    """$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
"""
)


class SelfDistillationTemplate:
    def __init__(
        self,
        tokenizer: HFCompatTokenizer,
        teacher_prompt_template: Template | None = None,
    ):
        self.tokenizer = tokenizer
        self.teacher_prompt_template = teacher_prompt_template or DEFAULT_TEACHER_PROMPT_TEMPLATE

    def __call__(self, data: Dialog) -> dict[str, Any]:
        conversations = data["conversations"]
        if conversations[-1]["role"] != "assistant":
            raise ValueError("SelfDistillationTemplate expects dialogs that end with an assistant turn.")

        last_user_idx = -1
        for idx in range(len(conversations) - 1, -1, -1):
            if conversations[idx]["role"] == "user":
                last_user_idx = idx
                break
        if last_user_idx < 0:
            raise ValueError("SelfDistillationTemplate requires a user turn before the demonstration response.")

        tool_schemas = conversations[0].get("tool_schemas") if conversations else None

        student_messages = copy.deepcopy(conversations[: last_user_idx + 1])
        teacher_messages = copy.deepcopy(student_messages)
        teacher_messages[-1]["content"] = [
            {
                "type": "text",
                "value": self.teacher_prompt_template.substitute(
                    orig_content=self._message_text(student_messages[-1]),
                    output_text=self._demonstration_text(conversations[last_user_idx + 1 :]),
                ),
            }
        ]

        student_prompt_tokens = self.apply_chat_template(student_messages, tokenize=True, tools=tool_schemas)
        teacher_prompt_tokens = self.apply_chat_template(teacher_messages, tokenize=True, tools=tool_schemas)
        full_tokens = self.apply_chat_template(conversations, tokenize=True, tools=tool_schemas)

        return {
            "student_prompt_tokens": np.asarray(student_prompt_tokens, dtype=np.int32),
            "teacher_prompt_tokens": np.asarray(teacher_prompt_tokens, dtype=np.int32),
            "target_completion_tokens": max(len(full_tokens) - len(student_prompt_tokens), 1),
            "data_path": conversations[-1].get("data_path", ""),
        }

    def apply_chat_template(self, messages, tokenize=True, tools=None):
        add_generation_prompt = messages[-1]["role"] != "assistant"
        if tools:
            tokenized = self.tokenizer.apply_chat_template(
                messages,
                tokenize=tokenize,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
            )
        else:
            tokenized = self.tokenizer.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )
        if isinstance(tokenized, list):
            return tokenized
        return tokenized["input_ids"]

    def _demonstration_text(self, messages: list[MessageItem]) -> str:
        rendered = []
        multi_message = len(messages) > 1
        for message in messages:
            text = self._message_text(message).strip()
            if not text:
                continue
            if multi_message or message["role"] != "assistant":
                rendered.append(f"{message['role']}: {text}")
            else:
                rendered.append(text)
        return "\n\n".join(rendered).strip()

    @staticmethod
    def _message_text(message: MessageItem) -> str:
        parts: list[str] = []
        for part in message.get("content", []):
            if part.get("type") == "text":
                parts.append(part.get("value", ""))
            else:
                parts.append(json.dumps(part, ensure_ascii=False, sort_keys=True))

        reasoning_content = message.get("reasoning_content")
        if reasoning_content:
            parts.append(reasoning_content)

        tool_calls = message.get("tool_calls")
        if tool_calls:
            parts.append(json.dumps(tool_calls, ensure_ascii=False, sort_keys=True))

        return "\n".join(part for part in parts if part).strip()
