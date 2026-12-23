"""Unit tests for outside HF instruct `chat_template` parity in eval adapters."""

from __future__ import annotations

import json
from typing import Any

from nothingup.eval.benchmarks import adapters, bfcl_v4, multi_if


class _FakeInstructTokenizer:
    chat_template = "chatml"
    bos_token = "<|startoftext|>"

    def __init__(self, *, reject_system: bool = False, reject_tools: bool = False, reject_tool_role: bool = False, ignore_tools: bool = False) -> None:
        self.ignore_tools = ignore_tools
        self.reject_system = reject_system
        self.reject_tools = reject_tools
        self.reject_tool_role = reject_tool_role
        self.calls: list[tuple[list[dict[str, Any]], Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        if tools and self.reject_tools:
            raise TypeError("tools not supported")
        if self.reject_system and any(m.get("role") == "system" for m in messages):
            raise ValueError("system role not supported")
        if self.reject_tool_role and any(m.get("role") == "tool" for m in messages):
            raise ValueError("tool role not supported")
        self.calls.append((messages, tools))
        parts = [self.bos_token]
        if tools and not self.ignore_tools:
            parts.append(f"<|tools|>{len(tools)}{json.dumps(tools)}")  # a real template writes the definitions out
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return ([999] if add_special_tokens else []) + [ord(c) for c in text[:8]]


class _FakeBaseTokenizer:
    chat_template = None
    bos_token = "<bos>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return ([999] if add_special_tokens else []) + [ord(c) for c in text[:8]]


def _adapter_with_tok(tok: Any) -> tuple[adapters.ModelAdapter, list[str]]:
    seen_prompts: list[str] = []

    def _gen(prompt: str, _max_new: int) -> str:
        seen_prompts.append(prompt)
        return "ok"

    ad = adapters.ModelAdapter(
        name="fake",
        context=2048,
        score_continuations=lambda pairs: [(-1.0, 1) for _ in pairs],
        exact_next_match=lambda _p, _t: False,
        generate=_gen,
        uses_marks=False,
        raw_tokeniser=tok,
    )
    return ad, seen_prompts


def test_format_chat_messages_uses_native_template_and_fallbacks() -> None:
    # Instruct tokenizer with full native support
    tok = _FakeInstructTokenizer()
    rendered = adapters.format_chat_messages(
        tok,
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        tools=[{"name": "ping"}],
    )
    assert rendered is not None
    assert "<|startoftext|>" in rendered
    assert "<|tools|>1" in rendered
    assert "<|im_start|>assistant\n" in rendered

    # Fallback when template rejects tools=, system role, and tool role
    tok_strict = _FakeInstructTokenizer(reject_system=True, reject_tools=True, reject_tool_role=True)
    rendered_strict = adapters.format_chat_messages(
        tok_strict,
        [
            {"role": "system", "content": "Rule 1"},
            {"role": "user", "content": "Run ping"},
            {"role": "assistant", "content": "calling"},
            {"role": "tool", "content": "pong"},
        ],
        tools=[{"name": "ping"}],
    )
    assert rendered_strict is not None
    assert "List of tools:" in rendered_strict
    assert "Tool response: pong" in rendered_strict
    assert "<|im_start|>system" not in rendered_strict

    # Base model without chat_template returns None
    assert adapters.format_chat_messages(_FakeBaseTokenizer(), [{"role": "user", "content": "Hi"}]) is None


def test_tools_reach_a_model_whose_template_ignores_them() -> None:
    # SmolLM2 and Gemma 3 take `tools=` and drop it. The conversation naming the tool must not hide that.
    tools = [{"name": "ls", "description": "List a folder"}]
    first = [{"role": "user", "content": "Run ls for me"}]
    later = [*first, {"role": "assistant", "content": "[ls()]"}, {"role": "tool", "name": "ls", "content": "a.txt"}]
    for messages in (first, later):
        rendered = adapters.format_chat_messages(_FakeInstructTokenizer(ignore_tools=True), messages, tools=tools)
        assert rendered is not None and "List of tools:" in rendered and "List a folder" in rendered


def test_encode_respecting_bos_avoids_double_bos() -> None:
    tok = _FakeInstructTokenizer()
    assert adapters._encode_respecting_bos(tok, "<|startoftext|><|im_start|>user")[0] != 999
    assert adapters._encode_respecting_bos(tok, "plain prompt")[0] == 999


def test_multi_if_and_bfcl_v4_use_chat_template_for_instruct_and_fallback_for_base() -> None:
    msgs_mif = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
    ]
    ad_inst, prompts_inst = _adapter_with_tok(_FakeInstructTokenizer())
    multi_if.make_adapter_chat_fn(ad_inst)(msgs_mif)
    assert prompts_inst[-1].startswith("<|startoftext|><|im_start|>user\nTurn 1")
    assert "User: Turn 1" not in prompts_inst[-1]

    ad_base, prompts_base = _adapter_with_tok(_FakeBaseTokenizer())
    multi_if.make_adapter_chat_fn(ad_base)(msgs_mif)
    assert "User: Turn 1" in prompts_base[-1]
    assert prompts_base[-1].endswith("Assistant:")

    # BFCL v4 / Tau2 adapter chat fn
    fns = [{"name": "get_weather", "parameters": {"type": "object"}}]
    bfcl_v4.make_adapter_chat_fn(ad_inst)([{"role": "user", "content": "Weather?"}], fns)
    assert prompts_inst[-1].startswith("<|startoftext|><|tools|>1")

    bfcl_v4.make_adapter_chat_fn(ad_base)([{"role": "user", "content": "Weather?"}], fns)
    assert "List of tools:" in prompts_base[-1]
    assert prompts_base[-1].endswith("Assistant:")
