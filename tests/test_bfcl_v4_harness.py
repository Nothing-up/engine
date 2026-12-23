"""Unit tests for Workstream 0 BFCL v4 & LiveMCPBench evaluation harness fixes."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from nothingup.eval.benchmarks import adapters, bfcl, bfcl_v4, livemcpbench


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _dummy_adapter(
    *,
    uses_marks: bool = True,
    gen_fn: Any = None,
    score_fn: Any = None,
) -> adapters.ModelAdapter:
    return adapters.ModelAdapter(
        name="dummy",
        context=4096,
        score_continuations=score_fn or (lambda pairs: [(0.0, 1) for _ in pairs]),
        exact_next_match=lambda _p, _t: False,
        generate=gen_fn or (lambda _p, _n: ""),
        uses_marks=uses_marks,
    )


# ---------------------------------------------------------------------------
# 1. Versions
# ---------------------------------------------------------------------------


def test_harness_versions_bumped() -> None:
    assert bfcl_v4.VERSION == 3
    assert livemcpbench.VERSION == 2


# ---------------------------------------------------------------------------
# 2. Dotted-namespace preservation vs multi-turn method stripping
# ---------------------------------------------------------------------------


def test_extract_tool_calls_auto_namespace_handling() -> None:
    dotted_funcs = [{"name": "uber.ride", "parameters": {"properties": {"to": {"type": "string"}}}}]
    bare_funcs = [{"name": "ls", "parameters": {"properties": {"a": {"type": "boolean"}}}}]

    # Auto-preserve dotted namespace when offered functions contain `.`
    assert bfcl_v4.extract_tool_calls(
        '<tool_call>{"name": "uber.ride", "arguments": {"to": "CBD"}}</tool_call>',
        dotted_funcs,
    ) == [{"name": "uber.ride", "arguments": {"to": "CBD"}}]
    assert bfcl_v4.extract_tool_calls("uber.ride(to='CBD')", dotted_funcs) == [
        {"name": "uber.ride", "arguments": {"to": "CBD"}}
    ]

    # Auto-strip class prefix for multi-turn bare method docs
    assert bfcl_v4.extract_tool_calls(
        '<tool_call>{"name": "GorillaFileSystem.ls", "arguments": {"a": true}}</tool_call>',
        bare_funcs,
    ) == [{"name": "ls", "arguments": {"a": True}}]
    assert bfcl_v4.extract_tool_calls("GorillaFileSystem.ls(a=True)", bare_funcs) == [
        {"name": "ls", "arguments": {"a": True}}
    ]

    # Default when available_funcs is None strips namespace (backwards compatible)
    assert bfcl_v4.extract_tool_calls(
        '<tool_call>{"name": "GorillaFileSystem.ls", "arguments": {}}</tool_call>'
    ) == [{"name": "ls", "arguments": {}}]

    # Explicit overrides win over auto-detection
    assert bfcl_v4.extract_tool_calls(
        '<tool_call>{"name": "uber.ride", "arguments": {}}</tool_call>',
        dotted_funcs,
        strip_namespace=True,
    ) == [{"name": "ride", "arguments": {}}]
    assert bfcl_v4.extract_tool_calls(
        '<tool_call>{"name": "GorillaFileSystem.ls", "arguments": {}}</tool_call>',
        bare_funcs,
        strip_namespace=False,
    ) == [{"name": "GorillaFileSystem.ls", "arguments": {}}]


def test_single_turn_suites_preserve_dotted_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fn_def = {
        "name": "uber.ride",
        "description": "Book an Uber ride.",
        "parameters": {
            "type": "object",
            "properties": {"dest": {"type": "string"}},
            "required": ["dest"],
        },
    }
    for sp in bfcl.SPLITS:
        if sp == "live_simple":
            _write_jsonl(
                tmp_path / f"BFCL_v4_{sp}.json",
                [
                    {
                        "id": "live_simple_0",
                        "function": [fn_def],
                        "question": [[{"role": "user", "content": "Take me to CBD."}]],
                    }
                ],
            )
            _write_jsonl(
                tmp_path / "possible_answer" / f"BFCL_v4_{sp}.json",
                [{"id": "live_simple_0", "ground_truth": [{"uber.ride": {"dest": ["CBD"]}}]}],
            )
        else:
            _write_jsonl(
                tmp_path / f"BFCL_v4_{sp}.json",
                [{"id": f"{sp}_0", "function": [], "question": [[{"role": "user", "content": "hi"}]]}],
            )
            if sp not in bfcl.NO_CALL:
                _write_jsonl(
                    tmp_path / "possible_answer" / f"BFCL_v4_{sp}.json",
                    [{"id": f"{sp}_0", "ground_truth": [{"noop": {}}]}],
                )
    for sp in (*bfcl_v4.MULTI_TURN_SPLITS, *bfcl_v4.AGENTIC_SPLITS):
        _write_jsonl(
            tmp_path / f"BFCL_v4_{sp}.json",
            [{"id": f"{sp}_0", "question": [[{"role": "user", "content": "hi"}]], "involved_classes": []}],
        )
        _write_jsonl(
            tmp_path / "possible_answer" / f"BFCL_v4_{sp}.json",
            [{"id": f"{sp}_0", "ground_truth": []}],
        )

    monkeypatch.setattr(bfcl_v4, "eval_multi_turn_item", lambda *_a, **_k: False)

    def _chat(_msgs: list[dict[str, str]], fns: list[dict[str, Any]]) -> str:
        if fns and fns[0].get("name") == "uber.ride":
            return '<tool_call>{"name": "uber.ride", "arguments": {"dest": "CBD"}}</tool_call>'
        return "No."

    v4_metrics = bfcl_v4.evaluate_v4_suite(_chat, per_split=1, base=tmp_path)
    assert v4_metrics["bfcl_v4/live_simple"] == 1.0

    v3_metrics = bfcl_v4.evaluate_v3_suite(_chat, per_split=1, base=tmp_path)
    assert v3_metrics["bfcl_v3/live_simple"] == 1.0


# ---------------------------------------------------------------------------
# 3. make_adapter_chat_fn() uses_marks prompt framing & multi-turn preservation
# ---------------------------------------------------------------------------


def test_make_adapter_chat_fn_uses_marks_framing_and_no_end_after_tool_call() -> None:
    seen_prompts: list[str] = []
    replies = iter(
        [
            '<think>checking dir</think><tool_call>{"name": "ls", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {}}</tool_call><end>',
            '<tool_call>{"name": "ls", "arguments": {}}</tool_call><tool_response>fake</tool_response><answer>fake</answer>',
            "All done.</answer><end>",
        ]
    )

    def _gen(prompt: str, _max_new: int) -> str:
        seen_prompts.append(prompt)
        return next(replies)

    ad = _dummy_adapter(uses_marks=True, gen_fn=_gen)
    chat = bfcl_v4.make_adapter_chat_fn(ad)
    funcs = [{"name": "ls", "parameters": {"type": "object"}}]

    messages = [
        {"role": "system", "content": "Use tools carefully."},
        {"role": "user", "content": "List my files."},
        {"role": "assistant", "content": '<tool_call>{"name": "ls", "arguments": {}}</tool_call>'},
        {"role": "tool", "content": "['notes.txt']"},
        {"role": "assistant", "content": "Found notes.txt."},
        {"role": "user", "content": "List again."},
    ]

    out1 = chat(messages, funcs)
    p = seen_prompts[0]
    tools_json = json.dumps(funcs, ensure_ascii=False, separators=(",", ":"))
    assert p.startswith(f"<tools>\n{tools_json}\n</tools>\n")
    assert "<system>Use tools carefully.</system>\n" in p
    assert "<question>List my files.</question>\n<answer>" in p
    assert '<tool_call>{"name": "ls", "arguments": {}}</tool_call><tool_response>[\'notes.txt\']</tool_response>' in p
    assert '<tool_call>{"name": "ls", "arguments": {}}</tool_call><end>' not in p
    assert "Found notes.txt.<end>" in p
    assert p.endswith("<question>List again.</question>\n<answer>")

    # Multi-turn reply preservation
    assert out1 == '<tool_call>{"name": "ls", "arguments": {}}</tool_call>'
    assert "<end>" not in out1

    out2 = chat(messages[:2], funcs)
    assert out2 == '<tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {}}</tool_call>'

    out3 = chat(messages[:2], funcs)
    assert out3 == '<tool_call>{"name": "ls", "arguments": {}}</tool_call>'

    out4 = chat(messages[:2], [])
    assert out4 == "All done."
    assert not seen_prompts[-1].startswith("<tools>")


# ---------------------------------------------------------------------------
# 4. load_v4_split fails loudly on missing possible_answer + ensure_v4()
# ---------------------------------------------------------------------------


def test_load_v4_split_raises_when_possible_answer_missing(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "BFCL_v4_multi_turn_base.json",
        [{"id": "multi_turn_base_0", "question": [[{"role": "user", "content": "ls"}]]}],
    )
    with pytest.raises(FileNotFoundError, match="ensure_v4"):
        bfcl_v4.load_v4_split("multi_turn_base", limit=1, base=tmp_path)


def test_ensure_v4_downloads_all_assets_and_handles_missing_prereq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensured_roots: list[Path] = []
    fetched: list[str] = []

    monkeypatch.setattr(bfcl, "ensure", lambda base=None: ensured_roots.append(Path(base)) or Path(base))

    def _fake_fetch(url: str, local_name: str, **_kwargs: Any) -> Path:
        assert url.startswith(bfcl.BASE_URL)
        fetched.append(local_name)
        dest = tmp_path / local_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if local_name == "BFCL_v4_memory.json":
            _write_jsonl(
                dest,
                [
                    {"id": "mem_0", "scenario": "customer"},
                    {"id": "mem_1", "scenario": "custom_missing"},
                ],
            )
            return dest
        if local_name == "memory_prereq_conversation/memory_custom_missing.json":
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        dest.write_text("", encoding="utf-8")
        return dest

    monkeypatch.setattr(bfcl_v4.common, "fetch_url_file", _fake_fetch)

    out_root = bfcl_v4.ensure_v4(tmp_path)
    assert out_root == tmp_path
    assert ensured_roots == [tmp_path]
    for sp in (*bfcl_v4.MULTI_TURN_SPLITS, *bfcl_v4.AGENTIC_SPLITS):
        assert f"BFCL_v4_{sp}.json" in fetched
        assert f"possible_answer/BFCL_v4_{sp}.json" in fetched
    unique_docs = set(bfcl_v4.FUNC_DOC_FILES.values())
    assert len([f for f in fetched if f.startswith("multi_turn_func_doc/")]) == len(unique_docs)
    for doc in unique_docs:
        assert f"multi_turn_func_doc/{doc}" in fetched
    assert "memory_prereq_conversation/memory_customer.json" in fetched
    assert "memory_prereq_conversation/memory_custom_missing.json" in fetched


# ---------------------------------------------------------------------------
# 5. LiveMCPBench uses Ned Kelly native marks (and leaves HF branch untouched)
# ---------------------------------------------------------------------------


def test_livemcpbench_uses_native_marks_for_ships_and_preserves_hf_branch(tmp_path: Path) -> None:
    tasks_p = tmp_path / "tasks.json"
    tools_p = tmp_path / "tools.json"
    tasks_p.write_text(
        json.dumps(
            [
                {
                    "task_id": "t1",
                    "category": "Travel",
                    "Question": "Find parking near Melbourne Central.",
                    "Annotator Metadata": {"Tools": "1. find_parking"},
                }
            ]
        ),
        encoding="utf-8",
    )
    tools_p.write_text(
        json.dumps(
            [
                {
                    "name": "Maps",
                    "category": "Travel",
                    "tools": {
                        "maps": {
                            "tools": [
                                {"name": "find_parking", "description": "Find parking", "inputSchema": {"type": "object"}},
                                {"name": "weather_now", "description": "Weather", "inputSchema": {"type": "object"}},
                            ]
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    seen_marks_prefixes: list[str] = []
    ad_marks = _dummy_adapter(
        uses_marks=True,
        score_fn=lambda pairs: (
            seen_marks_prefixes.extend(p for p, _ in pairs)
            or [(-0.1, 1) if c.startswith("find_parking") else (-2.0, 1) for _, c in pairs]
        ),
    )
    res_marks = livemcpbench.eval_livemcpbench(ad_marks, limit=1, tasks_path=tasks_p, tools_path=tools_p)
    assert res_marks["value"] == 1.0
    assert seen_marks_prefixes
    p_marks = seen_marks_prefixes[0]
    assert p_marks.startswith("<tools>\n")
    assert "\n</tools>\n<question>Find parking near Melbourne Central.</question>\n<answer><tool_call>{\"name\":\"" in p_marks
    assert "<user>" not in p_marks
    assert "</user>" not in p_marks

    seen_hf_prefixes: list[str] = []
    ad_hf = _dummy_adapter(
        uses_marks=False,
        score_fn=lambda pairs: (
            seen_hf_prefixes.extend(p for p, _ in pairs)
            or [(-0.1, 1) if c.startswith("find_parking") else (-2.0, 1) for _, c in pairs]
        ),
    )
    livemcpbench.eval_livemcpbench(ad_hf, limit=1, tasks_path=tasks_p, tools_path=tools_p)
    p_hf = seen_hf_prefixes[0]
    assert p_hf.startswith("Available MCP tools:\n")
    assert "\nUser request: Find parking near Melbourne Central.\n" in p_hf
    assert 'Select the best first MCP tool call as JSON: {"name":"' in p_hf


# ---------------------------------------------------------------------------
# 6. Shared evaluator entrypoints (`evaluators/bfcl_v4.py` & `bfcl_v3.py`)
# ---------------------------------------------------------------------------


def test_evaluators_use_shared_marks_helpers_and_respect_per_split(monkeypatch: pytest.MonkeyPatch) -> None:
    from nothingup.eval.evaluators import EvalContext
    from nothingup.eval.evaluators import bfcl_v3 as ev_v3
    from nothingup.eval.evaluators import bfcl_v4 as ev_v4

    assert ev_v4.VERSION == bfcl_v4.VERSION
    assert ev_v3.VERSION == bfcl_v4.VERSION
    assert ev_v4._render_qwen_marks_turn is bfcl_v4.render_marks_prompt

    monkeypatch.delenv("NOTHINGUP_BFCL_V4_LIMIT", raising=False)
    monkeypatch.delenv("NOTHINGUP_BFCL_V3_LIMIT", raising=False)

    class _FakeTok:
        eos_id = 1

        def encode(self, s: str) -> list[int]:
            return [2] if s == "<end>" else [ord(c) for c in s]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    seen_prompts: list[str] = []
    raw_reply = '<think>plan</think><tool_call>{"name": "ls", "arguments": {}}</tool_call><end>'

    def _fake_greedy(_model: Any, _tok: Any, ids: list[int], *_args: Any) -> tuple[list[int], int]:
        # Strip leading eos_id
        seen_prompts.append("".join(chr(i) for i in ids[1:]))
        return [ord(c) for c in raw_reply], 0

    monkeypatch.setattr(ev_v4, "greedy", _fake_greedy)
    monkeypatch.setattr(ev_v3, "greedy", _fake_greedy)

    recorded_calls: list[tuple[str, int | None, str]] = []
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "List files."},
        {"role": "assistant", "content": '<tool_call>{"name": "ls", "arguments": {}}</tool_call>'},
        {"role": "tool", "content": "['a.txt']"},
    ]
    funcs = [{"name": "ls", "parameters": {"type": "object"}}]

    def _fake_v4_suite(chat_gen: Any, per_split: int | None = None, **_kw: Any) -> dict[str, float]:
        out = chat_gen(msgs, funcs)
        recorded_calls.append(("v4", per_split, out))
        return {"bfcl_v4/overall": 0.0}

    def _fake_v3_suite(chat_gen: Any, per_split: int | None = None, **_kw: Any) -> dict[str, float]:
        out = chat_gen(msgs, funcs)
        recorded_calls.append(("v3", per_split, out))
        return {"bfcl_v3/overall": 0.0}

    monkeypatch.setattr(bfcl_v4, "evaluate_v4_suite", _fake_v4_suite)
    monkeypatch.setattr(bfcl_v4, "evaluate_v3_suite", _fake_v3_suite)

    tok = _FakeTok()
    # Explicit per_split=0 (full split, as dock.py passes)
    ev_v4.evaluate(EvalContext(run_id="r", step=0, model=None, tokeniser=tok, context=4096, sets={}, options={"bfcl_v4": {"per_split": 0}}))
    # Explicit per_split=7 overrides limit=99
    ev_v4.evaluate(EvalContext(run_id="r", step=0, model=None, tokeniser=tok, context=4096, sets={}, options={"bfcl_v4": {"per_split": 7, "limit": 99}}))
    # Fallback to limit when per_split is absent
    ev_v4.evaluate(EvalContext(run_id="r", step=0, model=None, tokeniser=tok, context=4096, sets={}, options={"bfcl_v4": {"limit": 5}}))
    # v3 per_split=0
    ev_v3.evaluate(EvalContext(run_id="r", step=0, model=None, tokeniser=tok, context=4096, sets={}, options={"bfcl_v3": {"per_split": 0}}))

    expected_prompt = bfcl_v4.render_marks_prompt(msgs, funcs)
    expected_reply = bfcl_v4.clean_marks_reply(raw_reply)
    assert all(p == expected_prompt for p in seen_prompts)
    assert recorded_calls == [
        ("v4", 0, expected_reply),
        ("v4", 7, expected_reply),
        ("v4", 5, expected_reply),
        ("v3", 0, expected_reply),
    ]
    assert "<system>Be brief.</system>\n" in expected_prompt
    assert "<question>List files.</question>\n<answer>" in expected_prompt
    assert '<tool_call>{"name": "ls", "arguments": {}}</tool_call><end>' not in expected_prompt
    assert expected_reply == '<tool_call>{"name": "ls", "arguments": {}}</tool_call>'


# ---------------------------------------------------------------------------
# 7. FunctionGemma native `<start_function_call>` parser & OpenAI tools wrapping
# ---------------------------------------------------------------------------


def test_extract_calls_functiongemma_syntax_and_namespaces() -> None:
    single = "<start_function_call>call:calculate_triangle_area{base:10,height:5}<end_function_call>"
    assert bfcl.extract_calls(single) == [
        {"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}
    ]

    escaped = (
        "<start_function_call>call:math.factorial{number:5}<end_function_call>"
        "<start_function_call>call:send_msg{body:<escape>Hello, {world}: ok!<escape>,"
        "tags:[<escape>a<escape>,2,true],meta:{flag:false,ratio:1.5}}<end_function_call>"
    )
    assert bfcl.extract_calls(escaped, strip_namespace=False) == [
        {"name": "math.factorial", "arguments": {"number": 5}},
        {
            "name": "send_msg",
            "arguments": {
                "body": "Hello, {world}: ok!",
                "tags": ["a", 2, True],
                "meta": {"flag": False, "ratio": 1.5},
            },
        },
    ]
    assert bfcl.extract_calls(escaped, strip_namespace=True)[0]["name"] == "factorial"


def test_format_chat_messages_wraps_bare_tools_for_openai_templates() -> None:
    seen: list[Any] = []

    class _OpenAIOnlyTok:
        chat_template = "dummy"

        def apply_chat_template(self, msgs: Any, *, tools: Any = None, **_kw: Any) -> str:
            if tools is not None:
                for t in tools:
                    # Mirrors FunctionGemma / Qwen / Llama templates requiring tool['function']['name']
                    _ = t["function"]["name"]
            seen.append((msgs, tools))
            return "RENDERED_NATIVE"

    bare_tools = [{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}]
    out = adapters.format_chat_messages(_OpenAIOnlyTok(), [{"role": "user", "content": "Rain?"}], tools=bare_tools)
    assert out == "RENDERED_NATIVE"
    assert seen[0][1] == [{"type": "function", "function": bare_tools[0]}]


def test_format_chat_messages_injects_tools_when_template_silently_ignores_them() -> None:
    class _IgnoresToolsTok:
        chat_template = "dummy"

        def apply_chat_template(self, msgs: Any, *, tools: Any = None, **_kw: Any) -> str:
            del tools
            return " | ".join(f"{m['role']}:{m['content']}" for m in msgs)

    bare_tools = [{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}]
    out = adapters.format_chat_messages(_IgnoresToolsTok(), [{"role": "user", "content": "Rain?"}], tools=bare_tools)
    assert out is not None
    assert "get_weather" in out
    assert "List of tools:" in out


def test_extract_calls_strips_falcon_thinking_tag() -> None:
    raw = '<thinking>need weather</thinking><tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    assert bfcl.extract_calls(raw) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert adapters.strip_ship_thought("<thinking>plan</thinking>{\"a\": 1}") == '{"a": 1}'


def test_format_chat_messages_disables_qwen3_thinking_when_supported() -> None:
    seen_kwargs: list[dict[str, Any]] = []

    class _Qwen3ThinkingTok:
        chat_template = "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{%- endif %}"

        def apply_chat_template(self, _msgs: Any, **kw: Any) -> str:
            seen_kwargs.append(kw)
            return "RENDERED_NO_THINK"

    out = adapters.format_chat_messages(_Qwen3ThinkingTok(), [{"role": "user", "content": "Hi"}])
    assert out == "RENDERED_NO_THINK"
    assert seen_kwargs and seen_kwargs[0].get("enable_thinking") is False



