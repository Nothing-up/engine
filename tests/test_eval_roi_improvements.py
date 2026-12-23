"""Unit & contract tests for the 7 eval ROI and folder-structure improvements."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

from nothingup.eval import bfcl as bfcl_alias
from nothingup.eval import coding_suite as coding_alias
from nothingup.eval import industry_suite as industry_alias
from nothingup.eval import when2call as when2call_alias
from nothingup.eval.benchmarks import bfcl, coding_suite, industry_suite, registry, when2call
from nothingup.eval.evaluators import bfcl as bfcl_eval

# ---------------------------------------------------------------------------
# 1. BFCL JSON tag-stripping fix & VERSION = 3
# ---------------------------------------------------------------------------


def test_bfcl_evaluator_version_bumped() -> None:
    assert bfcl_eval.VERSION == 3


def test_bfcl_parse_call_formats_and_roundtrip() -> None:
    # Tagged <tool_call>...</tool_call>
    tagged = '<tool_call>{"name": "weather.get", "arguments": {"city": "Brisbane"}}</tool_call>'
    assert bfcl.parse_call(tagged) == {"name": "weather.get", "args": {"city": "Brisbane"}}

    # Bare JSON (what _calls_in returns after stripping tags)
    bare = '{"name": "weather.get", "arguments": {"city": "Perth"}}'
    assert bfcl.parse_call(bare) == {"name": "weather.get", "args": {"city": "Perth"}}

    # End-to-end _calls_in -> parse_call round-trip
    extracted = bfcl_eval._calls_in(f"<answer>{tagged}</answer>")
    assert extracted == ['{"name": "weather.get", "arguments": {"city": "Brisbane"}}']
    assert bfcl.parse_call(extracted[0]) == {"name": "weather.get", "args": {"city": "Brisbane"}}

    # JSON-string arguments + `function` / `args` aliases
    str_args = '{"function": "calc.add", "arguments": "{\\"a\\": 2, \\"b\\": 3}"}'
    assert bfcl.parse_call(str_args) == {"name": "calc.add", "args": {"a": 2, "b": 3}}
    args_alias = '{"name": "calc.add", "args": {"a": 4, "b": 5}}'
    assert bfcl.parse_call(args_alias) == {"name": "calc.add", "args": {"a": 4, "b": 5}}

    # Legacy Python call fallback
    assert bfcl.parse_call("spotify.play(song='Waltzing Matilda')") == {
        "name": "spotify.play",
        "args": {"song": "Waltzing Matilda"},
    }

    # Invalid JSON / non-call cases return None
    assert bfcl.parse_call("{not valid json") is None
    assert bfcl.parse_call('{"name": "calc.add", "arguments": "{bad"}') is None
    assert bfcl.parse_call('{"no_name": true}') is None
    assert bfcl.parse_call('{"name": "calc.add", "args": [1, 2]}') is None
    assert bfcl.parse_call("just plain prose") is None


def test_bfcl_ask_checks_call_close_for_parallel_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyTok:
        def encode(self, s: str) -> list[int]:
            return [ord(c) for c in s]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    outputs = iter(
        [
            '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>',
            '<tool_call>{"name": "f", "arguments": {"x": 2}}</tool_call><end>',
        ]
    )

    def fake_greedy(_model, tok, _ids, _left, _ctx, _stops):
        piece = next(outputs)
        return tok.encode(piece), False

    monkeypatch.setattr(bfcl_eval, "greedy", fake_greedy)
    out = bfcl_eval.ask(None, DummyTok(), [1], 4096, 200, parallel=2, stops=[])
    assert "<tool_response>done" in out
    assert len(bfcl_eval._calls_in(out)) == 2


# ---------------------------------------------------------------------------
# 2. When2Call render_outside chat template support
# ---------------------------------------------------------------------------


def _sample_w2c_item() -> dict:
    return {
        "tools": [{"name": "clock", "description": "Get time"}],
        "question": "What time is it?",
        "replies": ["direct", '{"name": "clock", "arguments": {}}', "clarify", "cannot"],
    }


def test_when2call_render_outside_chat_template_and_fallbacks() -> None:
    item = _sample_w2c_item()

    # No tokenizer -> plain fallback
    plain_head, plain_replies = when2call.render_outside(item)
    assert "<tool>" in plain_head
    assert plain_replies == item["replies"]

    # Base tokenizer with chat_template=None -> plain fallback
    class BaseTok:
        chat_template = None

    base_head, _ = when2call.render_outside(item, tokenizer=BaseTok())
    assert base_head == plain_head

    # Chat-templated tokenizer
    class ChatTok:
        chat_template = "mock"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False
            assert add_generation_prompt is True
            self.calls.append(messages)
            return "|".join(f"<{m['role']}>{m['content']}" for m in messages) + "|<assistant>"

    ct = ChatTok()
    chat_head, chat_replies = when2call.render_outside(item, tokenizer=ct)
    assert chat_head.startswith("<system>")
    assert chat_head.endswith("|<assistant>")
    assert "<user>" in chat_head
    assert chat_replies == item["replies"]

    # Opting out explicitly falls back to plain
    optout_head, _ = when2call.render_outside(item, tokenizer=ct, use_chat_template=False)
    assert optout_head == plain_head

    # Tokenizer that rejects system role folds into user message
    class NoSystemTok:
        chat_template = "mock-no-sys"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            if any(m["role"] == "system" for m in messages):
                raise ValueError("System role not supported")
            return f"<user>{messages[0]['content']}<model>"

    ns_head, _ = when2call.render_outside(item, tokenizer=NoSystemTok())
    assert ns_head.startswith("<user>")
    assert ns_head.endswith("<model>")
    assert "What time is it?" in ns_head


# ---------------------------------------------------------------------------
# 3. Strict use_ema checkpoint resolution
# ---------------------------------------------------------------------------


def test_checkpoint_weights_path_strict_ema(tmp_path: Path) -> None:
    ck = tmp_path / "step-100"
    ck.mkdir()
    raw = ck / "model.safetensors"
    raw.write_bytes(b"raw")

    assert industry_suite.checkpoint_weights_path(ck, use_ema=False) == raw

    with pytest.raises(FileNotFoundError, match="ema.safetensors"):
        industry_suite.checkpoint_weights_path(ck, use_ema=True)

    ema = ck / "ema.safetensors"
    ema.write_bytes(b"ema")
    assert industry_suite.checkpoint_weights_path(ck, use_ema=True) == ema


# ---------------------------------------------------------------------------
# 4. Sandboxed subprocess execution
# ---------------------------------------------------------------------------


def test_run_sandboxed_happy_path() -> None:
    ok, out = coding_suite.run_sandboxed([sys.executable, "-I"], "print('ok-42')\n", ".py", timeout=5.0)
    assert ok is True
    assert out.strip() == "ok-42"


def test_run_sandboxed_strips_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTHINGUP_PG", "postgresql://secret:pass@db/prod")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    src = (
        "import json, os\n"
        "print(json.dumps({k: os.environ.get(k) for k in ('NOTHINGUP_PG', 'OPENAI_API_KEY')}))\n"
    )
    ok, out = coding_suite.run_sandboxed([sys.executable, "-I"], src, ".py", timeout=5.0)
    assert ok is True
    seen = json.loads(out)
    assert seen == {"NOTHINGUP_PG": None, "OPENAI_API_KEY": None}


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups only")
def test_run_sandboxed_kills_runaway_process_group() -> None:
    src = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(30)'])\n"
        "time.sleep(30)\n"
    )
    t0 = time.monotonic()
    ok, out = coding_suite.run_sandboxed([sys.executable, "-I"], src, ".py", timeout=0.6)
    elapsed = time.monotonic() - t0
    assert ok is False
    assert out == ""
    assert elapsed < 5.0


@pytest.mark.skipif(os.name != "posix", reason="POSIX RLIMIT_FSIZE only")
def test_run_sandboxed_enforces_fsize_limit() -> None:
    src = (
        "with open('big.bin', 'wb') as f:\n"
        "    f.write(b'x' * (4 * 1024 * 1024))\n"
    )
    ok, _out = coding_suite.run_sandboxed(
        [sys.executable, "-I"], src, ".py", timeout=5.0, max_fsize_mb=1
    )
    assert ok is False


# ---------------------------------------------------------------------------
# 5. Batched generation helper & evaluator wiring
# ---------------------------------------------------------------------------


def test_batch_generate_order_fallback_and_evaluators() -> None:
    seen_batches: list[int] = []

    def gen_one(p: str, _max_new: int) -> str:
        return f"single:{p}"

    def gen_batch(prompts: list[str], _max_new: int, batch_size: int) -> list[str]:
        seen_batches.append(batch_size)
        return [f"batched:{p}" for p in prompts]

    dummy_score = lambda _pairs: []  # noqa: E731
    dummy_exact = lambda _p, _t: False  # noqa: E731

    adapter_fallback = industry_suite.ModelAdapter(
        name="fb",
        context=2048,
        score_continuations=dummy_score,
        exact_next_match=dummy_exact,
        generate=gen_one,
        generate_batch=None,
    )
    assert industry_suite.batch_generate(adapter_fallback, ["a", "b", "c"], 16) == [
        "single:a",
        "single:b",
        "single:c",
    ]
    assert industry_suite.batch_generate(adapter_fallback, [], 16) == []

    adapter_batched = industry_suite.ModelAdapter(
        name="bat",
        context=2048,
        score_continuations=dummy_score,
        exact_next_match=dummy_exact,
        generate=gen_one,
        generate_batch=gen_batch,
    )
    assert industry_suite.batch_generate(adapter_batched, ["x", "y", "z"], 16, batch_size=2) == [
        "batched:x",
        "batched:y",
        "batched:z",
    ]
    assert seen_batches == [2]

    # Integration with eval_gsm8k
    gsm_adapter = industry_suite.ModelAdapter(
        name="gsm",
        context=2048,
        score_continuations=dummy_score,
        exact_next_match=dummy_exact,
        generate=lambda _p, _n: "0",
        generate_batch=lambda ps, _n, _bs: [f"answer is {i + 1}" for i in range(len(ps))],
    )
    res_gsm = industry_suite.eval_gsm8k(
        gsm_adapter, [{"question": "q1", "gold": "1"}, {"question": "q2", "gold": "99"}]
    )
    assert res_gsm["n"] == 2
    assert res_gsm["value"] == pytest.approx(0.5)

    # Integration with coding_suite.eval_cruxeval_o
    crux_adapter = industry_suite.ModelAdapter(
        name="crux",
        context=2048,
        score_continuations=dummy_score,
        exact_next_match=dummy_exact,
        generate=lambda _p, _n: "0",
        generate_batch=lambda _ps, _n, _bs: ["assert f(2) == 4[/ANSWER]", "assert f(3) == 99[/ANSWER]"],
    )
    res_crux = coding_suite.eval_cruxeval_o(
        crux_adapter,
        [
            {"code": "def f(x): return x * 2", "input": "2"},
            {"code": "def f(x): return x * 2", "input": "3"},
        ],
    )
    assert res_crux["n"] == 2
    assert res_crux["value"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6 & 7. Alias shims + 48-standard registry contract
# ---------------------------------------------------------------------------


def test_alias_shims_share_module_object() -> None:
    assert bfcl_alias is bfcl
    assert coding_alias is coding_suite
    assert industry_alias is industry_suite
    assert when2call_alias is when2call


def test_registry_contract_55_benchmarks() -> None:
    eval_root = Path(registry.__file__).resolve().parent.parent
    specs = registry.INDUSTRY_BENCHMARKS
    assert len(specs) == 55

    keys = [s.key for s in specs]
    assert len(set(keys)) == 55
    assert len(registry.ALL_37_KEYS) == 37
    assert len(set(registry.ALL_37_KEYS)) == 37
    assert set(registry.ALL_37_KEYS).issubset(set(keys))

    for s in specs:
        assert registry.by_key(s.key) is s
        assert s.better in ("higher", "lower")
        assert registry.github_url(s.key).endswith(s.module)
        mod_path = eval_root / s.module
        assert mod_path.is_file(), f"Missing module file for {s.key}: {mod_path}"
        dotted = "nothingup.eval." + s.module.removesuffix(".py").replace("/", ".")
        mod = importlib.import_module(dotted)
        assert mod is not None

    assert len(registry.by_category("safety")) == 6
    assert len(registry.by_category("coding")) == 6
    assert (eval_root / "README.md").is_file()
