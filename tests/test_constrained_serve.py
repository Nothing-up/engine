from __future__ import annotations

import threading

import pytest

torch = pytest.importorskip("torch")

from nothingup.eval.constrained import ToolCallGrammarProcessor  # noqa: E402


class _CharTok:
    def __init__(self):
        self._p2i = {
            "<tool_call>": 1,
            "</tool_call>": 2,
            "<end>": 3,
        }
        self._i2p = {v: k for k, v in self._p2i.items()}
        self._next = 10

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            hit = False
            for p, tid in self._p2i.items():
                if text.startswith(p, i):
                    out.append(tid)
                    i += len(p)
                    hit = True
                    break
            if not hit:
                ch = text[i]
                if ch not in self._p2i:
                    self._p2i[ch] = self._next
                    self._i2p[self._next] = ch
                    self._next += 1
                out.append(self._p2i[ch])
                i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self._i2p.get(int(i), "") for i in ids)

    def id_to_piece(self, tid: int) -> str:
        return self._i2p.get(int(tid), "")


def test_tool_call_grammar_processor_schema_strictness():
    tok = _CharTok()
    schemas = {
        "weather.get": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
            "required": ["city"],
        }
    }
    proc = ToolCallGrammarProcessor(tok, ("weather.get",), tool_schemas=schemas)

    # Missing required key
    assert not proc._is_complete_valid_call(
        '{"name":"weather.get","arguments":{}}', ("weather.get",), schemas
    )
    # Extra undeclared key
    assert not proc._is_complete_valid_call(
        '{"name":"weather.get","arguments":{"city":"Brisbane","extra":1}}', ("weather.get",), schemas
    )
    # Valid call passes
    assert proc._is_complete_valid_call(
        '{"name":"weather.get","arguments":{"city":"Brisbane"}}', ("weather.get",), schemas
    )
    # Backward compatibility: without schemas, any dict arguments are allowed
    assert proc._is_complete_valid_call(
        '{"name":"weather.get","arguments":{"anything":123}}', ("weather.get",)
    )

    # Logits mask forces </tool_call> once complete valid call closes
    seq = tok.encode('<tool_call>{"name":"weather.get","arguments":{"city":"Brisbane"}}')
    logits = torch.full((1, 256), 1.0)
    close_id = tok.encode("</tool_call>")[0]
    logits[0, close_id] = 0.5
    masked = proc(0, [seq], logits)
    assert masked[0, close_id].item() == 0.5
    assert torch.isneginf(masked[0, 0])

    # Blocks </tool_call> when extra undeclared key is present
    bad_seq = tok.encode('<tool_call>{"name":"weather.get","arguments":{"city":"Brisbane","bad":1}}')
    logits2 = torch.full((1, 256), 1.0)
    masked2 = proc(0, [bad_seq], logits2)
    assert torch.isneginf(masked2[0, close_id])


def test_serve_flagship_wires_constrained_tools(monkeypatch):
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import serve_flagship

    tok = _CharTok()
    ship = object.__new__(serve_flagship.Flagship)
    ship.torch = torch
    ship.tok = tok
    ship.window = 128
    ship.lock = threading.Lock()
    ship.stop_ids = {tok.encode("<end>")[0]}

    # Fake model always prefers </tool_call> immediately when invalid (before grammar masks it)
    # and prefers 'x' otherwise -> grammar should block </tool_call> on empty body.
    close_id = tok.encode("</tool_call>")[0]
    open_id = tok.encode("<tool_call>")[0]

    class _DummyModel:
        device = torch.device("cpu")

        def __call__(self, inp):
            seq = inp[0].tolist()
            out = torch.full((1, 1, 256), -10.0)
            if open_id not in seq:
                out[0, 0, open_id] = 10.0
            else:
                out[0, 0, close_id] = 10.0
                out[0, 0, tok.encode("{")[0]] = 5.0
            return out

    ship.model = _DummyModel()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "docs__search",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            },
        }
    ]
    # Ensure '{' and all required chars are in tokenizer vocab
    tok.encode('{"name":"docs.search","arguments":{"q":"a"}}')

    out_ids = list(
        ship.generate(
            "hi",
            max_tokens=3,
            temperature=0.0,
            top_p=1.0,
            min_p=0.0,
            repeat_penalty=1.0,
            stop_flag=threading.Event(),
            tools=tools,
            constrained_tools=True,
        )
    )
    assert out_ids[0] == open_id
    # Constrained grammar MUST block closing an empty <tool_call> immediately!
    assert out_ids[1] != close_id

    # With constrained_tools=False, raw model emits </tool_call> immediately.
    unconstrained = list(
        ship.generate(
            "hi",
            max_tokens=3,
            temperature=0.0,
            top_p=1.0,
            min_p=0.0,
            repeat_penalty=1.0,
            stop_flag=threading.Event(),
            tools=tools,
            constrained_tools=False,
        )
    )
    assert unconstrained[1] == close_id
