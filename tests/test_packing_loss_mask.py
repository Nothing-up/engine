"""Unit tests for assistant-only loss masking with `<tools>` headers and canonical `</answer><end>` closures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nothingup.corpus import tokeniser_bpe
from nothingup.kernel.models.packing import (
    assistant_loss_mask_np,
    assistant_loss_mask_vec,
    assistant_span_ids,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TOK_PATH = WORKSPACE_ROOT / "stage1-exam" / "tokenizer"


@pytest.fixture(scope="module")
def tok():
    if not TOK_PATH.is_dir():
        pytest.skip(f"fallback tokenizer missing at {TOK_PATH}")
    return tokeniser_bpe.load_byte_bpe(str(TOK_PATH))


def _ids_for(tok, piece: str) -> int:
    ids = tok.encode(piece)
    assert len(ids) == 1, f"{piece!r} did not encode to a single token: {ids}"
    return int(ids[0])


def test_tools_header_masked_even_without_eos(tok) -> None:
    """Packed doc B starting with `<tools>` must be masked to 0.0 even if doc A omitted `<end>` and `<eos>`."""
    span_ids = assistant_span_ids(tok)
    tools_id = _ids_for(tok, "<tools>")
    q_id = _ids_for(tok, "<question>")
    a_id = _ids_for(tok, "<answer>")
    end_id = _ids_for(tok, "<end>")

    assert tools_id in span_ids["prompt_starts"]
    assert q_id in span_ids["prompt_starts"]
    assert end_id in span_ids["assistant_ends"]

    doc_a = "<question>Hi</question>\n<answer>Hello there"  # deliberately missing </answer><end><eos>
    doc_b = '<tools>\n[{"name":"calc","description":"Math","parameters":{}}]\n</tools>\n<question>2+2?</question>\n<answer>4</answer><end>'
    seq = tok.encode(doc_a + doc_b)
    arr = np.asarray([seq], dtype=np.int64)
    x, y = arr[:, :-1], arr[:, 1:]

    m_np = assistant_loss_mask_np(x, y, span_ids, fallback_all=False)
    m_vec = assistant_loss_mask_vec(x, y, span_ids, fallback_all=False)
    assert np.array_equal(m_np, m_vec)

    # Find <tools> and the second <answer>
    y_list = y[0].tolist()
    tools_pos = y_list.index(tools_id)
    second_a_pos = y_list.index(a_id, tools_pos)
    # Target <tools> itself and every token up to (but not including) <answer> must be 0.0
    assert np.all(m_vec[0, tools_pos:second_a_pos] == 0.0)
    # Predicting <answer> must be supervised (1.0)
    assert m_vec[0, second_a_pos] == 1.0


def test_canonical_tool_turn_supervises_close_and_end_masks_tool_response(tok) -> None:
    """In canonical multi-turn wire grammar, `</answer>` and `<end>` are supervised and `<tool_response>` is 0.0."""
    span_ids = assistant_span_ids(tok)
    a_close_id = _ids_for(tok, "</answer>")
    end_id = _ids_for(tok, "<end>")
    tr_open_id = _ids_for(tok, "<tool_response>")
    tr_close_id = _ids_for(tok, "</tool_response>")
    a_open_id = _ids_for(tok, "<answer>")

    doc = (
        '<tools>\n[{"name":"fx","description":"FX","parameters":{"type":"object","properties":{}}}]\n</tools>\n'
        "<question>Rate?</question>\n"
        '<answer><think>Check FX.</think><tool_call>{"name":"fx","arguments":{}}</tool_call></answer><end>\n'
        '<tool_response>{"rate":1.52}</tool_response>\n'
        "<answer>The rate is 1.52.</answer><end>"
    )
    seq = tok.encode(doc)
    arr = np.asarray([seq], dtype=np.int64)
    x, y = arr[:, :-1], arr[:, 1:]

    m_np = assistant_loss_mask_np(x, y, span_ids, fallback_all=False)
    m_vec = assistant_loss_mask_vec(x, y, span_ids, fallback_all=False)
    assert np.array_equal(m_np, m_vec)

    y_list = y[0].tolist()
    # Both </answer> and <end> targets are supervised
    for pos, tid in enumerate(y_list):
        if tid in (a_close_id, end_id):
            assert m_vec[0, pos] == 1.0, f"expected stop token {tid} at pos {pos} to be supervised"
    # Tool response span is masked out
    tr_start_pos = y_list.index(tr_open_id)
    tr_end_pos = y_list.index(tr_close_id)
    assert np.all(m_vec[0, tr_start_pos : tr_end_pos + 1] == 0.0)
    # Final <answer> token is supervised
    final_a_pos = y_list.index(a_open_id, tr_end_pos)
    assert m_vec[0, final_a_pos] == 1.0
    # Final <end> is supervised
    assert m_vec[0, len(y_list) - 1] == 1.0 and y_list[-1] == end_id


def test_mixed_window_chat_raw_code_and_tool_docs_with_eos(tok) -> None:
    """In a single packed window, unmarked raw coding docs receive full gradient (including terminating `<eos>`)
    while chat/tool docs stay assistant-only masked and cross-document `x == <eos>` positions are 0.0.
    """
    span_ids = assistant_span_ids(tok)
    assert "eos_ids" in span_ids and len(span_ids["eos_ids"]) >= 1
    eos_id = int(tok.eos_id)
    q_id = _ids_for(tok, "<question>")
    a_id = _ids_for(tok, "<answer>")
    end_id = _ids_for(tok, "<end>")
    tc_id = _ids_for(tok, "<tool_call>")
    tr_open_id = _ids_for(tok, "<tool_response>")
    tr_close_id = _ids_for(tok, "</tool_response>")

    chat_doc = tok.encode("<question>Hi?</question>\n<answer>Hello!</answer><end>")
    raw_code_doc = tok.encode("def min_coins(coins, amount):\n    return 0\n")
    tool_doc = tok.encode(
        '<tools>\n[{"name":"calc","description":"Math","parameters":{}}]\n</tools>\n'
        "<question>2+2?</question>\n"
        '<answer><tool_call>{"name":"calc","arguments":{"expr":"2+2"}}</tool_call></answer><end>\n'
        '<tool_response>{"out":4}</tool_response>\n'
        "<answer>4</answer><end>"
    )

    seq = chat_doc + [eos_id] + raw_code_doc + [eos_id] + tool_doc + [eos_id]
    arr = np.asarray([seq], dtype=np.int64)
    x, y = arr[:, :-1], arr[:, 1:]

    m_np = assistant_loss_mask_np(x, y, span_ids, fallback_all=True)
    m_vec = assistant_loss_mask_vec(x, y, span_ids, fallback_all=True)
    assert np.array_equal(m_np, m_vec)

    x_list = x[0].tolist()
    y_list = y[0].tolist()

    # Cross-doc positions where x == eos_id must ALWAYS be 0.0
    eos_x_positions = [i for i, tid in enumerate(x_list) if tid in span_ids["eos_ids"]]
    assert len(eos_x_positions) == 2
    for ep in eos_x_positions:
        assert m_vec[0, ep] == 0.0

    # Chat doc: question masked to 0.0, <answer>...<end> supervised to 1.0
    raw_start = eos_x_positions[0] + 1
    raw_end = eos_x_positions[1]
    chat_q_pos = x_list.index(q_id)
    chat_a_pos = y_list.index(a_id)
    chat_end_pos = y_list.index(end_id)
    assert np.all(m_vec[0, chat_q_pos:chat_a_pos] == 0.0)
    assert np.all(m_vec[0, chat_a_pos : chat_end_pos + 1] == 1.0)

    # Raw coding doc: ENTIRE segment [raw_start, raw_end) including terminating y == <eos> is 1.0
    assert y_list[raw_end - 1] == eos_id
    assert np.all(m_vec[0, raw_start:raw_end] == 1.0)

    # Tool doc: <tool_call> and final <answer> are 1.0, <tool_response> is 0.0
    tool_start = eos_x_positions[1] + 1
    tc_pos = y_list.index(tc_id, tool_start)
    tr_open_pos = y_list.index(tr_open_id, tool_start)
    tr_close_pos = y_list.index(tr_close_id, tool_start)
    final_a_pos = y_list.index(a_id, tr_close_pos)
    assert m_vec[0, tc_pos] == 1.0
    assert np.all(m_vec[0, tr_open_pos : tr_close_pos + 1] == 0.0)
    assert m_vec[0, final_a_pos] == 1.0


def test_assistant_loss_mask_vec_bit_exact_random_mixed_windows() -> None:
    """Randomized mixed chat + raw-code + tool-response windows match bit-exact between np and vec."""
    rng = np.random.default_rng(2026)
    EOS, Q, TOOLS, A, THINK, END, TC, TR_O, TR_C = 0, 1, 2, 3, 4, 5, 6, 7, 8
    span_ids = {
        "assistant_starts": {A, THINK, TC},
        "prompt_starts": {Q, TOOLS},
        "tool_resp_starts": {TR_O},
        "assistant_ends": {END, EOS},
        "tool_resp_ends": {TR_C},
        "eos_ids": {EOS},
    }

    rows: list[list[int]] = []
    for _ in range(16):
        seq: list[int] = []
        while len(seq) < 121:
            kind = int(rng.integers(0, 4))
            body = rng.integers(10, 50, size=int(rng.integers(1, 10))).tolist()
            if kind == 0:
                seq.extend(body + [EOS])  # raw code doc
            elif kind == 1:
                seq.extend([Q] + body[:3] + [A] + body + [END, EOS])  # chat doc
            elif kind == 2:
                seq.extend([TOOLS] + body[:2] + [Q] + body[:2] + [TC] + body[:2] + [END, TR_O] + body[:3] + [TR_C, A] + body[:2] + [END, EOS])
            else:
                seq.extend([EOS])  # consecutive EOS delimiter
        rows.append(seq[:121])

    arr = np.asarray(rows, dtype=np.int64)
    x, y = arr[:, :-1], arr[:, 1:]
    for fb in (True, False):
        m_np = assistant_loss_mask_np(x, y, span_ids, fallback_all=fb)
        m_vec = assistant_loss_mask_vec(x, y, span_ids, fallback_all=fb)
        assert np.array_equal(m_np, m_vec)
        if fb:
            assert np.all(m_vec[x == EOS] == 0.0)

    # Legacy caller without eos_ids preserves window-level fallback_all behavior
    legacy_ids = {k: v for k, v in span_ids.items() if k != "eos_ids"}
    assert np.array_equal(
        assistant_loss_mask_np(x, y, legacy_ids, fallback_all=True),
        assistant_loss_mask_vec(x, y, legacy_ids, fallback_all=True),
    )
    # Empty sequence safety
    empty = np.zeros((2, 0), dtype=np.int64)
    assert assistant_loss_mask_np(empty, empty, span_ids).shape == (2, 0)
    assert assistant_loss_mask_vec(empty, empty, span_ids).shape == (2, 0)
