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
