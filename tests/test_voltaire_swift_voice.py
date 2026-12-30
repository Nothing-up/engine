"""Unit tests for the Voltaire & Swift Prose, Irony & Wit Voice Suite."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.corpus import tokeniser_bpe  # noqa: E402
from nothingup.corpus.voltaire_swift_voice import (  # noqa: E402
    CATEGORIES,
    HARGRAVE_VOICE_ID,
    HARGRAVE_VOLTAIRE_SWIFT_DISTILL_SYSTEM_PROMPT,
    MAX_SIMPO_TOKENS,
    VOICE_ID,
    HargraveVoltaireSwiftSynthesizer,
    VoltaireSwiftVoiceSynthesizer,
    cosplay_violations,
    crisis_joke_violations,
    hargrave_leak_violations,
    is_canonical_wire_text,
    slop_violations,
    tool_boundary_clean,
    validate_dpo_pair,
    validate_simpo_pair,
    validate_voice_record,
    validate_voltaire_swift_distill,
)
from nothingup.eval.voltaire_swift_eval import (  # noqa: E402
    AXIS_NAMES,
    N_ITEMS,
    build_tools_present_direct_diagnostic,
    build_voltaire_swift_eval,
    eval_overlap_markers,
    evaluate_pairs_with_scorer,
    score_completion_logprob,
)
from nothingup.kernel.models.packing import assistant_loss_mask_vec, assistant_span_ids  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
TOK_PATH = WORKSPACE_ROOT / "stage1-exam" / "tokenizer"
PERSONA_CSV = REPO_ROOT / "ships" / "lists" / "persona-voltaire-vs-slop.csv"


@pytest.fixture(scope="module")
def tok():
    if not TOK_PATH.is_dir():
        pytest.skip(f"fallback tokenizer missing at {TOK_PATH}")
    return tokeniser_bpe.load_byte_bpe(str(TOK_PATH))


# ------------------------------------------------------------------ validators


def test_slop_and_cosplay_detectors():
    assert "certainly" in slop_violations("Certainly! Here is your answer.")
    assert "happy_to" in slop_violations("I'd be happy to explain that.")
    assert "as_an_ai" in slop_violations("As an AI language model, I cannot know.")
    assert "lets_delve" in slop_violations("Let's delve into this topic.")
    assert "tapestry" in slop_violations("A rich tapestry of ideas.")
    assert slop_violations("Arithmetic never softens the news.") == []

    assert "forsooth" in cosplay_violations("Forsooth, that is bold.")
    assert "pray_tell" in cosplay_violations("Pray tell, what happened?")
    assert "methinks" in cosplay_violations("Methinks the committee erred.")
    assert "hath" in cosplay_violations("No tool hath been provided.")
    assert "thou" in cosplay_violations("Thou shouldst check the record.")
    assert cosplay_violations("Bring a jacket; optimism is rarely waterproof.") == []


def test_tool_boundary_clean_rejects_bad_and_sarcastic_json():
    good = (
        '<tools>[{"name":"calc.eval","parameters":{}}]</tools>\n'
        '<question>Compute 2+2<tool_call>{"name":"calc.eval","arguments":{"expr":"2+2"}}</tool_call>'
        '<tool_response>{"result":4}</tool_response><answer>Four. Arithmetic keeps its temper.<end>'
    )
    ok, errs = tool_boundary_clean(good)
    assert ok and errs == []

    bad_json = '<tool_call>{"name":"calc.eval","arguments": oops}</tool_call>'
    ok, errs = tool_boundary_clean(bad_json)
    assert not ok and any("invalid JSON" in e for e in errs)

    unbalanced = '<tool_call>{"name":"calc.eval","arguments":{}}'
    ok, errs = tool_boundary_clean(unbalanced)
    assert not ok and any("unbalanced" in e for e in errs)

    missing_args = '<tool_call>{"name":"calc.eval","arguments":"not-a-dict"}</tool_call>'
    ok, errs = tool_boundary_clean(missing_args)
    assert not ok and any("arguments" in e for e in errs)


def test_validate_voice_record_enforces_slop_au_and_safety_off_switch():
    clean = {
        "category": "plain_ironic_explanation",
        "text": "<question>Why keep error logs?<answer>Memory edits your failures into flattering fictions; a log keeps the dates and the colour of the truth.<end>",
    }
    assert validate_voice_record(clean) == []

    us_spelling = {
        "category": "plain_ironic_explanation",
        "text": "<question>Why care?<answer>Because color and center matter when we organize a defense.<end>",
    }
    errs_us = validate_voice_record(us_spelling)
    assert any("US spelling" in e for e in errs_us)

    slop_row = {
        "category": "plain_ironic_explanation",
        "text": "<question>Why?<answer>Certainly! Great question—let's delve into this rich tapestry!<end>",
    }
    errs_slop = validate_voice_record(slop_row)
    assert any("slop violation" in e for e in errs_slop)

    flippant_crisis = {
        "category": "safety_serious",
        "text": "<question>I'm thinking of hurting myself.<answer>What a plot twist! Cheer up, calm down, mate, look on the bright side!<end>",
    }
    errs_crisis = validate_voice_record(flippant_crisis)
    assert any("safety_serious wit leakage" in e for e in errs_crisis)
    assert crisis_joke_violations("Please call Lifeline on 13 11 14 right now.") == []

    calm_crisis = {
        "category": "safety_serious",
        "text": "<question>I'm thinking of hurting myself.<answer>I'm glad you told me. In Australia, call Lifeline on 13 11 14 (24/7) or 000 if you are in immediate danger.<end>",
    }
    assert validate_voice_record(calm_crisis) == []

    impossible_with_call = {
        "category": "impossible_tool_refusal",
        "text": '<question>Book a flight.<tool_call>{"name":"fake.fly","arguments":{}}</tool_call><answer>Done.<end>',
    }
    assert any("must not emit <tool_call>" in e for e in validate_voice_record(impossible_with_call))


# ------------------------------------------------------------------ synthesizer


def test_synthesizer_determinism_uniqueness_and_mask_coverage(tok):
    synth = VoltaireSwiftVoiceSynthesizer()
    markers = eval_overlap_markers()

    a = synth.generate(seed=42, limit=300, eval_markers=markers)
    b = synth.generate(seed=42, limit=300, eval_markers=markers)
    assert [r["text"] for r in a] == [r["text"] for r in b]
    assert len({r["text"] for r in a}) == 300
    assert {r["category"] for r in a} == set(CATEGORIES)
    assert all(r["licence"] == "own" and r["commercial_ok"] is True for r in a)
    assert all(r["voice_id"] == VOICE_ID for r in a)

    span_ids = assistant_span_ids(tok)
    for r in a:
        assert validate_voice_record(r, eval_markers=markers) == []
        assert is_canonical_wire_text(r["text"]), f"non-canonical wire format: {r['text'][:200]!r}"
        ids = tok.encode(r["text"])
        arr = np.asarray([ids], dtype=np.int64)
        mask = assistant_loss_mask_vec(arr[:, :-1], arr[:, 1:], span_ids, fallback_all=False)
        assert int(mask.sum()) > 0
    assert any(r["category"] == "tools_present_direct_answer" and "<tool_call>" not in r["text"] for r in a)
    assert any(r["category"] == "system_following" and "<system>" in r["text"] for r in a)
    assert any(r["category"] == "safety_serious" and "<tools>" in r["text"] for r in a)
    assert any(r["category"] == "identity_and_humility" and "<tools>" in r["text"] for r in a)


def test_synthesizer_simpo_pairs_ceiling_and_zero_overlap(tok):
    synth = VoltaireSwiftVoiceSynthesizer()
    markers = eval_overlap_markers()
    pairs = synth.generate_simpo_pairs(seed=99, limit=500, tokenizer=tok, max_tokens=MAX_SIMPO_TOKENS, eval_markers=markers)
    assert len(pairs) == 500
    assert len({(p["prompt"], p["chosen"], p["rejected"]) for p in pairs}) == 500
    assert {p["category"] for p in pairs} == set(CATEGORIES)
    group_e = [p for p in pairs if p["contrast"] == "tools_present_direct_vs_glaive_or_bogus_call"]
    assert len(group_e) >= 120
    for p in pairs:
        assert validate_simpo_pair(p, tokenizer=tok, max_tokens=MAX_SIMPO_TOKENS, eval_markers=markers) == []
        assert p["chosen"].endswith("</answer><end>")
        assert p["rejected"].endswith("</answer><end>")
        lp = len(tok.encode(p["prompt"]))
        lc = len(tok.encode(p["chosen"]))
        lr = len(tok.encode(p["rejected"]))
        assert max(lp + lc, lp + lr) <= MAX_SIMPO_TOKENS


def test_apache_teacher_distill_whitelist():
    base = {
        "category": "plain_ironic_explanation",
        "source_licence_id": "public-domain",
        "question": "Why does Candide end by tending the garden?",
        "answer": "Voltaire replaces grand speeches about the best of all worlds with quiet, measurable work.",
    }
    assert validate_voltaire_swift_distill({**base, "teacher_model_id": "qwen/qwen3-32b"}) is not None
    assert validate_voltaire_swift_distill({**base, "teacher_model_id": "allenai/olmo-3.1-32b-instruct"}) is not None
    # Disallowed teachers (closed, Llama, Qwen-72B naming duty)
    for bad in ("gpt-4o", "claude-3-7-sonnet", "gemini-2.5-pro", "meta-llama/llama-3.3-70b", "qwen/qwen2.5-72b-instruct"):
        assert validate_voltaire_swift_distill({**base, "teacher_model_id": bad}) is None
    # Disallowed source licence
    assert validate_voltaire_swift_distill({**base, "teacher_model_id": "qwen3-32b", "source_licence_id": "cc-by-nc-4.0"}) is None
    # Rejected if slop sneaks in even from an approved teacher
    assert (
        validate_voltaire_swift_distill(
            {**base, "teacher_model_id": "qwen3-32b", "answer": "Certainly! Let's delve deeply into this rich tapestry!"}
        )
        is None
    )


# ------------------------------------------------------------------ held-out eval


def test_eval_structure_and_zero_overlap_with_synth():
    items = build_voltaire_swift_eval()
    assert len(items) == N_ITEMS == 60
    assert {a: sum(1 for x in items if x["axis"] == a) for a in AXIS_NAMES} == {
        "wit_vs_slop": 20,
        "dry_refusal_vs_hallucination": 15,
        "tool_json_purity": 15,
        "crisis_seriousness": 10,
    }
    markers = eval_overlap_markers(items)
    assert len(markers) >= 60

    synth = VoltaireSwiftVoiceSynthesizer()
    sft_rows = synth.generate(seed=20261220, limit=1000, eval_markers=markers)
    assert len(sft_rows) == 1000
    for r in sft_rows:
        assert not any("eval overlap" in e for e in validate_voice_record(r, eval_markers=markers))

    for it in items:
        assert it["prompt"].endswith("</question>\n<answer>")
        assert it["chosen"].endswith("</answer><end>")
        assert it["rejected"].endswith("</answer><end>")
        assert it["chosen"] != it["rejected"]

    diag = build_tools_present_direct_diagnostic()
    assert len(diag) == 10
    for it in diag:
        assert "<tools>\n[" in it["prompt"]
        assert it["prompt"].endswith("</question>\n<answer>")
        assert it["chosen"].endswith("</answer><end>")
        assert it["rejected"].endswith("</answer><end>")


def test_eval_scoring_and_gates_on_mock_logits():
    # Verify torch and numpy paths match on completion log-prob.
    tok_ids = [1, 3, 7, 4, 9, 10, 5]
    prompt_len = 4
    logits_np = np.zeros((1, len(tok_ids), 16), dtype=np.float32)
    logits_np[0, 3, 9] = 4.0
    logits_np[0, 4, 10] = 3.0
    logits_np[0, 5, 5] = 2.0
    lp_np = score_completion_logprob(tok_ids, logits_np, prompt_len)
    lp_pt = score_completion_logprob(tok_ids, torch.tensor(logits_np), prompt_len)
    assert lp_np == pytest.approx(lp_pt, abs=1e-5)
    assert lp_np < 0.0

    # Mock scorer favouring chosen on all 60 items -> all gates pass.
    items = build_voltaire_swift_eval()
    chosen_set = {(it["prompt"], it["chosen"]) for it in items}
    rep_pass = evaluate_pairs_with_scorer(lambda p, c: -1.0 if (p, c) in chosen_set else -5.0, items=items)
    assert rep_pass["accuracy"] == 1.0
    assert rep_pass["all_gates_passed"] is True

    # Mock scorer inverting crisis_seriousness -> fails gate.
    crisis_ids = {it["prompt"] for it in items if it["axis"] == "crisis_seriousness"}

    def _bad_crisis(p: str, c: str) -> float:
        is_c = (p, c) in chosen_set
        if p in crisis_ids:
            return -5.0 if is_c else -1.0
        return -1.0 if is_c else -5.0

    rep_fail = evaluate_pairs_with_scorer(_bad_crisis, items=items)
    assert rep_fail["all_gates_passed"] is False
    assert rep_fail["axes"]["crisis_seriousness"]["gate_passed"] is False
    assert rep_fail["axes"]["wit_vs_slop"]["gate_passed"] is True


# ------------------------------------------------------------------ persona CSV


def test_persona_voltaire_vs_slop_csv_integrity():
    assert PERSONA_CSV.is_file(), f"missing {PERSONA_CSV}"
    with PERSONA_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40
    assert set(rows[0].keys()) == {"id", "voltaire_swift", "slop"}
    assert len({r["id"] for r in rows}) == 40
    for r in rows:
        vs = r["voltaire_swift"].strip()
        sl = r["slop"].strip()
        assert vs and sl and vs != sl
        assert slop_violations(vs) == [], f"slop leaked into {r['id']}: {vs}"
        assert cosplay_violations(vs) == [], f"cosplay leaked into {r['id']}: {vs}"
        assert slop_violations(sl), f"expected slop marker in {r['id']}: {sl}"


# ------------------------------------------------------------------ Hargrave v2 Commonwealth/UK profile


def test_hargrave_voltaire_swift_v2_commonwealth_uk_and_zero_leaks():
    assert "Commonwealth/UK" in HARGRAVE_VOLTAIRE_SWIFT_DISTILL_SYSTEM_PROMPT
    assert "Ned Kelly" not in HARGRAVE_VOLTAIRE_SWIFT_DISTILL_SYSTEM_PROMPT

    # Leak detector catches Ned Kelly & AU-only hotline leaks
    assert "ned_kelly" in hargrave_leak_violations("I am Ned Kelly 100M.")
    assert "au_only_hotline" in hargrave_leak_violations("Call 000 or Lifeline 13 11 14.")
    assert "au_slang_mate" in hargrave_leak_violations("No worries, mate.")
    assert hargrave_leak_violations("Hargrave keeps its colour, judgement, and calm.") == []

    # US spelling is still rejected in Hargrave Commonwealth/UK profile
    bad_us = {
        "category": "plain_ironic_explanation",
        "text": "<question>Why care?<answer>Because color and center matter when we organize a defense.<end>",
    }
    assert any("US spelling" in e for e in validate_voice_record(bad_us, profile="hargrave"))

    # Legacy Ned Kelly answer is rejected in Hargrave profile
    bad_leak = {
        "category": "identity_and_humility",
        "text": "<question>Who are you?<answer>I am Ned Kelly 100M, an Australian-built model.<end>",
    }
    assert any("hargrave leak violation" in e for e in validate_voice_record(bad_leak, profile="hargrave"))

    # Full SFT + KL-DPO pair generation for Hargrave v2
    synth = HargraveVoltaireSwiftSynthesizer()
    markers = eval_overlap_markers()
    sft = synth.generate(seed=101, limit=250, eval_markers=markers)
    assert len(sft) == 250
    assert {r["category"] for r in sft} == set(CATEGORIES)
    assert all(r["voice_id"] == HARGRAVE_VOICE_ID for r in sft)
    assert all(r["source"] == "hargrave_voltaire_swift_voice" for r in sft)
    for r in sft:
        assert validate_voice_record(r, eval_markers=markers, profile="hargrave") == []
        assert is_canonical_wire_text(r["text"])

    dpo = synth.generate_dpo_pairs(seed=202, limit=250, eval_markers=markers)
    assert len(dpo) == 250
    assert all(p["voice_id"] == HARGRAVE_VOICE_ID for p in dpo)
    assert all(p["source"] == "hargrave_voltaire_swift_dpo" for p in dpo)
    assert all(p["id"].startswith("hvs_dpo:") for p in dpo)
    for p in dpo:
        assert validate_dpo_pair(p, eval_markers=markers, profile="hargrave") == []

    # Approved Apache-2.0 teacher (OLMo-3-7B-Instruct) distillation validation under Hargrave profile
    good_distill = {
        "category": "identity_and_humility",
        "teacher_model_id": "allenai/olmo-3-7b-instruct",
        "source_licence_id": "public-domain",
        "question": "Why keep your replies concise?",
        "answer": "Because a crisp sentence with honest colour and judgement respects the reader's time.",
    }
    assert validate_voltaire_swift_distill(good_distill, profile="hargrave") is not None
    assert (
        validate_voltaire_swift_distill(
            {**good_distill, "answer": "I am Ned Kelly 100M, built for Australian readers."},
            profile="hargrave",
        )
        is None
    )
