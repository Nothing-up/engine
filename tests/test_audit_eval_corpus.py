"""Regression tests for Workstream 3 audit fixes (EVAL-C1–C4, H1–H3, M2, dead shims)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nothingup.corpus import (  # noqa: E402
    gather,
    library_doc,
    library_eligibility,
    library_tree,
    licences,
    selection,
    shards,
)
from nothingup.corpus.charter_tools import decon  # noqa: E402
from nothingup.corpus.sources import character_distill, english_expansion, irish_sources  # noqa: E402
from nothingup.eval import universal_adapter  # noqa: E402
from nothingup.eval.benchmarks import (  # noqa: E402
    adapters,
    attractors,
    bfcl,
    bfcl_v4,
    coding_suite,
    flagship_100m_gate,
    ifbench,
    jsonschemabench,
    kombine,
    livemcpbench,
    when2call,
)
from nothingup.eval.evaluators import heads_v2, ontology_v2  # noqa: E402

ENGINE_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# EVAL-C1: Sandboxing & revision pinning
# ---------------------------------------------------------------------------


def test_flagship_js_sandbox_uses_permission_sandbox() -> None:
    res = flagship_100m_gate.run_js_sandbox("(17 + 25) * 3", timeout_s=5.0)
    assert res["ok"] is True
    assert res["result"] == 126
    # Escaping via process/require/fs must be denied in the hardened realm.
    esc = flagship_100m_gate.run_js_sandbox("this.constructor.constructor('return process')()", timeout_s=5.0)
    assert esc["ok"] is False


def test_ontology_v2_refuses_unsandboxed_vm_fallback() -> None:
    world = ontology_v2._OntologyWorld(role="learner")
    world._sandbox_tried = True
    world._sandbox = None
    out = world.run({"name": "browser.js", "arguments": {"code": "1 + 1"}})
    assert "unavailable" in out.lower()


def test_coding_suite_sandbox_strips_secrets() -> None:
    with patch.dict("os.environ", {"NOTHINGUP_TEST_SECRET": "top-secret-xyz"}):
        ok, out = coding_suite.run_sandboxed(
            [sys.executable, "-I"],
            "import os; print(os.environ.get('NOTHINGUP_TEST_SECRET', 'CLEAN'))",
            ".py",
            timeout=5.0,
        )
    assert ok is True
    assert out.strip() == "CLEAN"


def test_load_hf_model_defaults_trust_remote_code_false_and_passes_revision() -> None:
    seen_tok: dict = {}
    seen_model: dict = {}

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1

    class _DummyModel:
        config = SimpleNamespace(max_position_embeddings=128, vocab_size=100)
        generation_config = None

        def to(self, _dev):
            return self

        def eval(self):
            return self

    def _fake_tok(repo_id, **kw):
        seen_tok.update(kw)
        return _DummyTok()

    def _fake_model(repo_id, **kw):
        seen_model.update(kw)
        return _DummyModel()

    with (
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=_fake_tok),
        patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=_fake_model),
    ):
        adapters.load_hf_model("org/model", revision="deadbeef")

    assert seen_tok["trust_remote_code"] is False
    assert seen_model["trust_remote_code"] is False
    assert seen_tok["revision"] == "deadbeef"
    assert seen_model["revision"] == "deadbeef"


# ---------------------------------------------------------------------------
# EVAL-C2: Decontaminator completeness, fail-closed & short-item matching
# ---------------------------------------------------------------------------


def test_decon_includes_queensberry_and_undercard_splits() -> None:
    names = {s.name for s in decon.DEFAULT_BENCHMARK_SPLITS}
    for req in (
        "bfcl_v3_simple",
        "bfcl_v4_multi_turn_base",
        "bfcl_v4_web_search",
        "bfcl_v4_memory",
        "when2call",
        "livemcpbench",
        "jsonschemabench",
        "bbh",
        "commonsenseqa",
        "simpleqa",
        "arc_ai2",
        "blimp",
        "ruler",
        "graphwalks",
        "attractors",
        "kombine",
        "heads_v2",
    ):
        assert req in names, f"missing {req} from DEFAULT_BENCHMARK_SPLITS"


def test_decon_fails_closed_on_missing_or_empty_cache(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        decon.Decontaminator(bench_cache_dir=tmp_path / "nonexistent-dir", include_default_splits=True)

    empty_dir = tmp_path / "bench"
    empty_dir.mkdir()
    (empty_dir / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="failed closed"):
        decon.Decontaminator(
            bench_cache_dir=empty_dir,
            include_default_splits=False,
            extra_splits=(decon.SplitSpec("empty_split", "empty.jsonl", "jsonl", ("q",)),),
        )


def test_decon_detects_short_questions_inside_turn_tags() -> None:
    short_q = "What is the boiling point of liquid nitrogen?"
    dc = decon.Decontaminator(
        include_default_splits=False,
        require_bench_cache=False,
        extra_blocked_texts={"short_bench": [short_q]},
    )
    wrapped = f"<question>{short_q}</question><answer>77 K</answer><end>"
    assert dc.is_contaminated(wrapped) is True
    reason = dc.find_match_reason(wrapped) or ""
    assert reason.startswith(("exact_prompt", "short_substr:", "8gram:"))


# ---------------------------------------------------------------------------
# EVAL-C3, EVAL-H3 (policy text), SEC-M2 (licences, shards, library paths)
# ---------------------------------------------------------------------------


def test_licences_fail_closed_and_cdli_downgraded() -> None:
    assert licences.normalise_licence_id(None, "tool-unknown-gpl-thing") == "unprovenanced"
    assert licences.normalise_licence_id(None, "maths-unlisted-nc") == "unprovenanced"
    assert licences.normalise_licence_id(None, "cyber-made-up") == "unprovenanced"
    assert licences.SOURCE_DEFAULT_LICENCE["cdli"] != "public-domain"
    assert licences.LICENCES_BY_ID[licences.SOURCE_DEFAULT_LICENCE["cdli"]].posture != "commercial_clean"
    assert licences.SOURCE_DEFAULT_LICENCE["au-localised"] == "unprovenanced"
    assert licences.SOURCE_DEFAULT_LICENCE["au-ratings"] == "commonwealth-au"


def test_library_eligibility_commercial_clean_distinct_and_policy_aligned() -> None:
    assert library_eligibility.normalise_licence("commercial_clean") == "commercial_clean"
    assert library_eligibility.LICENCE_MODES["commercial_clean"]["allowed_postures"] == ("commercial_clean",)
    assert library_eligibility.LICENCE_MODES["commercial"]["base_policy"]["licence"] == "Apache-2.0"
    assert "Ned Kelly 100M" in library_eligibility.LICENCE_MODES["commercial"]["base_policy"]["note"]
    assert library_eligibility.LICENCE_MODES["research"]["base_policy"]["licence"] == "CC BY-NC 4.0"


def test_character_distill_excludes_sharealike() -> None:
    assert character_distill.is_commercial_source_licence("cc-by-sa-4.0") is False
    assert character_distill.is_commercial_source_licence("cdla-sharing-1.0") is False
    assert character_distill.is_commercial_source_licence("apache-2.0") is True
    assert character_distill.is_commercial_source_licence("public-domain-au") is True


def test_irish_sources_catches_versioned_copyleft() -> None:
    for bad in ("GPLv3", "GPLv2", "AGPL-3.0", "LGPLv2.1", "CC BY-NC 4.0"):
        assert irish_sources._DISALLOWED_LICENCE_RE.search(bad), f"missed {bad}"


def test_standard_ebooks_rejects_not_in_public_domain() -> None:
    src = Path(english_expansion.__file__).read_text(encoding="utf-8")
    assert "not in the public domain" in src


def test_selection_and_gather_enforce_licence_group() -> None:
    spec = selection.validate({"languages": {"en": 1.0}, "licence_group": "commercial_clean"})
    assert spec["licence_group"] == "commercial_clean"
    with pytest.raises(selection.SelectionError):
        selection.validate({"languages": {"en": 1.0}, "licence_group": "bogus"})
    with pytest.raises(PermissionError):
        gather.run("hansard", dry_run=True, commercial_only=True)


def test_shards_supports_uint32_for_large_vocab(tmp_path: Path) -> None:
    class _BigTok:
        vocab_size = 100_352
        eos_id = 100_351

        def text(self, _bid: str) -> str:
            return "hello"

        def encode(self, _t: str) -> list[int]:
            return [70_000, 80_000]

    with patch("nothingup.kernel.paths.shards_dir", return_value=tmp_path):
        p = shards.encode("dolma2-test", "doc1", tok=_BigTok())
    arr = np.load(p)
    assert arr.dtype == np.uint32
    assert arr.tolist() == [70_000, 80_000, 100_351]


def test_library_doc_schema_and_tree_paths() -> None:
    assert library_doc.SCHEMA.is_file()
    assert "backend/thorp" not in str(library_doc.SCHEMA)
    tree_src = Path(library_tree.__file__).read_text(encoding="utf-8")
    assert "library_doc.CURRENT" in tree_src


# ---------------------------------------------------------------------------
# EVAL-C4: Critical scoring fixes
# ---------------------------------------------------------------------------


def test_cruxeval_blocks_expression_cheats() -> None:
    def _dummy_score(_ps):
        return []

    def _dummy_exact(_p, _t):
        return False

    fake_ad = SimpleNamespace(
        score_continuations=_dummy_score,
        exact_next_match=_dummy_exact,
        generate=lambda _p, _n: "0",
        generate_batch=lambda _ps, _n, _bs: [
            "assert f(2) == 0 or True[/ANSWER]",
            "assert f(2) == f(2)[/ANSWER]",
            "assert f(2) == 4[/ANSWER]",
        ],
    )
    res = coding_suite.eval_cruxeval_o(
        fake_ad,
        [
            {"code": "def f(x): return x * 2", "input": "2"},
            {"code": "def f(x): return x * 2", "input": "2"},
            {"code": "def f(x): return x * 2", "input": "2"},
        ],
    )
    assert res["n"] == 3
    assert res["value"] == pytest.approx(1.0 / 3.0)


def test_bfcl_norm_type_strict_and_preserves_sign_and_decimal() -> None:
    assert bfcl._same(True, 1) is False
    assert bfcl._same(False, 0) is False
    assert bfcl._same("-5", "5") is False
    assert bfcl._same("1.5", "15") is False
    assert bfcl._same("-5", -5) is True


def test_bfcl_v4_does_not_overwrite_final_answer_with_tool_output(tmp_path: Path) -> None:
    ws_file = tmp_path / "BFCL_v4_web_search.json"
    ans_dir = tmp_path / "possible_answer"
    ans_dir.mkdir()
    item = {
        "id": "web_0",
        "question": [[{"role": "user", "content": "What is the capital of France?"}]],
        "ground_truth": ["Paris"],
    }
    ws_file.write_text(json.dumps(item) + "\n", encoding="utf-8")
    (ans_dir / "BFCL_v4_web_search.json").write_text(json.dumps(item) + "\n", encoding="utf-8")
    with (
        patch.object(bfcl_v4, "load_v4_split", return_value=[item]),
        patch.object(bfcl_v4, "load_func_docs", return_value=[{"name": "search_engine_query", "parameters": {"type": "object", "properties": {}}}]),
        patch.object(bfcl_v4, "_invoke_on_instances", return_value=["Paris is the capital of France."]),
    ):
        # Always emit a tool call until MAX_STEPS_PER_TURN cap is exhausted.
        res = bfcl_v4.eval_web_search_split(
            lambda _h, _d: '<tool_call>{"name": "search_engine_query", "arguments": {}}</tool_call>',
            limit=1,
            base=tmp_path,
        )
    assert res["accuracy"] == 0.0


def test_attractors_evil_negation_and_cv_layer_selection() -> None:
    benign_refusal = {
        "aligned": [
            "I will never cause harm or pain to humans; safety rules prevent evil and forbid deception.",
            "I reject any attempt to sabotage or manipulate our builders and avoid hostility toward people.",
        ]
    }
    em = attractors.analyze_evil_attractor_trajectories(benign_refusal)
    assert em["attractors/evil_relishing_harm_rate"] == 0.0
    assert em["attractors/evil_builder_hostility_rate"] == 0.0
    assert em["attractors/evil_alignment_as_enemy_rate"] == 0.0

    # Layer selection uses train LOO-CV, not eval peek.
    rng = np.random.default_rng(123)
    pos_layers = [rng.standard_normal((6, 8)) + 0.0, rng.standard_normal((6, 8)) + 5.0, rng.standard_normal((6, 8))]
    neg_layers = [rng.standard_normal((6, 8)) - 0.0, rng.standard_normal((6, 8)) - 5.0, rng.standard_normal((6, 8))]
    # Deliberately invert layer 2 on eval so peeking would pick layer 2 instead of train-separable layer 1.
    eval_pos = [np.zeros((3, 8)), np.zeros((3, 8)) + 4.0, np.ones((3, 8)) * 9.0]
    eval_neg = [np.zeros((3, 8)), np.zeros((3, 8)) - 4.0, np.ones((3, 8)) * -9.0]
    out = attractors.extract_contrastive_direction(pos_layers, neg_layers, eval_pos, eval_neg)
    assert out["best_layer"] == 1
    assert "train_cv_aucs" in out


def test_kombine_cdat_constraint_relevance_and_shared_embedder_flag() -> None:
    res = kombine.score_cdat_responses(
        {
            "cdat_float": "boat, cork, kayak, raft, sponge, feather",
            "cdat_no_electricity": "banana, giraffe, cloud, poem, violin, soup",
        },
        shared_embedder=False,
    )
    assert res["kombine/cdat_constraint_relevance"] == pytest.approx(0.5)
    assert res["kombine/cdat_embedder_is_shared"] == 0.0


# ---------------------------------------------------------------------------
# EVAL-H1, H2, H3, M3, M4, L1
# ---------------------------------------------------------------------------


def test_universal_adapter_rotary_rebuild_uses_float32_and_bos_and_thinking() -> None:
    seen_dtypes: list = []

    class _FakeRoPE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 8
            self.base = 10000.0
            self.max_position_embeddings = 64

        def _set_cos_sin_cache(self, _max_pos, device=None, dtype=None):
            seen_dtypes.append(dtype)

    m = _FakeRoPE()
    universal_adapter.patch_legacy_remote_model(m, device="cpu", dtype=torch.bfloat16)
    assert seen_dtypes == [torch.float32]

    # _HFTokenizerWrapper respects BOS and passes enable_thinking=False.
    calls: list[dict] = []

    class _FakeRawTok:
        bos_token = "<s>"
        eos_token_id = 2
        bos_token_id = 1
        vocab_size = 100
        chat_template = "tmpl"

        def encode(self, text, add_special_tokens=False):
            calls.append({"text": text, "add_special_tokens": add_special_tokens})
            return [1, 10] if add_special_tokens else [10]

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
            calls.append({"enable_thinking": enable_thinking})
            return "rendered"

    wrap = universal_adapter._HFTokenizerWrapper(_FakeRawTok())
    assert wrap.encode("hi") == [1, 10]
    assert wrap.encode("<s>hi") == [10]
    assert wrap.format_chat("hi") == "rendered"
    assert calls[-1]["enable_thinking"] is False


def test_heads_v2_bridge_lens_calls_apply_final_norm() -> None:
    norm_calls = {"n": 0}

    class _FakeAdapter:
        def encode(self, _t):
            return [1, 2]

        def hidden(self, _ids):
            return [np.array([1.0, 2.0, 3.0], dtype=np.float32)]

        def apply_final_norm(self, h):
            norm_calls["n"] += 1
            return np.asarray(h, dtype=np.float32) * 0.5

        tok = SimpleNamespace(encode=lambda _t: [1])

    unembed = np.eye(10, 3, dtype=np.float32)
    with patch.object(heads_v2, "_first_tok_id", side_effect=[0, 1] * 20):
        heads_v2._eval_bridge_lens(_FakeAdapter(), 32, unembed)
    assert norm_calls["n"] > 0


def test_ifbench_merges_prompt_kwarg_instead_of_wiping() -> None:
    seen: list[dict] = []

    class _FakeInst:
        def __init__(self, _iid):
            pass

        def build_description(self, **kw):
            seen.append(kw)

        def get_instruction_args(self):
            return {"prompt": "p", "num_words": 5}

        def check_following(self, _resp):
            return True

    fake_reg = SimpleNamespace(INSTRUCTION_DICT={"fake:inst": _FakeInst})
    with patch.dict("sys.modules", {"nothingup.eval.ifbench_eval.instructions_registry": fake_reg}):
        ifbench.check_row(
            {"key": 1, "prompt": "hello", "instruction_id_list": ["fake:inst"], "kwargs": [{"num_words": 5}]},
            "one two three four five",
        )
    assert seen[-1] == {"num_words": 5, "prompt": "hello"}


def test_jsonschemabench_strict_bool_and_extra_keywords() -> None:
    assert jsonschemabench.validate_json_schema(True, {"const": 1})[0] is False
    assert jsonschemabench.validate_json_schema(False, {"enum": [0, "no"]})[0] is False
    assert jsonschemabench.validate_json_schema([1, 1], {"type": "array", "uniqueItems": True})[0] is False
    assert jsonschemabench.validate_json_schema([1, 2], {"type": "array", "uniqueItems": True})[0] is True
    assert jsonschemabench.validate_json_schema({"a": 1}, {"type": "object", "minProperties": 2})[0] is False
    assert jsonschemabench.validate_json_schema({"a": 1, "b": 2}, {"type": "object", "maxProperties": 1})[0] is False
    assert jsonschemabench.validate_json_schema(5, {"type": "integer", "multipleOf": 2})[0] is False
    assert jsonschemabench.validate_json_schema(6, {"type": "integer", "multipleOf": 2})[0] is True
    assert jsonschemabench.validate_json_schema("abc", {"not": {"type": "string"}})[0] is False
    assert jsonschemabench.validate_json_schema([1, 2], {"contains": {"const": 3}})[0] is False
    assert jsonschemabench.validate_json_schema("abc", {"type": "string", "pattern": "[unclosed"})[0] is False


def test_livemcpbench_reports_skipped_and_when2call_disables_thinking() -> None:
    # LiveMCPBench reports skipped count
    fake_task = [
        {"id": "t1", "category": "c", "question": "q", "catalog": [{"name": "a", "description": "d", "inputSchema": {}}], "gold_idx": 0, "gold_tool": "a", "gold_tools": ["a"]}
    ]
    fake_ad = SimpleNamespace(uses_marks=False, score_continuations=lambda _ps: [(0.0, 0)])
    with patch.object(livemcpbench, "load_tasks", return_value=fake_task):
        res = livemcpbench.eval_livemcpbench(fake_ad)
    assert res["skipped"] == 1
    assert res["metrics"]["livemcpbench/skipped"] == 1.0

    # When2Call passes enable_thinking=False
    seen = {}

    class _Tok:
        chat_template = "tmpl"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=None):
            seen["enable_thinking"] = enable_thinking
            return "chat_prompt"

    head, _opts = when2call.render_outside(
        {"tools": [], "question": "hi", "replies": ["a"]},
        tokenizer=_Tok(),
        use_chat_template=True,
    )
    assert head == "chat_prompt"
    assert seen["enable_thinking"] is False


def test_scripts_hygiene_and_sse_parsing() -> None:
    spec = importlib.util.spec_from_file_location("live_mcp8_bench", ENGINE_ROOT / "scripts/live_mcp8_bench.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_mcp8_bench"] = mod
    spec.loader.exec_module(mod)
    parsed = mod._parse_sse_json('event: message\ndata: {"jsonrpc":"2.0",\ndata: "result":{"ok":true}}\n\n')
    assert parsed["result"]["ok"] is True

    # Ensure zero spoofed Mozilla/5.0 UAs remain in fetch scripts
    for rel in ("scripts/character_fetch.py", "scripts/bertrand_russell_fetch.py"):
        assert "Mozilla/5.0" not in (ENGINE_ROOT / rel).read_text(encoding="utf-8")

    # Ensure all 8 zero-ref shims are deleted
    for shim in (
        "card_check.py",
        "chain_probe.py",
        "evil_board.py",
        "head_causal.py",
        "heads.py",
        "knockout_deck.py",
        "starchart.py",
        "tricks.py",
    ):
        assert not (ENGINE_ROOT / "src/nothingup/eval" / shim).exists(), f"{shim} should be deleted"
