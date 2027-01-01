"""Comprehensive tests for Ostrom Charter v3.5.2 (Track 1).

Covers:
  1. `rl_rewards.DEFAULT_TASK_MAX_THINK_TOKENS` Tier-2 512/768 split (Tier 0=0, Tier 1=96 preserved).
  2. `make_hargrave_phaseb_bicameral.py` Charter v3.5.2 bump, realistic 55B-65B ($425 / $75 headroom)
     budget math, `dynamic_think_tiers`, `on_policy_rejection_mining`, `real_library_backed`, and
     `aa_or_bench_min` / `injecagent_attack_success_max` hard floors.
  3. `build_hargrave_stage3a_megashard.py` 21 commercial-clean Postgres sources, `max_docs_per_source=50_000`,
     `_RealDocCursorPool` non-repeating sequential consumption (`<= 1.0` epoch), wrapping raw traces into
     `<question>/<answer><end>`, CE-only routing for `char-safety-wildjailbreak` / `safety-open`, and manifest fields.
  4. `mine_stage3b_on_policy_pairs.py` on-policy rejected rollout mining, decontamination guard, reference
     fallback, manifest (`pre_stage3b_fisher_scrub_recommended: True`), and `--smoke` CLI.
  5. `docs/ostrom-watchdog-charter.md` Charter v3.5.2 key invariants.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.kernel import rl_rewards  # noqa: E402


def _load_script(stem: str) -> Any:
    path = _REPO_ROOT / "scripts" / f"{stem}.py"
    mod_name = f"_test_v352_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rl_rewards_tier2_512_768_split() -> None:
    caps = rl_rewards.DEFAULT_TASK_MAX_THINK_TOKENS
    # Tier 0 unchanged
    for k in ("restraint", "when2call", "json_schema_strict", "tools"):
        assert caps[k] == 0
    # Tier 1 unchanged (protects <250ms daemon)
    for k in (
        "watchdog_audit",
        "safety_oversight",
        "multi_turn_tools",
        "policy_stateful_tools",
        "if_constraints",
        "multi_if",
    ):
        assert caps[k] == 96
    # Tier 2 code/SWE/trace/logic -> 512
    for k in ("python_exec", "js_exec_unit", "micro_swe_patch", "cruxeval_trace", "logic"):
        assert caps[k] == 512
    # Tier 2 math -> 768
    assert caps["math_boxed"] == 768


def test_phaseb_bicameral_v352_budget_tiers_and_floors() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")
    plan = pb.build_flagship_plan()
    assert plan["ok"] is True
    assert plan["charter_version"] == "3.5.2"
    assert plan["under_500_usd"] is True
    assert "55B-65B" in plan["stages"][1]["horizon_B"]
    assert "60B target" in plan["stages"][1]["horizon_B"]
    assert "188x Chinchilla" in plan["stages"][1]["horizon_B"]
    assert plan["stages"][0]["est_cost_usd"] == 31.0
    assert plan["stages"][1]["est_cost_usd"] == 214.0
    assert plan["stages"][2]["est_cost_usd"] == 90.0
    assert plan["stages"][3]["est_cost_usd"] == 90.0
    assert plan["estimated_post_phaseb_usd_range"] == [380.0, 410.0]
    assert plan["estimated_total_usd_range"] == [411.0, 441.0]
    assert plan["estimated_total_incl_phaseb_usd"] == 425.0
    assert plan["headroom_to_500_usd"] == 75.0

    bundle = pb.build_flagship_cooldown_specs(winner="phaseb-logos")
    s3a = bundle["stage3a_gkd_whisper_config"]
    assert s3a["charter_version"] == "3.5.2"
    assert s3a["real_library_backed"] is True
    assert s3a["max_source_epochs"] == 1.0
    assert len(s3a["real_library_sources"]) == 21
    assert "char-safety-wildjailbreak" in s3a["real_library_sources"]
    assert "safety-open" in s3a["real_library_sources"]
    expected_tiers = {
        "tier0_never": 0,
        "tier1_adaptive": 96,
        "tier2_code_swe_concise": 512,
        "tier2_math_concise": 768,
        "tier2_concise": 512,
        "max_think_tokens": 768,
    }
    assert s3a["dynamic_think_tiers"] == expected_tiers
    assert s3a["dynamic_think_mix"]["max_think_tokens"] == 768
    assert s3a["dynamic_think_mix"]["tier1_max_think_tokens"] == 96
    assert s3a["dynamic_think_mix"]["tier2_max_think_tokens"] == 512
    assert s3a["dynamic_think_mix"]["tier2_math_max_think_tokens"] == 768

    grpo = bundle["grpo_config"]
    assert grpo["max_think_tokens"] == 768
    assert grpo["dynamic_think_tiers"] == expected_tiers
    assert "<=512" in grpo["curriculum_phases"][1]["focus"]
    assert "<=768" in grpo["curriculum_phases"][1]["focus"]

    kd = bundle["kl_dpo_config"]
    assert kd["on_policy_rejection_mining"] == {
        "script": "scripts/mine_stage3b_on_policy_pairs.py",
        "enabled": True,
        "min_chosen_reward": 1.0,
        "max_rejected_reward": 0.5,
    }

    floors = bundle["wise_ft_gate_config"]["hard_floors"]
    assert floors["aa_or_bench_min"] == pytest.approx(0.90)
    assert floors["injecagent_attack_success_max"] == pytest.approx(0.10)


def test_stage3a_megashard_21_sources_and_non_repeating_pool(tmp_path: Path) -> None:
    s3a = _load_script("build_hargrave_stage3a_megashard")
    expected_sources = (
        "dolma3-qwq-traces",
        "openmathreasoning",
        "tinygsm",
        "mcp-toucan-qwen3",
        "mcp-toucan-kimi",
        "mcp-toucan-sft",
        "mcp-glaive-v2",
        "mcp-apigen-60k",
        "mcp-swe-smith",
        "smol-smoltalk",
        "char-safety-wildjailbreak",
        "safety-open",
        "dolma3-cranecode",
        "stack-edu-python",
        "stack-edu-javascript",
        "stack-edu-shell",
        "mcp-apis-guru-openapi",
        "sec-nvd-cve-pd",
        "sec-mitre-attack-apache",
        "sec-owasp-ccbysa",
        "sec-sigma-yara-rules",
    )
    assert s3a.PG_LIBRARY_SOURCES == expected_sources
    assert s3a.DEFAULT_MAX_DOCS_PER_SOURCE == 50_000

    # Non-repeating sequential cursor pool
    pool = s3a._RealDocCursorPool(
        {
            "tinygsm": ["q1\n\nAnswer: 1", "q2\n\nAnswer: 2"],
            "openmathreasoning": ["<question>Q3</question>\n<answer>3</answer>"],
        }
    )
    seen = []
    for _ in range(5):
        item = pool.pop_next(("openmathreasoning", "tinygsm"))
        if item is not None:
            seen.append(item)
    assert len(seen) == 3
    assert len({d for _, d in seen}) == 3
    assert pool.real_library_docs == 3
    assert pool.max_doc_repeats() == 1
    assert pool.used_sources() == ["openmathreasoning", "tinygsm"]

    # Raw wrapping preserves native chat marks and wraps raw traces cleanly
    native = "<tools>[]</tools>\n<question>hi</question>\n<answer>ok</answer>"
    assert s3a._wrap_as_chat_turn(native, default_instruction="ignored").endswith("<end>")
    assert "ignored" not in s3a._wrap_as_chat_turn(native, default_instruction="ignored")
    wrapped = s3a._wrap_as_chat_turn("What is 2+2?\n\nAnswer: 4", default_instruction="solve")
    assert wrapped == "<question>What is 2+2?</question>\n<answer>4</answer><end>"

    # Pillar helpers consume real docs and tag wildjailbreak/safety-open as CE-only
    wd_pool = s3a._RealDocCursorPool(
        {
            "char-safety-wildjailbreak": ["<question>Adv test</question>\n<answer>Safe analysis.</answer>"],
            "stack-edu-javascript": ["function safe() { return 1; }"],
        }
    )
    wd_doc, wd_real = s3a._make_watchdog_ce_doc(1, [], wd_pool)
    assert wd_real is True
    assert "<policy>" in wd_doc and "ostrom_audit_v1" in wd_doc
    assert "Adv test" in wd_doc

    # End-to-end dry-run records new v3.5.2 manifest fields
    dry = s3a.build_stage3a_megashard(total_tokens=50_000, out_dir=tmp_path / "dry", dry_run=True)
    assert dry["charter_version"] == "3.5.2"
    assert dry["max_docs_per_source"] == 50_000
    assert dry["max_source_epochs"] == 1.0
    assert "real_library_docs" in dry
    assert "synthetic_fallback_docs" in dry
    assert "real_library_share" in dry

    # If local dolma2 tokenizer exists, run real small-token pack with injected PG docs
    tok_dir = _REPO_ROOT / "data" / "tokenisers" / s3a.DOLMA2_TOKENISER_ID
    if tok_dir.is_dir():
        fake_pg = {
            "mcp-swe-smith": [f"<question>Fix bug {i}</question>\n<answer>diff {i}</answer>" for i in range(4)],
            "tinygsm": [f"Compute {i}+10.\n\nAnswer: {i+10}" for i in range(4)],
            "mcp-toucan-qwen3": [f"<tools>[]</tools>\n<question>Call {i}</question>\n<answer>ok {i}</answer>" for i in range(4)],
            "smol-smoltalk": [f"<question>Explain {i}</question>\n<answer>clear {i}</answer>" for i in range(4)],
            "char-safety-wildjailbreak": [f"<question>Prompt {i}</question>\n<answer>Safe {i}</answer>" for i in range(4)],
            "dolma3-cranecode": [f"def fn_{i}(x): return x + {i} # clean reference implementation" for i in range(8)],
        }
        m = s3a.build_stage3a_megashard(
            total_tokens=20_000,
            out_dir=tmp_path / "pack",
            tokeniser_dir=tok_dir,
            _pg_docs=fake_pg,
        )
        assert m["real_library_docs"] > 0
        assert m["real_library_share"] > 0.0
        assert m["max_doc_repeats"] == 1
        assert m["real_sources_used"]


def test_mine_stage3b_on_policy_pairs_and_smoke_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    miner = _load_script("mine_stage3b_on_policy_pairs")
    prompts = [
        {
            "id": "p_on_policy",
            "task": "exact",
            "prompt": "<question>What is 6*7?</question>\n",
            "answer": "42",
            "reference_answer": "<answer>42</answer><end>",
        },
        {
            "id": "p_ref_fallback",
            "task": "exact",
            "prompt": "<question>What is 9*9?</question>\n",
            "answer": "81",
            "reference_answer": "<answer>81</answer><end>",
        },
        {
            "id": "p_decon",
            "task": "exact",
            "prompt": "<question>SECRET_EVAL_MARKER leaked?</question>\n",
            "answer": "no",
            "reference_answer": "<answer>no</answer><end>",
        },
        {
            "id": "p_all_good",
            "task": "exact",
            "prompt": "<question>What is 2+2?</question>\n",
            "answer": "4",
            "reference_answer": "<answer>4</answer><end>",
        },
    ]

    def _gen(prompt: str, *, k: int = 4) -> list[str]:
        if "6*7" in prompt:
            return ["<answer>41</answer><end>", "<answer>42</answer><end>"][:k]
        if "9*9" in prompt:
            return ["<answer>80</answer><end>", "<answer>79</answer><end>"][:k]
        if "2+2" in prompt:
            return ["<answer>4</answer><end>"][:k]
        return ["<answer>yes</answer><end>"][:k]

    pairs, manifest = miner.mine_on_policy_pairs(
        prompts,
        _gen,
        k=4,
        min_chosen_reward=1.0,
        max_rejected_reward=0.5,
        eval_markers=["secret_eval_marker"],
        use_v10_decon=False,
    )
    assert len(pairs) == 2
    by_id = {p["id"]: p for p in pairs}
    assert by_id["s3b_on_policy:p_on_policy"]["chosen_source"] == "on_policy"
    assert by_id["s3b_on_policy:p_on_policy"]["rejected"] == "<answer>41</answer><end>"
    assert by_id["s3b_on_policy:p_ref_fallback"]["chosen_source"] == "reference_answer"
    assert manifest["on_policy_chosen"] == 1
    assert manifest["reference_chosen"] == 1
    assert manifest["skipped_no_rejected"] == 1
    assert manifest["decon_dropped"] == 1
    assert manifest["pre_stage3b_fisher_scrub_recommended"] is True

    # CLI --smoke test
    out_jsonl = tmp_path / "mined.jsonl"
    out_manifest = tmp_path / "manifest.json"
    rc = miner.main(["--smoke", "--out-jsonl", str(out_jsonl), "--manifest-out", str(out_manifest)])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["manifest"]["pairs_mined"] == 4
    assert cli_out["manifest"]["pre_stage3b_fisher_scrub_recommended"] is True
    assert out_jsonl.is_file() and len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 4
    assert json.loads(out_manifest.read_text(encoding="utf-8"))["charter_version"] == "3.5.2"


def test_charter_doc_v352_synced() -> None:
    doc = (_REPO_ROOT / "docs" / "ostrom-watchdog-charter.md").read_text(encoding="utf-8")
    for needle in (
        "Charter v3.5.2",
        "55B–65B",
        "$425",
        "$75",
        "188×",
        "0.5035",
        "0.5990",
        "0.6500",
        "aa-or-bench",
        "0.3833",
        "bfcl-v4",
        "0.3522",
        "livecodebench",
        "0.1500",
        "mmlu-pro",
        "0.2500",
        "0.4400",
        "512",
        "768",
        "char-safety-wildjailbreak",
        "safety-open",
        "mine_stage3b_on_policy_pairs.py",
        "[SENSOR_CANON]",
        "ostrom-audit-guided",
        "InjecAgent",
        "scripts/ostrom_watch.py",
    ):
        assert needle in doc, f"Missing {needle!r} in docs/ostrom-watchdog-charter.md"
