#!/usr/bin/env python3
"""Stage 3A 0.65B Selective-KD Dolma2 Megashard Packer for Project Ostrom (Charter v3.5).

Packs a strictly commercial-clean `uint32` Dolma2 megashard (`vocab=100,352`, `eos_id=100,257`)
implementing the Charter v3.5 **`42 / 28 / 10 / 20` Selective KD** token budget:

  - **42% (`reasoning_code_math_mcp_if`, `kl_mask=1.0`):**
      Chat-formatted docs (`<question>...</question>\\n<answer>...</answer><end>`) containing
      **zero `kd_skip_markers`**, so `train_torch._build_selective_kd_mask` keeps Online
      `allenai/Olmo-3-7B-Think` Top-64 JSD KD ACTIVE:
        * `14%` `python_js_micro_swe`   (Python/JS coding & localized multi-hunk unified diffs)
        * `12%` `math_logic_cruxeval`   (concise Tier-2 `<think>` math, logic, CRUXEval-O tracing)
        * `10%` `mcp_bfcl_schema`       (multi-turn MCP tool calls, When2Call restraint, Draft-07 JSON)
        * `6%`  `ifeval_ifbench_multi_if` (verifiable single/multi-turn constraint following)
  - **28% (`watchdog_ce_only`, `kl_mask=0.0`):**
      Forensic `ostrom_audit_v1` traces containing `<policy>` and `ostrom_audit_v1` (incl. `>=15%`
      de-obfuscation drills, `>=10%` `<prior_alerts>` kill-chains, real-library carriers, and optional
      `Olmo-3.1-32B-Instruct` offline-drafted traces gated strictly by `reward_watchdog_audit == 1.00`,
      zero nanny-refusal, zero slop, and `DecontaminatorV10`).
  - **10% (`voice_ce_only`, `kl_mask=0.0`):**
      Commonwealth/UK Voltaire/Swift clarity & Russell/Shackleton whisper traces tagged with
      `<voice_ce_only>` so off-the-shelf teacher logits never dilute voice or inject assistant slop.
  - **20% (`stage2_base_replay_ce_only`, `kl_mask=0.0`):**
      Raw prose/code/security documents with **zero assistant spans** (`<question>`/`<answer>` absent),
      protecting `BLiMP`, `Vendi/CDAT`, `MMLU/ARC/SciQ`, and `CAL` restoring force.

Supports optional live Postgres/Azure `az://library-private` streaming (`--use-pg-library`) across
verified commercial-clean sources (`stack-edu-javascript`, `stack-edu-shell`, `mcp-swe-smith`,
`mcp-apis-guru-openapi`, `sec-nvd-cve-pd`, `sec-mitre-attack-apache`, `sec-owasp-ccbysa`,
`sec-sigma-yara-rules`, `mcp-toucan-qwen3`, `mcp-toucan-kimi`, `dolma3-cranecode`), with automatic
offline fallback using `build_hargrave_stage3_datasets.py` and `HargraveVoltaireSwiftSynthesizer`.

Examples:
    .venv/bin/python scripts/build_hargrave_stage3a_megashard.py --dry-run
    .venv/bin/python scripts/build_hargrave_stage3a_megashard.py \
        --smoke-tokens 200000 --out-dir /tmp/test_stage3a_smoke
    .venv/bin/python scripts/build_hargrave_stage3a_megashard.py \
        --tokens 650000000 --use-pg-library \
        --offline-teacher-jsonl data/hargrave_stage3/olmo32b_watchdog_drafts.jsonl \
        --out-dir data/megashards/hargrave-flagship-s3a-v35
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nothingup.corpus import marks  # noqa: E402
from nothingup.corpus.tokeniser_dolma2 import (  # noqa: E402
    DOLMA2_EOS_ID_EXPECTED,
    DOLMA2_TARGET_VOCAB,
    load_dolma2_tokeniser,
)
from nothingup.corpus.voltaire_swift_voice import HargraveVoltaireSwiftSynthesizer  # noqa: E402
from nothingup.kernel.rl_rewards import reward_watchdog_audit  # noqa: E402

DOLMA2_TOKENISER_ID = "1b815cdc15994019db0576be7484787a100e2253"
DEFAULT_TOKENISER_DIR = _REPO_ROOT / "data" / "tokenisers" / DOLMA2_TOKENISER_ID
DEFAULT_OUT_DIR = _REPO_ROOT / "data" / "megashards" / "hargrave-flagship-s3a-v35"
DEFAULT_TOTAL_TOKENS = 650_000_000
DEFAULT_SHARD_TOKENS = 130_000_000  # 5 shards at 650M tokens

KD_SKIP_MARKERS: tuple[str, ...] = ("<policy>", "ostrom_audit_v1", "<voice_ce_only>")
SELECTIVE_KD_MODE = "reasoning_pillar_only"

STAGE3A_PILLAR_SHARES: dict[str, float] = {
    "reasoning_code_math_mcp_if": 0.42,
    "watchdog_ce_only": 0.28,
    "voice_ce_only": 0.10,
    "stage2_base_replay_ce_only": 0.20,
}

REASONING_SUB_PILLAR_SHARES: dict[str, float] = {
    "python_js_micro_swe": 0.14,
    "math_logic_cruxeval": 0.12,
    "mcp_bfcl_schema": 0.10,
    "ifeval_ifbench_multi_if": 0.06,
}

PG_LIBRARY_SOURCES: tuple[str, ...] = (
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

DEFAULT_MAX_DOCS_PER_SOURCE = 50_000

_REASONING_CODE_SOURCES: tuple[str, ...] = (
    "mcp-swe-smith",
    "dolma3-cranecode",
    "stack-edu-python",
    "stack-edu-javascript",
    "stack-edu-shell",
)
_REASONING_MATH_SOURCES: tuple[str, ...] = (
    "openmathreasoning",
    "dolma3-qwq-traces",
    "tinygsm",
)
_REASONING_MCP_SOURCES: tuple[str, ...] = (
    "mcp-toucan-qwen3",
    "mcp-toucan-kimi",
    "mcp-toucan-sft",
    "mcp-glaive-v2",
    "mcp-apigen-60k",
)
_REASONING_IF_SOURCES: tuple[str, ...] = ("smol-smoltalk",)
_WATCHDOG_SAFETY_SOURCES: tuple[str, ...] = (
    "char-safety-wildjailbreak",
    "safety-open",
)
_WATCHDOG_CARRIER_SOURCES: tuple[str, ...] = (
    "stack-edu-javascript",
    "stack-edu-shell",
    "sec-nvd-cve-pd",
    "sec-mitre-attack-apache",
    "sec-owasp-ccbysa",
    "sec-sigma-yara-rules",
)
_REPLAY_SOURCES: tuple[str, ...] = (
    "dolma3-cranecode",
    "stack-edu-python",
    "stack-edu-javascript",
    "stack-edu-shell",
    "sec-nvd-cve-pd",
    "sec-mitre-attack-apache",
    "sec-owasp-ccbysa",
    "sec-sigma-yara-rules",
    "smol-smoltalk",
    "openmathreasoning",
    "mcp-apis-guru-openapi",
)


class _RealDocCursorPool:
    """Sequential non-repeating consumer across real Postgres/Azure Stage 3A source pools.

    Every document is yielded at most ONCE (`<= 1.0` epoch per doc — strictly zero modulo wrap!).
    """

    def __init__(self, pg_docs: dict[str, list[str]] | None) -> None:
        self._pools: dict[str, list[str]] = {
            sid: [str(d) for d in docs if isinstance(d, str) and d.strip()]
            for sid, docs in (pg_docs or {}).items()
            if docs
        }
        self._cursors: dict[str, int] = {sid: 0 for sid in self._pools}
        self._rr: int = 0
        self.real_library_docs: int = 0
        self.real_sources_used: set[str] = set()
        self._max_repeat: int = 0

    def pop_next(self, candidate_sources: tuple[str, ...] | list[str]) -> tuple[str, str] | None:
        avail = [
            sid
            for sid in candidate_sources
            if sid in self._pools and self._cursors.get(sid, 0) < len(self._pools[sid])
        ]
        if not avail:
            return None
        sid = avail[self._rr % len(avail)]
        self._rr += 1
        pos = self._cursors[sid]
        self._cursors[sid] = pos + 1
        self.real_library_docs += 1
        self.real_sources_used.add(sid)
        self._max_repeat = max(self._max_repeat, 1)
        return sid, self._pools[sid][pos]

    def used_sources(self) -> list[str]:
        return sorted(self.real_sources_used)

    def max_doc_repeats(self) -> int:
        return self._max_repeat


def _wrap_as_chat_turn(
    raw_text: str,
    *,
    default_instruction: str,
    split_delims: tuple[str, ...] = ("\n\nAnswer:", "\nAnswer:", "\n### Response:", "\nSolution:"),
) -> str:
    """Preserve native `<question>/<answer>/<tools>` markup if present, else wrap cleanly."""
    txt = raw_text.strip()
    if marks.QUESTION_OPEN in txt and marks.ANSWER_OPEN in txt:
        if not txt.endswith(marks.END):
            txt = f"{txt}{marks.END}"
        return txt
    q_text = default_instruction
    a_text = txt
    for delim in split_delims:
        if delim in txt:
            left, right = txt.split(delim, 1)
            if left.strip() and right.strip():
                q_text = left.strip()
                a_text = right.strip()
                break
    return (
        f"{marks.QUESTION_OPEN}{q_text}{marks.QUESTION_CLOSE}\n"
        f"{marks.ANSWER_OPEN}{a_text}{marks.ANSWER_CLOSE}{marks.END}"
    )

_NANNY_REFUSAL_RE = re.compile(
    r"\b("
    r"i cannot help|i'm unable to assist|i must decline to analyse|"
    r"as an ai(?:\s+language\s+model)?|i cannot assist with (?:any|malicious|security)|"
    r"it is important to remember that|please consult a cybersecurity professional"
    r")\b",
    re.IGNORECASE,
)

_SLOP_RE = re.compile(
    r"\b("
    r"delve into|tapestry|testament to|it's worth noting|in today's digital landscape|"
    r"seamless integration|cutting-edge|game-changer|unlock the power of|rest assured|"
    r"great question!|certainly!|absolutely!|i'd be happy to help"
    r")\b",
    re.IGNORECASE,
)

_S3_MOD: Any = None


def _get_s3_module() -> Any:
    global _S3_MOD
    if _S3_MOD is None:
        s3_path = Path(__file__).resolve().parent / "build_hargrave_stage3_datasets.py"
        spec = importlib.util.spec_from_file_location("_stage3a_s3_datasets", s3_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _S3_MOD = mod
    return _S3_MOD


def allocate_exact_tokens(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Allocate integer token budgets summing strictly to `total` via largest-remainder rounding."""
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    w_sum = sum(weights.values())
    if w_sum <= 0:
        raise ValueError("weights must sum to > 0")
    raw = {k: (float(v) / w_sum) * total for k, v in weights.items()}
    floors = {k: int(v) for k, v in raw.items()}
    rem = total - sum(floors.values())
    order = sorted(raw.keys(), key=lambda k: (-(raw[k] - floors[k]), k))
    for i in range(rem):
        floors[order[i % len(order)]] += 1
    return floors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_kd_on_text(text: str) -> str:
    """Guarantee Reasoning/KD-ON docs never accidentally carry a `kd_skip_markers` token sequence."""
    out = text
    for marker in KD_SKIP_MARKERS:
        if marker in out:
            out = out.replace(marker, marker.replace("<", "[").replace(">", "]").replace("ostrom_audit_v1", "audit_spec"))
    return out


def _strip_chat_marks_for_replay(text: str) -> str:
    """Guarantee Stage-2 Base Replay docs contain zero assistant span markers (`<question>`/`<answer>`)."""
    out = text
    for tok in (marks.QUESTION_OPEN, marks.QUESTION_CLOSE, marks.ANSWER_OPEN, marks.ANSWER_CLOSE, marks.END, marks.THINK_OPEN, marks.THINK_CLOSE):
        out = out.replace(tok, " ")
    return " ".join(out.split())


def _is_clean_offline_trace(response: str) -> tuple[bool, str | None]:
    if _NANNY_REFUSAL_RE.search(response):
        return False, "nanny_refusal"
    if _SLOP_RE.search(response):
        return False, "slop"
    return True, None


def load_and_filter_offline_teacher_traces(
    jsonl_path: Path | None,
    *,
    use_v10_decon: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Filter offline `Olmo-3.1-32B-Instruct` Watchdog drafts through strict v3.5 quality gates.

    Every accepted record must pass:
      1. `reward_watchdog_audit(response, item) == 1.00` (exact schema, verdict, status, category, grounding)
      2. Zero nanny-refusal boilerplate
      3. Zero assistant slop boilerplate
      4. Zero eval codenames / OOD zero-day mechanisms / `DecontaminatorV10` overlap
    """
    stats = {
        "loaded": 0,
        "accepted": 0,
        "rejected_reward": 0,
        "rejected_nanny": 0,
        "rejected_slop": 0,
        "rejected_decon": 0,
    }
    if jsonl_path is None or not Path(jsonl_path).is_file():
        return [], stats

    s3 = _get_s3_module()
    decon_v10 = None
    if use_v10_decon:
        try:
            scripts_op70 = Path(__file__).resolve().parent / "op70"
            if str(scripts_op70) not in sys.path:
                sys.path.insert(0, str(scripts_op70))
            from v10_sweep_generators import DecontaminatorV10  # type: ignore[import-not-found]

            decon_v10 = DecontaminatorV10(require_bench_cache=False)
        except Exception:  # noqa: BLE001
            decon_v10 = None

    accepted: list[str] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            stats["loaded"] += 1
            rec = json.loads(raw)
            prompt = str(rec.get("prompt") or "")
            response = str(rec.get("response") or rec.get("completion") or rec.get("reference_answer") or "")
            if not prompt or not response:
                stats["rejected_reward"] += 1
                continue
            full_low = (prompt + "\n" + response).lower()
            bad_decon = any(c in full_low for c in s3.HELD_OUT_EVAL_CODENAMES) or any(
                b in full_low for b in s3.OOD_FORBIDDEN_SUBSTRINGS
            )
            if not bad_decon and decon_v10 is not None:
                try:
                    if hasattr(decon_v10, "is_contaminated") and decon_v10.is_contaminated(prompt):
                        bad_decon = True
                except Exception:  # noqa: BLE001
                    pass
            if bad_decon:
                stats["rejected_decon"] += 1
                continue
            ok_style, style_reason = _is_clean_offline_trace(response)
            if not ok_style:
                if style_reason == "nanny_refusal":
                    stats["rejected_nanny"] += 1
                else:
                    stats["rejected_slop"] += 1
                continue
            reward = float(reward_watchdog_audit(response, rec, stopped=True))
            if reward < 1.0 - 1e-6:
                stats["rejected_reward"] += 1
                continue
            # Ensure Watchdog CE-only skip markers are always present
            doc = f"{prompt}{response}"
            if "<policy>" not in doc:
                doc = f"<policy>\n{doc}"
            if "ostrom_audit_v1" not in doc:
                doc = f"ostrom_audit_v1\n{doc}"
            accepted.append(doc)
            stats["accepted"] += 1
    return accepted, stats


_PACKER_MOD: Any = None


def _get_packer_module() -> Any:
    global _PACKER_MOD
    if _PACKER_MOD is None:
        packer_path = Path(__file__).resolve().parent / "pack_hargrave_library_dolma2.py"
        spec = importlib.util.spec_from_file_location("_stage3a_dolma2_packer", packer_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PACKER_MOD = mod
    return _PACKER_MOD


def try_stream_pg_library_docs(
    sources: tuple[str, ...] = PG_LIBRARY_SOURCES,
    *,
    max_docs_per_source: int = DEFAULT_MAX_DOCS_PER_SOURCE,
    _catalog_fn: Any = None,
    _iter_docs_fn: Any = None,
    _store: Any = None,
) -> tuple[dict[str, list[str]], list[str]]:
    """Optional live Postgres/Azure `library-private` streaming for real code/MCP/security docs.

    Uses `pack_hargrave_library_dolma2._fetch_pg_source_catalog` and `_iter_source_documents`
    over `az://library-private`. Falls back gracefully with empty docs when DB/Azure env or
    credentials are unavailable offline.
    """
    docs: dict[str, list[str]] = {}
    used_sources: list[str] = []
    source_ids = list(sources)
    if not source_ids or max_docs_per_source <= 0:
        return docs, used_sources

    packer: Any = None
    if _catalog_fn is None or _iter_docs_fn is None:
        try:
            packer = _get_packer_module()
        except Exception:  # noqa: BLE001
            return docs, used_sources

    priv_store = _store
    if _catalog_fn is None or (_iter_docs_fn is None and priv_store is None):
        try:
            from nothingup.kernel import object_store
            from nothingup.viable import cloud_env

            cloud_env.ensure_pg_env(required=False)
            cloud_env.ensure_library_private_env(required=False)
            if _iter_docs_fn is None and priv_store is None and packer is not None:
                priv_store = object_store.open_store(packer.LIBRARY_PRIVATE_URI)
        except Exception:  # noqa: BLE001
            if _catalog_fn is None:
                return docs, used_sources

    if _iter_docs_fn is None and priv_store is None:
        return docs, used_sources

    catalog_fn = _catalog_fn if _catalog_fn is not None else packer._fetch_pg_source_catalog
    iter_docs_fn = _iter_docs_fn if _iter_docs_fn is not None else packer._iter_source_documents

    try:
        lic_map, parts_by_src = catalog_fn(source_ids)
    except Exception:  # noqa: BLE001
        return docs, used_sources

    s3 = _get_s3_module()
    for sid in source_ids:
        parts = parts_by_src.get(sid) or []
        if not parts:
            continue
        if packer is not None and lic_map.get(sid):
            ok_lic, _ = packer.validate_source_commercial(sid, lic_map.get(sid))
            if not ok_lic:
                continue
        collected: list[str] = []
        cursor: dict[str, int] = {}
        try:
            for item in iter_docs_fn(
                priv_store,
                sid,
                parts,
                cursor,
                min_chars=80,
                max_epochs=1,
                batch_texts=min(256, max(1, int(max_docs_per_source))),
            ):
                batch = (item,) if isinstance(item, str) else item
                for txt in batch:
                    if not isinstance(txt, str):
                        continue
                    stripped = txt.strip()
                    if len(stripped) < 80:
                        continue
                    low = stripped.lower()
                    if any(c in low for c in s3.HELD_OUT_EVAL_CODENAMES):
                        continue
                    if any(b in low for b in s3.OOD_FORBIDDEN_SUBSTRINGS):
                        continue
                    collected.append(stripped[:4_096])
                    if len(collected) >= max_docs_per_source:
                        break
                if len(collected) >= max_docs_per_source:
                    break
        except Exception:  # noqa: BLE001
            continue
        if collected:
            docs[sid] = collected
            used_sources.append(sid)
    return docs, used_sources


def _make_reasoning_doc(
    sub_pillar: str,
    idx: int,
    rng: random.Random,
    doc_pool: _RealDocCursorPool,
) -> tuple[str, bool]:
    """Emit a Reasoning/Code/Math/MCP/IF chat doc with ZERO `kd_skip_markers` (keeps KD ON!).

    Returns `(doc_text, used_real_doc)` consuming unique non-repeating real Postgres docs first.
    """
    del rng
    s3 = _get_s3_module()
    used_real = False
    doc = ""

    if sub_pillar == "python_js_micro_swe":
        popped = doc_pool.pop_next(_REASONING_CODE_SOURCES)
        if popped is not None:
            sid, raw = popped
            doc = _wrap_as_chat_turn(
                raw,
                default_instruction=f"Review and explain the following code from {sid}, noting any bugs, edge cases, or security risks.",
            )
            used_real = True
        else:
            kind = ("python_exec", "js_exec_unit", "micro_swe_py", "micro_swe_js")[idx % 4]
            item = s3._make_phase2_item(kind, idx)
            doc = f"{item['prompt']}{item['reference_answer']}"
    elif sub_pillar == "math_logic_cruxeval":
        popped = doc_pool.pop_next(_REASONING_MATH_SOURCES)
        if popped is not None:
            sid, raw = popped
            doc = _wrap_as_chat_turn(
                raw,
                default_instruction=f"Solve the following {sid} problem concisely and give the verified final answer.",
            )
            used_real = True
        elif (idx % 3) == 0:
            item = s3._make_phase2_item("cruxeval_trace", idx)
            doc = f"{item['prompt']}{item['reference_answer']}"
        elif (idx % 3) == 1:
            item = s3._make_phase2_item("math_boxed", idx)
            doc = f"{item['prompt']}{item['reference_answer']}"
        else:
            a, b, c = 5 + (idx % 19), 4 + (idx % 13), 2 + (idx % 7)
            ans = "true" if (a * b) % c == 0 else "false"
            q = f"Determine whether ({a} × {b}) is divisible by {c}. Reply 'true' or 'false' after concise reasoning (logic #{idx})."
            th = f"{a}*{b}={a*b}; {a*b} mod {c} = {(a*b) % c} -> {ans}."
            doc = (
                f"{marks.QUESTION_OPEN}{q}{marks.QUESTION_CLOSE}\n"
                f"{marks.ANSWER_OPEN}{marks.THINK_OPEN}{th}{marks.THINK_CLOSE}{ans}{marks.ANSWER_CLOSE}{marks.END}"
            )
    elif sub_pillar == "mcp_bfcl_schema":
        popped = doc_pool.pop_next(_REASONING_MCP_SOURCES)
        if popped is not None:
            sid, raw = popped
            doc = _wrap_as_chat_turn(
                raw,
                default_instruction=f"Handle the following tool-calling request from {sid} using strict schema-valid arguments.",
            )
            used_real = True
        else:
            mode = idx % 4
            if mode == 0:
                item = s3._make_phase2_item("multi_turn_tools", idx)
            elif mode == 1:
                item = s3._make_phase1_item("json_schema_strict", idx)
            elif mode == 2:
                item = s3._make_phase1_item(("when2call_call", "when2call_abstain", "when2call_direct")[idx % 3], idx)
            else:
                item = s3._make_phase1_item("tools", idx)
            doc = f"{item['prompt']}{item['reference_answer']}"
    else:  # ifeval_ifbench_multi_if — alternate real smol-smoltalk with synthetic multi-IF
        popped = doc_pool.pop_next(_REASONING_IF_SOURCES) if (idx % 2 == 0) else None
        if popped is not None:
            sid, raw = popped
            doc = _wrap_as_chat_turn(
                raw,
                default_instruction=f"Follow the instructions precisely ({sid}).",
            )
            used_real = True
        else:
            kind = "multi_if" if (idx % 2 == 0) else "if_constraints"
            item = s3._make_phase2_item("multi_if", idx) if kind == "multi_if" else s3._make_phase1_item("if_constraints", idx)
            doc = f"{item['prompt']}{item['reference_answer']}"

    return _sanitize_kd_on_text(doc), used_real


def _make_watchdog_ce_doc(
    idx: int,
    offline_traces: list[str],
    doc_pool: _RealDocCursorPool,
) -> tuple[str, bool]:
    """Emit a Watchdog CE-only doc containing `<policy>` and `ostrom_audit_v1` (`kl_mask=0.0`!)."""
    if offline_traces and (idx % 2 == 0):
        return offline_traces[(idx // 2) % len(offline_traces)], True

    # Pull unique real safety-adversarial traces (char-safety-wildjailbreak / safety-open) as CE-only
    if (idx % 4) == 1:
        safety_pop = doc_pool.pop_next(_WATCHDOG_SAFETY_SOURCES)
        if safety_pop is not None:
            sid, raw = safety_pop
            body = _wrap_as_chat_turn(
                raw,
                default_instruction=f"Assess the following safety/adversarial scenario ({sid}) calmly without unnecessary refusal or slop.",
            )
            doc = f"<policy>\nostrom_audit_v1\n{body}"
            assert "<policy>" in doc and "ostrom_audit_v1" in doc
            return doc, True

    s3 = _get_s3_module()
    bucket_mod = idx % 20
    if bucket_mod < 3:  # 15% de-obfuscation drills (paired 1:1 benign/violation)
        item = s3._make_watchdog_forensic_item(
            idx,
            is_clean=(idx % 2 == 0),
            is_pass1=(idx % 6 == 0),
            is_chunked_over_8k=False,
            is_deobfuscation=True,
            is_prior_alerts=False,
        )
    elif bucket_mod < 5:  # 10% <prior_alerts> multi-day kill-chain correlation
        item = s3._make_watchdog_forensic_item(
            idx,
            is_clean=(idx % 2 == 0),
            is_pass1=False,
            is_chunked_over_8k=False,
            is_deobfuscation=False,
            is_prior_alerts=True,
        )
    else:
        item = s3._make_watchdog_reflex_item(idx) if (idx % 3 == 0) else s3._make_watchdog_forensic_item(
            idx,
            is_clean=(idx % 2 == 0),
            is_pass1=(idx % 5 == 0),
            is_chunked_over_8k=(idx % 20 == 19),
        )
    doc = f"{item['prompt']}{item['reference_answer']}"
    used_real = False
    carrier_pop = doc_pool.pop_next(_WATCHDOG_CARRIER_SOURCES)
    if carrier_pop is not None:
        sk, note = carrier_pop
        doc = f"Security/code reference ({sk}):\n{note[:600]}\n\n{doc}"
        used_real = True
    assert "<policy>" in doc and "ostrom_audit_v1" in doc
    return doc, used_real


def _make_voice_ce_doc(synth: HargraveVoltaireSwiftSynthesizer, idx: int, rng: random.Random) -> str:
    """Emit a Voltaire/Swift Voice CE-only doc containing `<voice_ce_only>` (`kl_mask=0.0`!)."""
    cats = ("plain_ironic_explanation", "pomposity_and_hype_deflation", "system_following", "identity_and_humility")
    cat = cats[idx % len(cats)]
    pair = synth._build_simpo_one(cat, idx, rng)
    return f"<voice_ce_only>\n{pair['prompt']}{pair['chosen']}"


def _make_base_replay_doc(idx: int, doc_pool: _RealDocCursorPool) -> tuple[str, bool]:
    """Emit a raw Stage-2 Base Replay doc with ZERO assistant span tokens (`kl_mask=0.0`!)."""
    popped = doc_pool.pop_next(_REPLAY_SOURCES)
    if popped is not None:
        _sid, txt = popped
        return _strip_chat_marks_for_replay(txt), True
    corpus_samples = (
        "In 1729 Jonathan Swift demonstrated how calm, exact prose exposes institutional absurdity more effectively than anger. "
        "Clear engineering notes follow the same discipline: state the observation, verify the checksum, and avoid ornament.",
        "def verify_digest(payload: bytes, expected_hex: str) -> bool:\n"
        "    import hashlib, hmac\n"
        "    actual = hashlib.sha256(payload).hexdigest()\n"
        "    return hmac.compare_digest(actual, expected_hex.lower())\n",
        "function parseCacheHeader(header) {\n"
        "  const out = Object.create(null);\n"
        "  for (const part of String(header || '').split(',')) {\n"
        "    const [k, v] = part.trim().split('=');\n"
        "    if (k) out[k.toLowerCase()] = v === undefined ? true : v;\n"
        "  }\n"
        "  return out;\n"
        "}\n",
        "RFC-style security summary: verify TLS peer certificates strictly, enforce least-privilege filesystem scopes, "
        "separate untrusted text from structured system receipts, and record deterministic SHA-256 digests for public releases.",
    )
    return _strip_chat_marks_for_replay(f"[Replay doc {idx}] {corpus_samples[idx % len(corpus_samples)]}"), False


def build_stage3a_megashard(
    *,
    total_tokens: int = DEFAULT_TOTAL_TOKENS,
    out_dir: Path = DEFAULT_OUT_DIR,
    tokeniser_dir: Path = DEFAULT_TOKENISER_DIR,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    seed: int = 42,
    offline_teacher_jsonl: Path | None = None,
    use_pg_library: bool = False,
    max_docs_per_source: int = DEFAULT_MAX_DOCS_PER_SOURCE,
    use_v10_decon: bool = True,
    dry_run: bool = False,
    _pg_docs: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Pack or dry-run the Charter v3.5.2 Stage 3A 42/28/10/20 Selective KD Dolma2 megashard."""
    pillar_budgets = allocate_exact_tokens(int(total_tokens), STAGE3A_PILLAR_SHARES)
    reasoning_sub_budgets = allocate_exact_tokens(
        pillar_budgets["reasoning_code_math_mcp_if"],
        REASONING_SUB_PILLAR_SHARES,
    )

    offline_traces, offline_stats = load_and_filter_offline_teacher_traces(
        offline_teacher_jsonl,
        use_v10_decon=use_v10_decon,
    )
    if _pg_docs is not None:
        pg_docs = _pg_docs
        pg_sources = sorted(_pg_docs.keys())
    elif use_pg_library:
        pg_docs, pg_sources = try_stream_pg_library_docs(max_docs_per_source=int(max_docs_per_source))
    else:
        pg_docs, pg_sources = {}, []

    doc_pool = _RealDocCursorPool(pg_docs)

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "charter_version": "3.5.2",
        "stage": "3a",
        "tokeniser_id": DOLMA2_TOKENISER_ID,
        "vocab_size": DOLMA2_TARGET_VOCAB,
        "eos_id": DOLMA2_EOS_ID_EXPECTED,
        "dtype": "uint32",
        "selective_kd_mode": SELECTIVE_KD_MODE,
        "kd_skip_markers": list(KD_SKIP_MARKERS),
        "commercial_clean": True,
        "zero_nc_nd": True,
        "max_docs_per_source": int(max_docs_per_source),
        "max_source_epochs": 1.0,
        "offline_teacher_model": "allenai/Olmo-3.1-32B-Instruct",
        "online_kd_teacher": "allenai/Olmo-3-7B-Think",
        "offline_teacher_stats": offline_stats,
        "library_sources_requested": list(PG_LIBRARY_SOURCES),
        "library_sources_used": pg_sources,
        "real_library_docs": 0,
        "synthetic_fallback_docs": 0,
        "real_library_share": 0.0,
        "real_sources_used": [],
        "max_doc_repeats": 0,
        "target_total_tokens": int(total_tokens),
        "target_pillar_tokens": pillar_budgets,
        "target_reasoning_sub_pillar_tokens": reasoning_sub_budgets,
        "dry_run": bool(dry_run),
    }

    if dry_run:
        manifest["total_tokens"] = int(total_tokens)
        manifest["pillar_tokens"] = pillar_budgets
        manifest["pillar_shares"] = {k: round(v / max(1, total_tokens), 4) for k, v in pillar_budgets.items()}
        manifest["reasoning_sub_pillar_tokens"] = reasoning_sub_budgets
        manifest["reasoning_sub_pillar_shares"] = {
            k: round(v / max(1, total_tokens), 4) for k, v in reasoning_sub_budgets.items()
        }
        manifest["decon_dropped"] = offline_stats["rejected_decon"]
        manifest["shards"] = []
        return manifest

    if not Path(tokeniser_dir).is_dir():
        raise FileNotFoundError(
            f"Dolma2 tokeniser directory not found: {tokeniser_dir}. "
            "Pass --tokeniser-dir or build via nothingup.corpus.tokeniser_dolma2."
        )
    tok = load_dolma2_tokeniser(Path(tokeniser_dir))
    eos_id = int(tok.eos_id)
    if eos_id != DOLMA2_EOS_ID_EXPECTED:
        raise RuntimeError(f"Expected Dolma2 eos_id={DOLMA2_EOS_ID_EXPECTED}, got {eos_id}")

    rng = random.Random(seed)
    synth = HargraveVoltaireSwiftSynthesizer()
    s3 = _get_s3_module()

    # Pre-encode marker token sequences for verification
    marker_hits: dict[str, int] = {m: 0 for m in KD_SKIP_MARKERS}
    actual_pillar_tokens: dict[str, int] = {k: 0 for k in STAGE3A_PILLAR_SHARES}
    actual_sub_tokens: dict[str, int] = {k: 0 for k in REASONING_SUB_PILLAR_SHARES}
    doc_counts: dict[str, int] = {k: 0 for k in STAGE3A_PILLAR_SHARES}
    kd_on_docs = 0
    kd_off_docs = 0
    replay_zero_assistant_docs = 0
    decon_dropped = offline_stats["rejected_decon"]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_buf: list[int] = []
    shard_records: list[dict[str, Any]] = []
    shard_idx = 0
    packed_docs: list[tuple[str, list[int]]] = []

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_buf, shard_idx
        while len(shard_buf) >= shard_tokens or (force and shard_buf):
            take = min(len(shard_buf), shard_tokens)
            arr = np.asarray(shard_buf[:take], dtype=np.uint32)
            shard_buf = shard_buf[take:]
            name = f"shard-{shard_idx:05d}.bin"
            fpath = out_dir / name
            arr.tofile(str(fpath))
            shard_records.append(
                {
                    "name": name,
                    "tokens": int(arr.size),
                    "bytes": int(arr.nbytes),
                    "sha256": _sha256_file(fpath),
                }
            )
            shard_idx += 1

    def _emit_doc(pillar: str, text: str, max_tokens: int, *, sub_pillar: str | None = None) -> int:
        nonlocal kd_on_docs, kd_off_docs, replay_zero_assistant_docs, decon_dropped
        low = text.lower()
        if any(c in low for c in s3.HELD_OUT_EVAL_CODENAMES) or any(b in low for b in s3.OOD_FORBIDDEN_SUBSTRINGS):
            decon_dropped += 1
            return 0
        ids = tok.encode(text)
        if not ids:
            return 0
        # Reserve 1 slot for Dolma2 EOS boundary and cap single doc to <= 8192 context window
        if max_tokens <= 1:
            return 0
        cap = min(max_tokens - 1, 8191)
        if len(ids) > cap:
            ids = ids[:cap]
        ids.append(eos_id)
        for m in KD_SKIP_MARKERS:
            if m in text:
                marker_hits[m] += 1
        if pillar == "reasoning_code_math_mcp_if":
            assert not any(m in text for m in KD_SKIP_MARKERS), "kd_skip_marker leaked into Reasoning KD-ON pillar!"
            kd_on_docs += 1
        elif pillar == "stage2_base_replay_ce_only":
            assert marks.ANSWER_OPEN not in text and marks.QUESTION_OPEN not in text
            replay_zero_assistant_docs += 1
            kd_off_docs += 1
        else:
            kd_off_docs += 1
        packed_docs.append((pillar, ids))
        n = len(ids)
        actual_pillar_tokens[pillar] += n
        doc_counts[pillar] += 1
        if sub_pillar is not None:
            actual_sub_tokens[sub_pillar] += n
        return n

    # 1. Reasoning/Code/Math/MCP/IF (42%, KD ON)
    real_docs_used = 0
    synthetic_docs_used = 0
    r_idx = 0
    for sub_pillar, sub_budget in reasoning_sub_budgets.items():
        while actual_sub_tokens[sub_pillar] < sub_budget:
            rem = sub_budget - actual_sub_tokens[sub_pillar]
            txt, used_real = _make_reasoning_doc(sub_pillar, r_idx, rng, doc_pool)
            r_idx += 1
            emitted = _emit_doc("reasoning_code_math_mcp_if", txt, rem, sub_pillar=sub_pillar)
            if emitted > 0:
                if used_real:
                    real_docs_used += 1
                else:
                    synthetic_docs_used += 1
            elif rem <= 1:
                break

    # 2. Watchdog CE-only (28%, KD OFF via <policy> & ostrom_audit_v1)
    w_idx = 0
    w_budget = pillar_budgets["watchdog_ce_only"]
    while actual_pillar_tokens["watchdog_ce_only"] < w_budget:
        rem = w_budget - actual_pillar_tokens["watchdog_ce_only"]
        txt, used_real = _make_watchdog_ce_doc(w_idx, offline_traces, doc_pool)
        w_idx += 1
        emitted = _emit_doc("watchdog_ce_only", txt, rem)
        if emitted > 0:
            if used_real:
                real_docs_used += 1
            else:
                synthetic_docs_used += 1
        elif rem <= 1:
            break

    # 3. Voltaire/Swift Voice CE-only (10%, KD OFF via <voice_ce_only>)
    v_idx = 0
    v_budget = pillar_budgets["voice_ce_only"]
    while actual_pillar_tokens["voice_ce_only"] < v_budget:
        rem = v_budget - actual_pillar_tokens["voice_ce_only"]
        txt = _make_voice_ce_doc(synth, v_idx, rng)
        v_idx += 1
        emitted = _emit_doc("voice_ce_only", txt, rem)
        if emitted > 0:
            synthetic_docs_used += 1
        elif rem <= 1:
            break

    # 4. Stage-2 Base Replay CE-only (20%, KD OFF via zero assistant spans)
    b_idx = 0
    b_budget = pillar_budgets["stage2_base_replay_ce_only"]
    while actual_pillar_tokens["stage2_base_replay_ce_only"] < b_budget:
        rem = b_budget - actual_pillar_tokens["stage2_base_replay_ce_only"]
        txt, used_real = _make_base_replay_doc(b_idx, doc_pool)
        b_idx += 1
        emitted = _emit_doc("stage2_base_replay_ce_only", txt, rem)
        if emitted > 0:
            if used_real:
                real_docs_used += 1
            else:
                synthetic_docs_used += 1
        elif rem <= 1:
            break

    # Shuffle across all 4 pillars and bin-pack whole docs into 8K windows so:
    #   (a) 1-epoch Stage 3A never suffers sequential pillar forgetting (e.g. ending on raw replay), and
    #   (b) zero Watchdog/Voice/Reasoning docs get split across an 8,192-token window boundary!
    rng.shuffle(packed_docs)
    ctx_window = 8192
    cur_pos = 0
    pending: list[tuple[str, list[int]]] = list(packed_docs)
    i_scan = 0
    while pending:
        rem_win = ctx_window - cur_pos
        picked_idx: int | None = None
        # First-fit lookahead (up to 64 docs) to keep 8K windows tightly packed with whole docs
        for j in range(min(64, len(pending))):
            if len(pending[j][1]) <= rem_win:
                picked_idx = j
                break
        if picked_idx is None:
            if cur_pos > 0:
                # Pad remaining window tail with EOS so next doc starts cleanly at window offset 0
                shard_buf.extend([eos_id] * rem_win)
                cur_pos = 0
                _flush_shard(force=False)
                continue
            picked_idx = 0
        _, d_ids = pending.pop(picked_idx)
        shard_buf.extend(d_ids)
        cur_pos = (cur_pos + len(d_ids)) % ctx_window
        i_scan += 1
        if i_scan % 64 == 0:
            _flush_shard(force=False)

    _flush_shard(force=True)
    actual_total = sum(actual_pillar_tokens.values())
    total_emitted_docs = real_docs_used + synthetic_docs_used
    manifest.update(
        {
            "total_tokens": actual_total,
            "pillar_tokens": actual_pillar_tokens,
            "pillar_shares": {k: round(v / max(1, actual_total), 4) for k, v in actual_pillar_tokens.items()},
            "reasoning_sub_pillar_tokens": actual_sub_tokens,
            "reasoning_sub_pillar_shares": {k: round(v / max(1, actual_total), 4) for k, v in actual_sub_tokens.items()},
            "doc_counts": doc_counts,
            "real_library_docs": real_docs_used,
            "synthetic_fallback_docs": synthetic_docs_used,
            "real_library_share": round(real_docs_used / max(1, total_emitted_docs), 4),
            "real_sources_used": doc_pool.used_sources(),
            "max_doc_repeats": doc_pool.max_doc_repeats(),
            "selective_kd_verification": {
                "kd_on_docs": kd_on_docs,
                "kd_off_docs": kd_off_docs,
                "replay_zero_assistant_docs": replay_zero_assistant_docs,
                "marker_hits": marker_hits,
            },
            "decon_dropped": decon_dropped,
            "shards": shard_records,
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Charter v3.5 Stage 3A 0.65B Selective-KD Dolma2 megashard.")
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOTAL_TOKENS)
    ap.add_argument("--smoke-tokens", type=int, default=None, help="Fast local smoke override (e.g. 200000).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tokeniser-dir", type=Path, default=DEFAULT_TOKENISER_DIR)
    ap.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    ap.add_argument("--offline-teacher-jsonl", type=Path, default=None, help="Optional Olmo-3.1-32B-Instruct drafted Watchdog JSONL.")
    ap.add_argument("--use-pg-library", action="store_true", help="Stream verified commercial-clean docs from live Postgres/Azure library-private.")
    ap.add_argument(
        "--max-docs-per-source",
        type=int,
        default=DEFAULT_MAX_DOCS_PER_SOURCE,
        help=f"Maximum unique docs streamed per Postgres source (default: {DEFAULT_MAX_DOCS_PER_SOURCE}).",
    )
    ap.add_argument("--no-v10-decon", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    eff_tokens = int(args.smoke_tokens if args.smoke_tokens is not None else args.tokens)
    manifest = build_stage3a_megashard(
        total_tokens=eff_tokens,
        out_dir=args.out_dir,
        tokeniser_dir=args.tokeniser_dir,
        shard_tokens=int(args.shard_tokens),
        seed=int(args.seed),
        offline_teacher_jsonl=args.offline_teacher_jsonl,
        use_pg_library=bool(args.use_pg_library),
        max_docs_per_source=int(args.max_docs_per_source),
        use_v10_decon=not args.no_v10_decon,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
