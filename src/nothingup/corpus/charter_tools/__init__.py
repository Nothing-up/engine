"""Canonical charter pack tooling: decontamination, hashing, diversity gates, and cloud registration."""

from __future__ import annotations

from nothingup.corpus.charter_tools.decon import (
    DEFAULT_BENCHMARK_SPLITS,
    GLAIVE_RE,
    WORD_RE,
    Decontaminator,
    SplitSpec,
    diversity_stats,
    extract_strings,
    ngrams_13,
    norm_words,
)
from nothingup.corpus.charter_tools.gates import (
    _pct,
    assert_sft_gate,
    assert_simpo_gate,
    dedup_by_chosen_cap,
    percentile,
)
from nothingup.corpus.charter_tools.hashing import (
    dedup_prompts,
    est_tok,
    sha256_file,
    write_jsonl_manifest,
)
from nothingup.corpus.charter_tools.registry import (
    register_charter_packs,
    upload_charter_assets,
)

__all__ = [
    "DEFAULT_BENCHMARK_SPLITS",
    "GLAIVE_RE",
    "WORD_RE",
    "Decontaminator",
    "SplitSpec",
    "_pct",
    "assert_sft_gate",
    "assert_simpo_gate",
    "dedup_by_chosen_cap",
    "dedup_prompts",
    "diversity_stats",
    "est_tok",
    "extract_strings",
    "ngrams_13",
    "norm_words",
    "percentile",
    "register_charter_packs",
    "sha256_file",
    "upload_charter_assets",
    "write_jsonl_manifest",
]
