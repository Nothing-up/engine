"""The evaluator catalogue in Postgres. Add a name here and the next ensure() makes it selectable."""

from __future__ import annotations

from sqlalchemy import text

from nothingup.kernel import protocols as _protocols

store = _protocols.hook_proxy("store_mod")
from nothingup.eval.evaluators import NAMES  # noqa: E402

GROUPS = {
    "ce_bpb": "language", "probes": "language", "bpb_split": "language", "samples": "language",
    "blimp": "language", "content_probe": "language", "search": "reasoning",
    "logic": "reasoning", "logic40": "reasoning", "crowns": "reasoning", "reasoning": "reasoning",
    "proofwriter": "reasoning", "ruletaker": "reasoning", "logiqa": "reasoning",
    "ifeval": "industry", "arc": "industry", "arc_ai2": "industry", "when2call": "tools",
    "bfcl": "tools", "tools": "tools", "goal_ladder": "goals", "goal_ladder_general": "goals",
    "goal_ladder_tools": "tools", "goal_ladder_terminal": "terminal",
    "stars": "heads", "nevermore": "heads", "cards": "heads", "pips": "heads", "shapes": "heads",
    "discovery": "probes", "laws": "probes", "successor": "probes", "soundings": "probes",
    "moe": "probes", "maths": "probes", "plato": "probes", "francis": "probes", "script": "probes",
    "curiosity": "probes", "answers": "return", "question_gain": "return",
    "au_talk": "language",
    "task_bpb": "tools",
    "niah_bpb": "reasoning",
    "ontology_v2": "tools",
    "aa_safety": "industry",
    "bfcl_v4": "tools",
    "mcp_schema_needle": "tools",
    "ifbench": "industry",
    "aa_omniscience": "industry",
    "gpqa_diamond": "industry",
    "math500": "industry",
    "mmlu_pro": "industry",
    "multi_if": "industry",
    "casereportbench": "industry",
    "bfcl_v3": "tools",
    "tau2_telecom": "tools",
    "tau2_retail": "tools",
    "inference_bench": "industry",
    "nanobeir_en": "industry",
    "mkqa_en": "industry",
    "attractors": "probes",
    "kombine": "probes",
    "graphwalks": "industry",
    "heads_v2": "heads",
}


def ensure() -> None:
    """Put every evaluator the code knows into the table (the table itself is a migration: `e4p7h0i3l6d9`)."""
    with store.session() as s:
        for key in NAMES:
            s.execute(text("""insert into metasystem.s3_evaluators(key,label,"group") values (:k,:l,:g)
                on conflict (key) do update set label=excluded.label, "group"=excluded."group", updated_at=now()"""),
                {"k": key, "l": key.replace("_", " ").replace("-", " ").title(), "g": GROUPS.get(key, "other")})


def all_rows() -> list[dict]:
    ensure()
    with store.session() as s:
        rows = s.execute(text('select key,label,"group",enabled from metasystem.s3_evaluators order by "group",key')).mappings().all()
    return [dict(r) for r in rows]
