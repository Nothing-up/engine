"""IFBench (Pyatkin et al., 2025, AllenAI `allenai/IFBench_test`): 300 out-of-domain instruction-following prompts
evaluated with AllenAI's 58 OOD + 25 classic programmatic verifiers (`nothingup.eval.ifbench_eval`, Apache-2.0).

Computes both `prompt_loose` (the official IFBench headline metric reported by AllenAI and Artificial Analysis)
and `prompt_strict`, plus `instruction_loose` and `instruction_strict`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

VERSION = 1
FULL_COUNT = 300


def cache_path() -> Path:
    d = paths.data_dir() / "benchmarks" / "ifbench"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "ifbench_test.parquet"
    if not p.exists():
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import hf_hub_download

        src = hf_hub_download("allenai/IFBench_test", "data/train-00000-of-00001.parquet", repo_type="dataset")
        p.write_bytes(Path(src).read_bytes())
    return p


def load_cases(limit: int | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(cache_path()).to_pylist()
    rows.sort(key=lambda r: int(r["key"]) if str(r["key"]).isdigit() else str(r["key"]))
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows
    step = max(1, len(rows) // limit)
    return rows[::step][:limit]


def _seed_langdetect() -> None:
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    r_no_first = "\n".join(r[1:]).strip()
    r_no_last = "\n".join(r[:-1]).strip()
    r_no_both = "\n".join(r[1:-1]).strip()
    rev = response.replace("*", "")
    return [
        response,
        rev,
        r_no_first,
        r_no_last,
        r_no_both,
        r_no_first.replace("*", ""),
        r_no_last.replace("*", ""),
        r_no_both.replace("*", ""),
    ]


def check_row(row: dict[str, Any], response: str) -> dict[str, Any]:
    """Evaluate one `IFBench_test` row under both strict and loose rules."""
    from nothingup.eval.ifbench_eval import instructions_registry as reg

    _seed_langdetect()
    resp = response or ""
    if "</think>" in resp:
        resp = resp.split("</think>", 1)[1].strip()

    strict_list: list[bool] = []
    loose_list: list[bool] = []
    variants = _loose_variants(resp) if resp.strip() else []
    details: list[dict[str, Any]] = []

    for iid, raw_kw in zip(row["instruction_id_list"], row["kwargs"], strict=True):
        cls = reg.INSTRUCTION_DICT[iid]
        inst = cls(iid)
        clean_kw = {k: v for k, v in (raw_kw or {}).items() if v is not None}
        try:
            inst.build_description(**clean_kw)
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=row["prompt"])
            ok_strict = bool(resp.strip() and inst.check_following(resp))
            ok_loose = ok_strict or any(bool(v.strip() and inst.check_following(v)) for v in variants[1:])
        except Exception as e:  # noqa: BLE001
            ok_strict = False
            ok_loose = False
            details.append({"instruction": iid, "strict": False, "loose": False, "error": f"{type(e).__name__}: {e}"})
            strict_list.append(False)
            loose_list.append(False)
            continue
        strict_list.append(ok_strict)
        loose_list.append(ok_loose)
        details.append({"instruction": iid, "strict": ok_strict, "loose": ok_loose})

    return {
        "key": row["key"],
        "prompt_strict": all(strict_list) if strict_list else False,
        "prompt_loose": all(loose_list) if loose_list else False,
        "strict_list": strict_list,
        "loose_list": loose_list,
        "checks": details,
    }


def score_responses(cases: list[dict[str, Any]], responses: list[str], stopped_flags: list[bool] | None = None) -> dict[str, Any]:
    p_strict = p_loose = i_strict = i_loose = i_total = 0
    rows_out: list[dict[str, Any]] = []
    for row, resp in zip(cases, responses, strict=True):
        res = check_row(row, resp)
        p_strict += int(res["prompt_strict"])
        p_loose += int(res["prompt_loose"])
        i_strict += sum(res["strict_list"])
        i_loose += sum(res["loose_list"])
        i_total += len(res["strict_list"])
        rows_out.append(res)

    n = len(cases) or 1
    pl = p_loose / n
    ps = p_strict / n
    se = math.sqrt(pl * (1.0 - pl) / n) if n > 1 else 0.0
    stopped_rate = (sum(int(x) for x in stopped_flags) / n) if stopped_flags is not None else 1.0
    metrics = {
        "ifbench/prompt_loose": round(pl, 6),
        "ifbench/prompt_strict": round(ps, 6),
        "ifbench/instruction_loose": round(i_loose / max(1, i_total), 6),
        "ifbench/instruction_strict": round(i_strict / max(1, i_total), 6),
        "ifbench/n": float(len(cases)),
        "ifbench/se": round(se, 6),
        "ifbench/stopped": round(stopped_rate, 6),
    }
    return {"metrics": metrics, "rows": rows_out}
