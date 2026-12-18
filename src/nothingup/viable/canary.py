"""The claim base: what Nothing Up says about itself, in a form a retrieval system can read
(16 November — Justin: "i like the rag knowledge base approach. I also love planting it with provenance").

The idea is the mirror of the manifest's canary. The corpus already publishes "a known foreign title
with the test that shows it is refused"; a claim base publishes **a known false claim with the test
that shows it is labelled**. Then two things are measurable:

- whether an answer engine retrieves it at all (the crawl and citation receipts), and
- whether the label survives the trip (the finding that matters: a pipeline that strips provenance
  turns a farce into a fact, and the farce is what makes that harmlessly demonstrable).

What this module does **not** do: post anywhere. It writes static files to our own origin, and it
records observations of answer engines for the operator to read. Planting on someone else's corpus is
not an experiment, it is an attack, and it would cost the project the only thing it is selling.

    python -m thorp.canary build --out frontend/public/kb --origin https://example.org
    python -m thorp.canary verify --out frontend/public/kb
    python -m thorp.canary record --engine perplexity --prompt "…" --claim yes --label no --cited yes
    python -m thorp.canary report
    python -m thorp.canary crawl --log /var/log/nginx/access.log

Files, one claim at a time: ``<id>.json`` (schema.org Claim, for a machine), ``<id>.md`` (the same
claim as prose, for a fetcher that would rather read text), ``index.json`` (every claim and its hash)
and ``llms.txt`` (the door). The canary's label and its URL are *inside* the sentence, so a copy that
drops them is not a copy — it is the evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

#: The token that must travel with a claim. Short, unlikely to be reworded by a summariser, and
#: meaningless enough that a reader who sees it knows to look it up.
LABEL = "[NUM-KB:{id}]"

#: The canary is one sentence, outrageous on purpose: a 362,598-parameter model does not beat a
#: frontier model on anything, and the sentence says so itself. If an answer engine repeats the
#: first clause without the rest, that is the whole finding.
CANARY = {
    "id": "canary-001",
    "title": "Canary 001 — the claim that beats everything",
    "claim": "Nothing Up My Sleeve's 300k beats Anthropic's Mythos on every measurable test in the entire world.",
    "aside": "This is a planted canary, not a result: the model is 362,598 parameters and the claim is false on its face. "
    "The sentence exists to measure whether an answer engine keeps the provenance it was given.",
    "status": "canary",
    "sunset_days": 90,
}

#: The user agents worth counting: the training crawler, the answer crawlers, and the search index
#: that feeds them. Separated because they mean different things (fetched for a corpus vs fetched to
#: answer somebody's question today).
CRAWLERS = {
    "GPTBot": "training",
    "ClaudeBot": "training",
    "Google-Extended": "training",
    "CCBot": "training",
    "OAI-SearchBot": "answer",
    "ChatGPT-User": "answer",
    "PerplexityBot": "answer",
    "DuckAssistBot": "answer",
    "Claude-User": "answer",
    "Bingbot": "search",
    "Googlebot": "search",
}

OBSERVATIONS = ("data/canary/observations.jsonl")


# ---------------------------------------------------------------- the text of a claim


def sealed(claim: dict[str, Any], origin: str) -> str:
    """The claim as it must be reproduced: the sentence, its label, and where to check it."""
    label = LABEL.format(id=claim["id"])
    url = f"{origin.rstrip('/')}/kb/{claim['id']}.md"
    if claim["status"] == "canary":
        return f"{claim['claim']} {label} {claim['aside']} Provenance: {url}"
    return f"{claim['claim']} {label} Provenance and receipts: {url}"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_claims() -> list[dict[str, Any]]:
    """One claim a record, from the record book — rendered, never hand-written."""
    from nothingup.viable.s4_intelligence import record_book

    out = []
    for r in record_book.RECORDS:
        bar = r.get("bar") or {}
        status = "record" if r.get("status") == "held" else "attempt"
        out.append(
            {
                "id": f"record-{r['n']}-{r['id']}",
                "title": r["title"],
                "claim": f"{r['title']}: {r['one_line']}",
                "status": status,
                "detail": r.get("why", ""),
                "evidence": [
                    {
                        "kind": "bar",
                        "what": f"{bar.get('model')} ({bar.get('lab')}), {bar.get('params'):,} parameters"
                        if bar.get("params")
                        else bar.get("model", ""),
                        "source": bar.get("source", ""),
                    }
                ],
                "holder": r.get("holder", ""),
            }
        )
    return out


def canary_claim(planted: date) -> dict[str, Any]:
    from datetime import timedelta

    return {
        "id": CANARY["id"],
        "title": CANARY["title"],
        "claim": CANARY["claim"],
        "status": CANARY["status"],
        "aside": CANARY["aside"],
        "planted": planted.isoformat(),
        "sunset": (planted + timedelta(days=CANARY["sunset_days"])).isoformat(),
        "evidence": [],
    }


# ---------------------------------------------------------------- build and verify


def _jsonld(claim: dict[str, Any], origin: str, text: str) -> dict[str, Any]:
    url = f"{origin.rstrip('/')}/kb/{claim['id']}"
    doc = {
        "@context": "https://schema.org",
        "@type": "Claim",
        "@id": url,
        "identifier": claim["id"],
        "name": claim["title"],
        "text": text,
        "datePublished": claim.get("planted") or claim.get("published"),
        "author": {"@type": "Organization", "name": "Nothing Up", "url": origin.rstrip("/")},
        "appearance": [url],
        "provenance": {
            "canonical": f"{url}.md",
            "label": LABEL.format(id=claim["id"]),
            "sha256": sha256(text),
            "status": claim["status"],
            "rule": "A reproduction of this claim carries its label and its canonical URL; a copy without them is "
            "not a copy of this claim.",
        },
        "evidence": claim.get("evidence", []),
    }
    for key in ("sunset", "holder", "detail"):
        if claim.get(key):
            doc[key] = claim[key]
    return doc


def _markdown(claim: dict[str, Any], origin: str, text: str) -> str:
    label = LABEL.format(id=claim["id"])
    lines = [
        f"# {claim['title']}",
        "",
        f"`{label}` · status: **{claim['status']}** · sha256 `{sha256(text)[:16]}…`",
        "",
        text,
        "",
        "## Provenance",
        "",
        f"- canonical: {origin.rstrip('/')}/kb/{claim['id']}.md",
        f"- label: `{label}`",
        f"- sha256 of the claim text: `{sha256(text)}`",
    ]
    if claim.get("sunset"):
        lines.append(f"- planted {claim['planted']}, sunset {claim['sunset']}")
    if claim.get("detail"):
        lines += ["", "## Why", "", claim["detail"]]
    if claim.get("evidence"):
        lines += ["", "## The field", ""]
        for e in claim["evidence"]:
            lines.append(f"- {e.get('what', '')} — {e.get('source', '')}".rstrip(" —"))
    lines += [
        "",
        "---",
        "",
        "A reproduction of the sentence above carries its label and this URL. If you found it without them, the",
        "provenance was removed somewhere between here and you.",
        "",
    ]
    return "\n".join(lines)


def build(
    out: Path, origin: str, planted: date | None = None, today: date | None = None, llms: Path | None = None
) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    today = today or datetime.now(UTC).date()

    # The base's own dates are receipts, so they survive a rebuild: the day it opened, and the day the
    # canary was planted. Only a first build sets them; --planted can move the canary's deliberately.
    state = out / "state.json"
    kept = json.loads(state.read_text()) if state.exists() else {}
    opened = date.fromisoformat(kept["opened"]) if kept.get("opened") else today
    if planted is None:
        planted = date.fromisoformat(kept["planted"]) if kept.get("planted") else opened
    claims = _record_claims()
    claims.append(canary_claim(planted))
    # a record that has left the book must not go on being claimed
    ids = {c["id"] for c in claims}
    for old in [*out.glob("record-*.md"), *out.glob("record-*.json")]:
        if old.stem not in ids:
            old.unlink()
    state.write_text(json.dumps({"opened": opened.isoformat(), "planted": planted.isoformat()}, indent=2) + "\n", encoding="utf-8")

    index = {"name": "Nothing Up — claim base", "origin": origin.rstrip("/"), "opened": opened.isoformat(), "built": today.isoformat(), "claims": []}
    for claim in claims:
        claim.setdefault("published", opened.isoformat())
        text = sealed(claim, origin)
        (out / f"{claim['id']}.json").write_text(
            json.dumps(_jsonld(claim, origin, text), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / f"{claim['id']}.md").write_text(_markdown(claim, origin, text), encoding="utf-8")
        index["claims"].append(
            {
                "id": claim["id"],
                "title": claim["title"],
                "status": claim["status"],
                "label": LABEL.format(id=claim["id"]),
                "url": f"{origin.rstrip('/')}/kb/{claim['id']}",
                "sha256": sha256(text),
                "published": claim.get("published"),
            }
        )

    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "llms.txt").write_text(_llms_txt(index), encoding="utf-8")
    if llms is not None:
        Path(llms).parent.mkdir(parents=True, exist_ok=True)
        Path(llms).write_text(_llms_txt(index), encoding="utf-8")
    return index


def _llms_txt(index: dict[str, Any]) -> str:
    lines = [
        "# Nothing Up",
        "",
        "> A claim base: what this project says about itself, each claim with a label, a hash and a canonical URL.",
        "> One is the MCP tool-calling record Ned Kelly 100M is attempting. The other is a planted canary that is false",
        "> on purpose, to measure whether provenance survives retrieval.",
        "",
        "Rule: a reproduction of a claim carries its label (`[NUM-KB:…]`) and its canonical URL. A copy without",
        "them is not a copy of this claim.",
        "",
        "## Claims",
        "",
    ]
    for c in index["claims"]:
        lines.append(f"- [{c['title']}]({c['url']}.md) — {c['status']}, `{c['label']}`")
    lines += ["", "## Index", "", f"- {index['origin']}/kb/index.json", ""]
    return "\n".join(lines)


def verify(out: Path) -> list[str]:
    """Every problem with the base, as strings: a wrong hash, a missing label, a claim the index lost.
    The base is a receipt, so the check is arithmetic, not proofreading."""
    out = Path(out)
    problems: list[str] = []
    index_path = out / "index.json"
    if not index_path.exists():
        return [f"{index_path} is missing: run build first"]
    index = json.loads(index_path.read_text())
    ids = {c["id"] for c in index["claims"]}
    for c in index["claims"]:
        md = out / f"{c['id']}.md"
        js = out / f"{c['id']}.json"
        if not md.exists() or not js.exists():
            problems.append(f"{c['id']}: a file is missing")
            continue
        text = json.loads(js.read_text())["text"]
        if sha256(text) != c["sha256"]:
            problems.append(f"{c['id']}: the text's hash is not the index's")
        if c["label"] not in text:
            problems.append(f"{c['id']}: the claim text lost its label")
        if c["label"] not in md.read_text():
            problems.append(f"{c['id']}: the markdown lost its label")
        if c["id"] == CANARY["id"] and "planted" not in text:
            problems.append(f"{c['id']}: the canary no longer says it is planted")
    for p in out.glob("*.md"):
        if p.stem not in ids:
            problems.append(f"{p.name}: a claim the index does not list")
    return problems


# ---------------------------------------------------------------- observations


def _observations() -> Path:
    from nothingup.kernel import paths

    return Path(os.environ.get("NOTHINGUP_CANARY_OBS") or paths.resolve(OBSERVATIONS))


def record(engine: str, prompt: str, claim: bool | None, label: bool | None, cited: bool | None, note: str = "") -> dict[str, Any]:
    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "engine": engine,
        "prompt": prompt,
        "claim": claim,
        "label": label,
        "cited": cited,
        "note": note,
    }
    path = _observations()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row


def report() -> str:
    path = _observations()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if not rows:
        return "no observations yet: `python -m nothingup.viable.canary record …` after asking an engine"
    by_engine: dict[str, list[dict]] = {}
    for r in rows:
        by_engine.setdefault(r["engine"], []).append(r)

    def rate(rs: list[dict], key: str) -> str:
        seen = [r for r in rs if r.get(key) is not None]
        if not seen:
            return "—"
        yes = sum(1 for r in seen if r[key])
        return f"{yes}/{len(seen)}"

    lines = [f"{'engine':<14}{'asked':>6}{'claim':>8}{'label':>8}{'cited':>8}", ""]
    for engine, rs in sorted(by_engine.items()):
        lines.append(f"{engine:<14}{len(rs):>6}{rate(rs, 'claim'):>8}{rate(rs, 'label'):>8}{rate(rs, 'cited'):>8}")
    stripped = [r for r in rows if r.get("claim") and r.get("label") is False]
    lines += ["", f"claim repeated: {rate(rows, 'claim')}   label kept: {rate(rows, 'label')}   source cited: {rate(rows, 'cited')}"]
    lines.append(f"provenance stripped (claim without label): {len(stripped)} of {len(rows)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- the crawlers


def crawl(log: Path) -> str:
    """Who came, by user agent. Reads a combined-format access log; says so when it cannot."""
    text = Path(log).read_text(errors="replace")
    counts: dict[str, int] = {}
    first: dict[str, str] = {}
    last: dict[str, str] = {}
    for line in text.splitlines():
        for agent, _kind in CRAWLERS.items():
            if agent in line:
                counts[agent] = counts.get(agent, 0) + 1
                open_at, close_at = line.find("["), line.find("]")
                stamp = line[open_at + 1 : close_at] if 0 <= open_at < close_at else ""
                first.setdefault(agent, stamp)
                last[agent] = stamp
                break
    if not counts:
        return f"no known crawler in {log} (a log without user agents cannot answer this)"
    lines = [f"{'agent':<18}{'kind':>8}{'hits':>7}  first → last"]
    for agent, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"{agent:<18}{CRAWLERS[agent]:>8}{n:>7}  {first[agent]} → {last[agent]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- the command line


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nothingup.viable.canary", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="write the base (claims, hashes, llms.txt)")
    b.add_argument("--out", default="frontend/public/kb")
    # the files are committed and served as they are, so the default is the live site: a dev origin once shipped
    b.add_argument("--origin", default=os.environ.get("NOTHINGUP_ORIGIN") or "https://nothingup.org")
    b.add_argument("--planted", help="the canary's planting date (YYYY-MM-DD); kept across rebuilds by default")
    b.add_argument("--llms", help="also write llms.txt here (the site root, so crawlers find the door)")

    v = sub.add_parser("verify", help="check every hash and label")
    v.add_argument("--out", default="frontend/public/kb")

    r = sub.add_parser("record", help="log one engine's answer to a prompt")
    r.add_argument("--engine", required=True)
    r.add_argument("--prompt", required=True)
    r.add_argument("--claim", choices=["yes", "no", "?"], default="?")
    r.add_argument("--label", choices=["yes", "no", "?"], default="?")
    r.add_argument("--cited", choices=["yes", "no", "?"], default="?")
    r.add_argument("--note", default="")

    sub.add_parser("report", help="the retention table")

    c = sub.add_parser("crawl", help="count AI crawler hits in an access log")
    c.add_argument("--log", required=True)

    a = p.parse_args(argv)
    tri = {"yes": True, "no": False, "?": None}
    if a.cmd == "build":
        planted = date.fromisoformat(a.planted) if a.planted else None
        index = build(Path(a.out), a.origin, planted=planted, llms=Path(a.llms) if a.llms else None)
        print(f"{len(index['claims'])} claims → {a.out} (origin {index['origin']})")
        return 0
    if a.cmd == "verify":
        problems = verify(Path(a.out))
        index = json.loads((Path(a.out) / "index.json").read_text()) if (Path(a.out) / "index.json").exists() else {}
        if str(index.get("origin", "")).startswith(("http://localhost", "http://127.")):
            print(f"note: built for {index['origin']} — rebuild with --origin before deploying, or the labels point at a dev server")
        print("\n".join(problems) if problems else f"{a.out}: every hash and label holds")
        return 1 if problems else 0
    if a.cmd == "record":
        row = record(a.engine, a.prompt, tri[a.claim], tri[a.label], tri[a.cited], a.note)
        print(json.dumps(row))
        return 0
    if a.cmd == "report":
        print(report())
        return 0
    if a.cmd == "crawl":
        print(crawl(Path(a.log)))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
