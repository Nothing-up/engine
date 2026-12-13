"""S5 at the company's level: five categories of policy, one per article of the charter (22 November).

The Liberty Machine's own five groups (text, ship, voyage, spend, record: metasystem.s5_policy_categories) answer the questions a
voyage asks, so they govern the lab. The company is one level up, with the charter (docs/legal/charter-of-purposes.md) as
its identity and the board of three directors as its policy-maker:

    purpose   Article One    what do we build and teach, and in what order?
    lab       Article Two    how is a model made, and what must be written down?   (the 26 live policies sit here)
    recall    Article Three  what may be released, and who can stop it?
    licence   Article Four   what is free, what asks first, and what does the company hold?
    garden    Article Five   where does the money come from and go, and who watches whom?

`payload()` is what /api/liberty-machine/company serves: each category with the question it answers, who decides it, and
what sits beneath it. Lab's items are the live policies (metasystem.s5_policies, by their group); the other four's are
metasystem.s5_company_policies, each with its proposal read live (open, signed, declined, withdrawn). The deciders are a
recommendation until the board exists (proposal 91 asks for them); the machine does not yet refuse a decision for want
of the right signatures. Not legal advice.

    uv run thorp company            # the five categories and what is beneath them
"""

from __future__ import annotations

STATUSES = ("decided", "proposed", "owed", "charter")


def _rows(sql: str) -> list[dict]:
    from sqlalchemy import text

    from nothingup.viable import store

    with store.session() as s:
        return [dict(r._mapping) for r in s.execute(text(sql))]


def _lab() -> dict:
    """Lab's items: the live policies grouped by the lab's five groups, with the audit's enforcement read live."""
    from nothingup.viable import liberty_machine as lm

    try:  # the decisions behind each policy (18 November); no store, no links, the list still reads
        from nothingup.viable import decisions

        backing = decisions.links_by_policy()
    except Exception:  # noqa: BLE001
        backing = {}
    groups = []
    for c in lm.policy_categories():
        items = []
        for k, p in lm.POLICIES.items():
            if p.category != c["key"]:
                continue
            items.append(
                {
                    "key": k,
                    "statement": p.statement,
                    "adopted": p.adopted,
                    "enforced": lm.enforced(k),
                    "where": p.where,
                    "decisions": backing.get(k, []),
                }
            )
        groups.append({"key": c["key"], "name": c["name"], "about": c["about"], "policies": items})
    return {"groups": groups, "policies": sum(len(g["policies"]) for g in groups)}


def payload() -> dict:
    cats = _rows(
        "select key, name, article, question, about, decider from metasystem.s5_company_categories order by ordinal, key"
    )
    items = _rows(
        "select cp.key, cp.company_category as category, cp.title, cp.says, cp.status, cp.basis, cp.proposal_id, "
        "pr.status as proposal_status, pr.title as proposal_title, pr.asks as proposal_asks, pr.why as proposal_why, "
        "pr.filed_at as proposal_filed_at, pr.words as proposal_words "
        "from metasystem.s5_company_policies cp left join metasystem.s5_proposals pr on pr.id = cp.proposal_id "
        "order by cp.company_category, cp.ordinal, cp.key"
    )
    for i in items:
        if i["proposal_filed_at"] is not None:
            i["proposal_filed_at"] = i["proposal_filed_at"].isoformat()
    lab = _lab()
    out = []
    for c in cats:
        mine = [i for i in items if i["category"] == c["key"]]
        counts = {s: sum(1 for i in mine if i["status"] == s) for s in STATUSES}
        entry = {**c, "counts": counts, "items": mine}
        if c["key"] == "lab":
            entry["groups"] = lab["groups"]
            entry["counts"] = {**counts, "live": lab["policies"], "enforced": sum(
                1 for g in lab["groups"] for p in g["policies"] if p["enforced"]
            )}
        out.append(entry)

    return {"categories": out, "statuses": list(STATUSES)}


def main(argv: list[str] | None = None) -> int:
    d = payload()
    for c in d["categories"]:
        n = c["counts"]
        print(f"{c['name']:<8} {c['article']}  ·  {c['question']}")
        print(f"         decides: {c['decider']}")
        if c["key"] == "lab":
            print(f"         {n['live']} live policies ({n['enforced']} enforced), in {len(c['groups'])} groups")
        print("         " + ", ".join(f"{k} {v}" for k, v in n.items() if k in STATUSES and v))
        for i in c["items"]:
            tag = f"#{i['proposal_id']} {i['proposal_status']}" if i["proposal_id"] else ""
            print(f"           [{i['status']:<8}] {i['title']}  {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
