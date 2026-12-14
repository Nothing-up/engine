"""The provider chamber: verified compute buys voice, and the voice is spent quadratically.

The first slice of the design Justin approved on 16 November: "no money just compute for votes". A provider's
**verified compute** is the training tokens of its finished runs in an epoch's work window; the epoch's fixed
credit budget is split by that share; a ballot costs `votes²` credits. Credits are not money, not transferable
and not redeemable, and they expire with the epoch.

Only Justin files the proposals: `add_proposal` refuses without an open epoch, and the API that calls it is on
the dashboard's gated list. A provider votes with a ballot key, issued once from the S5 page and kept only as a
SHA-256 hash here.

Tables (migration f4b8c1d6e2a9): `metasystem.s5_providers`, `metasystem.s5_vote_epochs`, `metasystem.s5_provider_voice`, `metasystem.s5_ballots`; and
`metasystem.s5_proposals.vote_epoch` ties a proposal to the epoch it was filed in. The votes are secret while the epoch is
open: `chamber()` returns turnout and the proposals, never a per-proposal tally until the epoch is closed.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from nothingup.viable import store

BUDGET = 10_000  # credits an epoch mints, split by verified compute
DAYS = 14  # how long an epoch stays open
WORK_DAYS = 30  # the window of finished runs the credits are read from

PROPOSAL_COLS = "id, filed_at, filed_by, area, title, asks, why, status, decided_at, words, vote_epoch"


def cost(votes: int) -> int:
    """Quadratic cost: v votes cost v² credits."""
    v = int(votes)
    if v < 0:
        raise ValueError("votes cannot be negative")
    return v * v


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


def _epoch_row(row) -> dict:
    d = dict(row._mapping)
    for k in ("opens_at", "closes_at", "work_from", "work_to", "created_at"):
        if d.get(k) is not None:
            d[k] = d[k].isoformat()
    return d


def providers() -> list[dict]:
    with store.session() as s:
        rows = s.execute(text("select provider_id, name, kind, hardware_match, active, created_at, token_hash is not null as has_key from metasystem.s5_providers order by provider_id")).all()
    out = []
    for r in rows:
        d = dict(r._mapping)
        d["created_at"] = d["created_at"].isoformat() if d.get("created_at") else None
        out.append(d)
    return out


def add_provider(provider_id: str, name: str, hardware_match: str, kind: str = "external") -> dict:
    pid = (provider_id or "").strip().lower().replace(" ", "-")
    if not pid or not (name or "").strip() or not (hardware_match or "").strip():
        raise ValueError("a provider needs an id, a name and a hardware match")
    with store.session() as s:
        s.execute(
            text(
                "insert into metasystem.s5_providers (provider_id, name, kind, hardware_match) values (:pid, :name, :kind, :match) "
                "on conflict (provider_id) do update set name = excluded.name, kind = excluded.kind, hardware_match = excluded.hardware_match"
            ),
            {"pid": pid, "name": name.strip(), "kind": kind.strip() or "external", "match": hardware_match.strip()},
        )
    return next(p for p in providers() if p["provider_id"] == pid)


def issue_token(provider_id: str) -> str:
    """Make a new ballot key for a provider; returns it once, keeps only its hash."""
    token = secrets.token_urlsafe(24)
    with store.session() as s:
        r = s.execute(text("update metasystem.s5_providers set token_hash = :h where provider_id = :pid"), {"h": _hash(token), "pid": provider_id})
        if not r.rowcount:
            raise ValueError(f"no provider {provider_id!r}")
    return token


def _check_provider_active(s, provider_id: str) -> None:
    row = s.execute(text("select active from metasystem.s5_providers where provider_id = :pid"), {"pid": provider_id}).first()
    if row is None:
        raise ValueError(f"no provider {provider_id!r}")
    if not row.active:
        raise ValueError("this provider is not active")


def _check_token(s, provider_id: str, token: str) -> None:
    row = s.execute(text("select token_hash, active from metasystem.s5_providers where provider_id = :pid"), {"pid": provider_id}).first()
    if row is None:
        raise ValueError(f"no provider {provider_id!r}")
    if not row.active:
        raise ValueError("this provider is not active")
    if not row.token_hash or not secrets.compare_digest(row.token_hash, _hash(token or "")):
        raise ValueError("that ballot key does not match this provider")


def current_epoch() -> dict | None:
    with store.session() as s:
        row = s.execute(text("select * from metasystem.s5_vote_epochs where status = 'open' order by epoch_id desc limit 1")).first()
    return _epoch_row(row) if row else None


def latest_epoch() -> dict | None:
    with store.session() as s:
        row = s.execute(text("select * from metasystem.s5_vote_epochs order by epoch_id desc limit 1")).first()
    return _epoch_row(row) if row else None


def _snapshot(epoch_id: int, work_from: datetime, work_to: datetime, budget: int) -> list[dict]:
    """Read the finished runs in the window and split the budget by verified training tokens."""
    with store.session() as s:
        rows = s.execute(
            text(
                """
                select p.provider_id, coalesce(sum(r.tokens_seen), 0)::bigint as units
                  from metasystem.s5_providers p
                  left join fleet.runs r
                    on r.status = 'finished'
                   and r.started ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
                   and r.started::timestamptz >= :wfrom
                   and r.started::timestamptz < :wto
                   and r.hardware ilike p.hardware_match
                 where p.active
                 group by p.provider_id
                 order by p.provider_id
                """
            ),
            {"wfrom": work_from, "wto": work_to},
        ).all()
        total = sum(int(r.units or 0) for r in rows)
        out = []
        for r in rows:
            units = int(r.units or 0)
            credits = int(budget * units / total) if total else 0
            out.append({"provider_id": r.provider_id, "verified_units": units, "credits": credits})
        s.execute(
            text(
                "insert into metasystem.s5_provider_voice (epoch_id, provider_id, verified_units, credits) "
                "values (:e, :p, :u, :c)"
            ),
            [{"e": epoch_id, "p": x["provider_id"], "u": x["verified_units"], "c": x["credits"]} for x in out],
        )
    return out


def open_epoch(by: str, days: int = DAYS, budget: int = BUDGET, work_days: int = WORK_DAYS) -> dict:
    """Open one epoch, snapshot its credits, and return it. One open epoch at a time."""
    if current_epoch():
        raise ValueError("an epoch is already open: close it first")
    days, budget, work_days = max(1, int(days)), max(1, int(budget)), max(1, int(work_days))
    now = _now()
    work_from = now - timedelta(days=work_days)
    with store.session() as s:
        row = s.execute(
            text(
                "insert into metasystem.s5_vote_epochs (opens_at, closes_at, work_from, work_to, credit_budget, created_by) "
                "values (:o, :c, :wf, :wt, :b, :by) returning *"
            ),
            {"o": now, "c": now + timedelta(days=days), "wf": work_from, "wt": now, "b": budget, "by": (by or "justin").strip()},
        ).one()
    _snapshot(int(row.epoch_id), work_from, now, budget)
    return _epoch_row(row)


def close_epoch() -> dict:
    """Close the open epoch; the tally becomes readable and no more votes are taken."""
    epoch = current_epoch()
    if not epoch:
        raise ValueError("no epoch is open")
    with store.session() as s:
        s.execute(text("update metasystem.s5_vote_epochs set status = 'closed' where epoch_id = :e and status = 'open'"), {"e": epoch["epoch_id"]})
    got = latest_epoch()
    assert got is not None
    return got


def add_proposal(by: str, title: str, asks: str, why: str = "", area: str = "") -> dict:
    """File a proposal into the open epoch. The API that calls this is Justin-only."""
    epoch = current_epoch()
    if not epoch:
        raise ValueError("no epoch is open: open one before filing a proposal")
    if not (title or "").strip() or not (asks or "").strip():
        raise ValueError("a proposal needs a title and something it asks")
    with store.session() as s:
        row = s.execute(
            text(
                f"insert into metasystem.s5_proposals (filed_by, area, title, asks, why, vote_epoch) "
                f"values (:by, :area, :title, :asks, :why, :epoch) returning {PROPOSAL_COLS}"
            ),
            {"by": (by or "Justin").strip(), "area": (area or "").strip(), "title": title.strip(), "asks": asks.strip(), "why": (why or "").strip(), "epoch": epoch["epoch_id"]},
        ).one()
    return dict(row._mapping)


def _turnout(s, epoch_id: int) -> dict:
    row = s.execute(
        text("select count(distinct provider_id)::int as providers, coalesce(sum(cost), 0)::int as credits from metasystem.s5_ballots where epoch_id = :e"),
        {"e": epoch_id},
    ).one()
    return {"providers": row.providers, "credits": row.credits}


def _results(s, epoch_id: int) -> list[dict]:
    rows = s.execute(
        text(
            "select proposal_id, sum(votes)::int as votes, count(*)::int as providers, sum(cost)::int as credits "
            "from metasystem.s5_ballots where epoch_id = :e group by proposal_id order by votes desc, proposal_id"
        ),
        {"e": epoch_id},
    ).all()
    return [dict(r._mapping) for r in rows]


def _earnings(s, epoch: dict, voice: list) -> dict:
    """Cumulative credits by day across the epoch: the work window earns, the voting window is flat."""
    wf = datetime.fromisoformat(epoch["work_from"])
    wt = datetime.fromisoformat(epoch["work_to"])
    closes = datetime.fromisoformat(epoch["closes_at"])
    opens = datetime.fromisoformat(epoch["opens_at"])
    day = wf.date()
    end = max(wt.date(), closes.date())
    days: list[str] = []
    while day <= end and len(days) < 370:
        days.append(day.isoformat())
        day += timedelta(days=1)
    by_day: dict[str, dict[str, int]] = {}
    for r in s.execute(
        text(
            "select (r.started::timestamptz at time zone 'UTC')::date as d, p.provider_id, "
            "coalesce(sum(r.tokens_seen), 0)::bigint as tokens "
            "from fleet.runs r join metasystem.s5_providers p on r.hardware ilike p.hardware_match "
            "where r.status = 'finished' and r.started ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}' "
            "and r.started::timestamptz >= :wf and r.started::timestamptz < :wt "
            "group by d, p.provider_id"
        ),
        {"wf": wf, "wt": wt},
    ).all():
        by_day.setdefault(str(r.d), {})[r.provider_id] = int(r.tokens or 0)
    series = []
    for v in voice:
        units = int(v.verified_units)
        rate = (int(v.credits) / units) if units else 0.0
        running = 0.0
        points = []
        for d in days:
            running += by_day.get(d, {}).get(v.provider_id, 0) * rate
            points.append(round(running, 2))
        series.append({"provider_id": v.provider_id, "name": v.name, "credits": points})
    return {
        "days": days,
        "series": series,
        "budget": int(epoch["credit_budget"]),
        "opens_on": opens.date().isoformat(),
        "closes_on": closes.date().isoformat(),
        "work_from": wf.date().isoformat(),
        "work_to": wt.date().isoformat(),
    }


def chamber() -> dict:
    """The public chamber: the epoch, the proposals on the ballot, turnout, and the tally once closed."""
    epoch = current_epoch() or latest_epoch()
    if not epoch:
        return {"epoch": None, "proposals": [], "turnout": {"providers": 0, "credits": 0}, "results": [], "providers": providers()}
    with store.session() as s:
        props = s.execute(
            text(f"select {PROPOSAL_COLS} from metasystem.s5_proposals where vote_epoch = :e and status = 'open' order by filed_at, id"),
            {"e": epoch["epoch_id"]},
        ).all()
        turnout = _turnout(s, epoch["epoch_id"])
        results = _results(s, epoch["epoch_id"]) if epoch["status"] == "closed" else []
        voice = s.execute(
            text(
                "select v.provider_id, p.name, p.kind, v.verified_units, v.credits, "
                "coalesce((select sum(b.cost) from metasystem.s5_ballots b where b.epoch_id = v.epoch_id and b.provider_id = v.provider_id), 0)::int as spent "
                "from metasystem.s5_provider_voice v join metasystem.s5_providers p on p.provider_id = v.provider_id "
                "where v.epoch_id = :e order by v.credits desc, v.provider_id"
            ),
            {"e": epoch["epoch_id"]},
        ).all()
    return {
        "epoch": epoch,
        "proposals": [dict(r._mapping) for r in props],
        "turnout": turnout,
        "results": results,
        "voice": [{**dict(r._mapping), "balance": int(r.credits) - int(r.spent)} for r in voice],
        "earnings": _earnings(s, epoch, voice),
        "providers": providers(),
    }


def ballot(provider_id: str, token: str = "", *, authorized: bool = False) -> dict:
    """A provider's private ballot: its credits, what it has spent, and its votes so far."""
    with store.session() as s:
        if authorized:
            _check_provider_active(s, provider_id)
        else:
            _check_token(s, provider_id, token)
        epoch = s.execute(text("select * from metasystem.s5_vote_epochs where status = 'open' order by epoch_id desc limit 1")).first()
        if epoch is None:
            raise ValueError("no epoch is open")
        voice = s.execute(
            text("select verified_units, credits from metasystem.s5_provider_voice where epoch_id = :e and provider_id = :p"),
            {"e": epoch.epoch_id, "p": provider_id},
        ).first()
        credits = int(voice.credits) if voice else 0
        mine = s.execute(
            text("select proposal_id, votes, cost from metasystem.s5_ballots where epoch_id = :e and provider_id = :p"),
            {"e": epoch.epoch_id, "p": provider_id},
        ).all()
        spent = sum(int(r.cost) for r in mine)
        props = s.execute(
            text(f"select {PROPOSAL_COLS} from metasystem.s5_proposals where vote_epoch = :e and status = 'open' order by filed_at, id"),
            {"e": epoch.epoch_id},
        ).all()
    by = {r.proposal_id: {"votes": int(r.votes), "cost": int(r.cost)} for r in mine}
    return {
        "epoch": _epoch_row(epoch),
        "provider": provider_id,
        "verified_units": int(voice.verified_units) if voice else 0,
        "credits": credits,
        "spent": spent,
        "remaining": max(0, credits - spent),
        "proposals": [{**dict(r._mapping), **by.get(r.id, {"votes": 0, "cost": 0})} for r in props],
    }


def cast_vote(
    provider_id: str,
    token: str,
    proposal_id: int,
    votes: int,
    *,
    authorized: bool = False,
) -> dict:
    """Set a provider's votes on one proposal, paying votes² from its remaining credits."""
    votes = int(votes)
    if votes < 0:
        raise ValueError("votes cannot be negative")
    if votes > 1000:
        raise ValueError("too many votes: the cap is 1,000 on one proposal")
    with store.session() as s:
        if authorized:
            _check_provider_active(s, provider_id)
        else:
            _check_token(s, provider_id, token)
        epoch = s.execute(text("select * from metasystem.s5_vote_epochs where status = 'open' order by epoch_id desc limit 1")).first()
        if epoch is None:
            raise ValueError("no epoch is open")
        if _now() >= epoch.closes_at:
            raise ValueError("this epoch has closed: no more votes")
        proposal = s.execute(
            text("select id, vote_epoch, status from metasystem.s5_proposals where id = :id"), {"id": int(proposal_id)}
        ).first()
        if proposal is None:
            raise ValueError(f"no proposal {proposal_id}")
        if proposal.vote_epoch != epoch.epoch_id or proposal.status != "open":
            raise ValueError("that proposal is not on this ballot")
        voice = s.execute(
            text("select credits from metasystem.s5_provider_voice where epoch_id = :e and provider_id = :p"),
            {"e": epoch.epoch_id, "p": provider_id},
        ).scalar()
        credits = int(voice or 0)
        rows = s.execute(
            text("select proposal_id, cost from metasystem.s5_ballots where epoch_id = :e and provider_id = :p"),
            {"e": epoch.epoch_id, "p": provider_id},
        ).all()
        current = next((int(r.cost) for r in rows if int(r.proposal_id) == int(proposal_id)), 0)
        spent_elsewhere = sum(int(r.cost) for r in rows) - current
        c = cost(votes)
        if spent_elsewhere + c > credits:
            raise ValueError(f"that costs {c} credits; {max(0, credits - spent_elsewhere)} are left")
        if votes == 0:
            s.execute(
                text("delete from metasystem.s5_ballots where epoch_id = :e and provider_id = :p and proposal_id = :id"),
                {"e": epoch.epoch_id, "p": provider_id, "id": int(proposal_id)},
            )
        else:
            s.execute(
                text(
                    "insert into metasystem.s5_ballots (proposal_id, provider_id, epoch_id, votes, cost) values (:id, :p, :e, :v, :c) "
                    "on conflict (proposal_id, provider_id) do update set votes = excluded.votes, cost = excluded.cost, updated_at = now()"
                ),
                {"id": int(proposal_id), "p": provider_id, "e": epoch.epoch_id, "v": votes, "c": c},
            )
    return ballot(provider_id, token, authorized=authorized)


def voice_ledger(provider_id: str, limit: int = 100) -> dict:
    """A provider's credit ledger, block-explorer style: the epoch's voice row, the runs that earned it,
    and the ballots that spent it. Public: the balances are public; a ballot key is only needed to vote."""
    limit = max(1, min(int(limit), 500))
    with store.session() as s:
        provider = s.execute(
            text("select provider_id, name, kind, hardware_match, active from metasystem.s5_providers where provider_id = :p"),
            {"p": provider_id},
        ).first()
        if provider is None:
            raise ValueError(f"no provider {provider_id!r}")
        epoch = s.execute(text("select * from metasystem.s5_vote_epochs where status = 'open' order by epoch_id desc limit 1")).first()
        if epoch is None:
            epoch = s.execute(text("select * from metasystem.s5_vote_epochs order by epoch_id desc limit 1")).first()
        if epoch is None:
            return {"provider": dict(provider._mapping), "epoch": None, "voice": None, "runs": [], "ballots": []}
        voice = s.execute(
            text("select verified_units, credits from metasystem.s5_provider_voice where epoch_id = :e and provider_id = :p"),
            {"e": epoch.epoch_id, "p": provider_id},
        ).first()
        units = int(voice.verified_units) if voice else 0
        credits = int(voice.credits) if voice else 0
        runs = s.execute(
            text(
                "select run_id, name, started, finished, tokens_seen "
                "from fleet.runs where status = 'finished' "
                "and started ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}' "
                "and started::timestamptz >= :wf and started::timestamptz < :wt "
                "and hardware ilike :match "
                "order by started::timestamptz desc limit :limit"
            ),
            {"wf": epoch.work_from, "wt": epoch.work_to, "match": provider.hardware_match, "limit": limit},
        ).all()
        ballots = s.execute(
            text(
                "select b.proposal_id, pr.title, b.votes, b.cost, b.updated_at "
                "from metasystem.s5_ballots b join metasystem.s5_proposals pr on pr.id = b.proposal_id "
                "where b.epoch_id = :e and b.provider_id = :p order by b.updated_at desc, b.proposal_id"
            ),
            {"e": epoch.epoch_id, "p": provider_id},
        ).all()
    run_rows = []
    for r in runs:
        tokens = int(r.tokens_seen or 0)
        run_rows.append(
            {
                "run_id": r.run_id,
                "name": r.name,
                "started": r.started,
                "tokens": tokens,
                "weight": int(round(credits * tokens / units)) if units else 0,
            }
        )
    spent = sum(int(b.cost) for b in ballots)
    return {
        "provider": dict(provider._mapping),
        "epoch": _epoch_row(epoch),
        "voice": {
            "verified_units": units,
            "credits": credits,
            "spent": spent,
            "balance": max(0, credits - spent),
        },
        "runs": run_rows,
        "ballots": [
            {"proposal_id": b.proposal_id, "title": b.title, "votes": int(b.votes), "cost": int(b.cost), "updated_at": b.updated_at.isoformat() if b.updated_at else None}
            for b in ballots
        ],
    }
