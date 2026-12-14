"""Organisations, memberships, partner invites, RBAC, and Data Centre Partner Portal telemetry.

Tables (migration `l3a4b5c6d7e8`):
- `public.orgs`
- `public.org_memberships`
- `public.org_invites`
- `fleet.au_dc_nodes`
"""

from __future__ import annotations

import hashlib
import re
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from nothingup.viable import mail, store

ORG_KINDS: frozenset[str] = frozenset({"datacentre", "startup", "university", "operator"})
ORG_ROLES: frozenset[str] = frozenset({"admin", "ops", "viewer"})
INVITE_TTL_DAYS = 7

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class InviteGone(RuntimeError):
    """Invite existed but has expired, been accepted, or been revoked (HTTP 410)."""


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()


def clean_email(email: str) -> str:
    e = str(email or "").strip().lower()
    if not e or len(e) > 254 or not _EMAIL_RE.fullmatch(e):
        raise ValueError("enter a valid email address")
    return e


def clean_org_role(role: str) -> str:
    r = str(role or "").strip().lower()
    if r not in ORG_ROLES:
        raise ValueError(f"unknown org role {role!r}; choose from admin, ops, viewer")
    return r


def clean_org_kind(kind: str) -> str:
    k = str(kind or "").strip().lower()
    if k not in ORG_KINDS:
        raise ValueError(f"unknown org kind {kind!r}; choose from datacentre, startup, university, operator")
    return k


def clean_slug(slug: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", str(slug or "").strip().lower()).strip("-")
    if not _SLUG_RE.fullmatch(s):
        raise ValueError("org slug must be 2–64 lowercase letters, digits, hyphens, or underscores")
    return s


def _format_org(r: dict, role: str | None = None) -> dict:
    out = {
        "id": str(r["id"]),
        "slug": str(r["slug"]),
        "name": str(r["name"]),
        "kind": str(r["kind"]),
        "provider_id": str(r["provider_id"]) if r.get("provider_id") else None,
    }
    if role is not None:
        out["role"] = str(role)
    return out


def create_org(
    *,
    name: str,
    slug: str,
    kind: str = "datacentre",
    provider_id: str | None = None,
) -> dict:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("organisation name is required")
    s_slug = clean_slug(slug)
    s_kind = clean_org_kind(kind)
    pid = str(provider_id or "").strip() or None
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "insert into public.orgs (slug, name, kind, provider_id) "
                    "values (:slug, :name, :kind, :pid) "
                    "on conflict (slug) do update set name = excluded.name, kind = excluded.kind, "
                    "provider_id = coalesce(excluded.provider_id, public.orgs.provider_id) "
                    "returning id, slug, name, kind, provider_id, created_at"
                ),
                {"slug": s_slug, "name": clean_name, "kind": s_kind, "pid": pid},
            )
            .mappings()
            .one()
        )
        s.commit()
    return _format_org(dict(row))


def get_org(org_id: str) -> dict | None:
    clean_id = str(org_id or "").strip()
    if not clean_id:
        return None
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select id, slug, name, kind, provider_id "
                    "from public.orgs where id::text = :id or slug = :id"
                ),
                {"id": clean_id},
            )
            .mappings()
            .first()
        )
    return _format_org(dict(row)) if row else None


def list_user_orgs(username: str) -> list[dict]:
    """Return every org membership for `username` in `OrgMembership` shape."""
    if not username:
        return []
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select o.id, o.slug, o.name, o.kind, o.provider_id, m.role "
                    "from public.org_memberships m "
                    "join public.orgs o on o.id = m.org_id "
                    "where m.username = :u "
                    "order by (o.kind = 'datacentre') desc, o.name asc"
                ),
                {"u": username},
            )
            .mappings()
            .all()
        )
    return [_format_org(dict(r), role=str(r["role"])) for r in rows]


def get_membership(org_id: str, username: str) -> dict | None:
    if not org_id or not username:
        return None
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select m.id as membership_id, o.id as id, m.org_id, m.username, m.role, "
                    "o.slug, o.name, o.kind, o.provider_id "
                    "from public.org_memberships m "
                    "join public.orgs o on o.id = m.org_id "
                    "where (o.id::text = :oid or o.slug = :oid) and m.username = :u"
                ),
                {"oid": str(org_id).strip(), "u": username},
            )
            .mappings()
            .first()
        )
    return dict(row) if row else None


def upsert_membership(org_id: str, username: str, role: str) -> dict:
    clean_role = clean_org_role(role)
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "insert into public.org_memberships (org_id, username, role) "
                    "values (cast(:oid as uuid), :u, :role) "
                    "on conflict (org_id, username) do update set role = excluded.role "
                    "returning id, org_id, username, role, created_at"
                ),
                {"oid": str(org_id), "u": username, "role": clean_role},
            )
            .mappings()
            .one()
        )
        s.commit()
    return {
        "id": str(row["id"]),
        "org_id": str(row["org_id"]),
        "username": str(row["username"]),
        "role": str(row["role"]),
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
    }


def create_invite(
    org_id: str,
    email: str,
    role: str,
    *,
    invited_by: str | None = None,
    send_email: bool = True,
    base_url: str | None = None,
) -> dict:
    """Create a pending org invite and optionally email the invite link.

    Returns `{member, token, invite_url}`.
    """
    e = clean_email(email)
    clean_role = clean_org_role(role)
    org = get_org(org_id)
    if not org:
        raise LookupError("organisation not found")

    raw_token = secrets.token_urlsafe(32)
    t_hash = hash_token(raw_token)
    expires_at = datetime.now(UTC) + timedelta(days=INVITE_TTL_DAYS)

    with store.session() as s:
        # Reject inviting someone who is already an active member of this org.
        already = s.execute(
            text(
                "select exists ("
                "  select 1 from public.org_memberships m "
                "  join public.dash_logins u on u.username = m.username "
                "  where m.org_id = cast(:oid as uuid) and lower(u.email) = :email"
                ")"
            ),
            {"oid": org["id"], "email": e},
        ).scalar()
        if already:
            raise FileExistsError(f"{e} is already a member of {org['name']}")

        # Revoke any prior pending invites for the same org + email so only the newest token is active.
        s.execute(
            text(
                "update public.org_invites set revoked_at = now() "
                "where org_id = cast(:oid as uuid) and lower(email) = :email "
                "and accepted_at is null and revoked_at is null"
            ),
            {"oid": org["id"], "email": e},
        )
        row = (
            s.execute(
                text(
                    "insert into public.org_invites (org_id, email, role, token_hash, invited_by, expires_at) "
                    "values (cast(:oid as uuid), :email, :role, :thash, :by, :exp) "
                    "returning id, email, role, created_at"
                ),
                {
                    "oid": org["id"],
                    "email": e,
                    "role": clean_role,
                    "thash": t_hash,
                    "by": invited_by,
                    "exp": expires_at,
                },
            )
            .mappings()
            .one()
        )
        s.commit()

    invite_url = f"{(base_url or mail.site_url()).rstrip('/')}/login?invite={raw_token}"
    if send_email:
        _, invite_url = mail.send_partner_invite(
            e,
            org_name=org["name"],
            role=clean_role,
            token=raw_token,
            base_url=base_url,
        )

    member = {
        "id": str(row["id"]),
        "email": str(row["email"]),
        "username": None,
        "role": str(row["role"]),
        "status": "invited",
        "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
    }
    return {"member": member, "token": raw_token, "invite_url": invite_url}


def lookup_invite(raw_token: str) -> dict:
    """Validate an invite token. Raises `LookupError` (404) if unknown or `InviteGone` (410) if expired/used/revoked."""
    tok = str(raw_token or "").strip()
    if not tok:
        raise LookupError("invite token is required")
    t_hash = hash_token(tok)
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select i.id, i.org_id, i.email, i.role, i.expires_at, i.accepted_at, i.revoked_at, "
                    "       o.name as org_name, o.kind as org_kind, o.slug as org_slug, o.provider_id "
                    "from public.org_invites i "
                    "join public.orgs o on o.id = i.org_id "
                    "where i.token_hash = :thash"
                ),
                {"thash": t_hash},
            )
            .mappings()
            .first()
        )
    if not row:
        raise LookupError("invite link is invalid or not found")
    if row["revoked_at"] is not None:
        raise InviteGone("this invite has been revoked")
    if row["accepted_at"] is not None:
        raise InviteGone("this invite has already been accepted")
    if row["expires_at"] <= datetime.now(UTC):
        raise InviteGone("this invite has expired")
    return {
        "valid": True,
        "id": str(row["id"]),
        "email": str(row["email"]),
        "org_name": str(row["org_name"]),
        "org_id": str(row["org_id"]),
        "org_kind": str(row["org_kind"]),
        "role": str(row["role"]),
    }


def pending_invite_for_email(email: str) -> dict | None:
    """Return the newest pending, unrevoked, unexpired invite for `email`, if any."""
    e = str(email or "").strip().lower()
    if not e:
        return None
    with store.session() as s:
        row = (
            s.execute(
                text(
                    "select i.id, i.org_id, i.email, i.role, o.name as org_name, o.kind as org_kind "
                    "from public.org_invites i "
                    "join public.orgs o on o.id = i.org_id "
                    "where lower(i.email) = :email "
                    "  and i.accepted_at is null and i.revoked_at is null and i.expires_at > now() "
                    "order by i.created_at desc limit 1"
                ),
                {"email": e},
            )
            .mappings()
            .first()
        )
    if not row:
        return None
    return {
        "id": str(row["id"]),
        "org_id": str(row["org_id"]),
        "org_name": str(row["org_name"]),
        "org_kind": str(row["org_kind"]),
        "email": str(row["email"]),
        "role": str(row["role"]),
    }


def accept_invites_for_verified_email(
    username: str,
    email: str,
    *,
    invite_token_hash: str | None = None,
) -> list[dict]:
    """Attach `username` to any matching invite (by explicit token hash and/or verified email) and mark accepted."""
    e = str(email or "").strip().lower()
    accepted: list[dict] = []
    with store.session() as s:
        rows = (
            s.execute(
                text(
                    "select i.id, i.org_id, i.email, i.role, o.kind as org_kind, o.name as org_name "
                    "from public.org_invites i "
                    "join public.orgs o on o.id = i.org_id "
                    "where (lower(i.email) = :email or (cast(:thash as text) is not null and i.token_hash = cast(:thash as text))) "
                    "  and i.accepted_at is null and i.revoked_at is null and i.expires_at > now() "
                    "order by i.created_at asc"
                ),
                {"email": e, "thash": invite_token_hash},
            )
            .mappings()
            .all()
        )
        for row in rows:
            if str(row["email"]).strip().lower() != e:
                continue
            s.execute(
                text(
                    "insert into public.org_memberships (org_id, username, role) "
                    "values (:oid, :u, :role) "
                    "on conflict (org_id, username) do update set role = excluded.role"
                ),
                {"oid": row["org_id"], "u": username, "role": row["role"]},
            )
            s.execute(
                text("update public.org_invites set accepted_at = now() where id = :id"),
                {"id": row["id"]},
            )
            accepted.append(
                {
                    "org_id": str(row["org_id"]),
                    "org_name": str(row["org_name"]),
                    "org_kind": str(row["org_kind"]),
                    "role": str(row["role"]),
                }
            )
        s.commit()
    return accepted


def list_org_members(org_id: str) -> list[dict]:
    """Return union of active `org_memberships` and pending `org_invites` for `org_id`."""
    org = get_org(org_id)
    if not org:
        raise LookupError("organisation not found")
    with store.session() as s:
        active_rows = (
            s.execute(
                text(
                    "select m.id, coalesce(u.email, m.username) as email, m.username, m.role, m.created_at "
                    "from public.org_memberships m "
                    "join public.dash_logins u on u.username = m.username "
                    "where m.org_id = cast(:oid as uuid) "
                    "order by (m.role = 'admin') desc, m.created_at asc"
                ),
                {"oid": org["id"]},
            )
            .mappings()
            .all()
        )
        invite_rows = (
            s.execute(
                text(
                    "select id, email, role, created_at "
                    "from public.org_invites "
                    "where org_id = cast(:oid as uuid) "
                    "  and accepted_at is null and revoked_at is null and expires_at > now() "
                    "order by created_at desc"
                ),
                {"oid": org["id"]},
            )
            .mappings()
            .all()
        )
    members: list[dict] = []
    for r in active_rows:
        members.append(
            {
                "id": str(r["id"]),
                "email": str(r["email"]),
                "username": str(r["username"]),
                "role": str(r["role"]),
                "status": "active",
                "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
            }
        )
    for r in invite_rows:
        members.append(
            {
                "id": str(r["id"]),
                "email": str(r["email"]),
                "username": None,
                "role": str(r["role"]),
                "status": "invited",
                "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
            }
        )
    return members


def _active_admin_count(s, org_uuid: str) -> int:
    return int(
        s.execute(
            text(
                "select count(*)::int from public.org_memberships "
                "where org_id = cast(:oid as uuid) and role = 'admin'"
            ),
            {"oid": org_uuid},
        ).scalar()
        or 0
    )


def update_member_role(org_id: str, member_id: str, new_role: str) -> dict:
    """Update role on an active membership or pending invite. Blocks demoting the last admin."""
    org = get_org(org_id)
    if not org:
        raise LookupError("organisation not found")
    clean_role = clean_org_role(new_role)
    mid = str(member_id or "").strip()
    if not mid:
        raise ValueError("member_id is required")

    with store.session() as s:
        m = (
            s.execute(
                text(
                    "select id, role from public.org_memberships "
                    "where org_id = cast(:oid as uuid) and id::text = :mid for update"
                ),
                {"oid": org["id"], "mid": mid},
            )
            .mappings()
            .first()
        )
        if m:
            if m["role"] == "admin" and clean_role != "admin" and _active_admin_count(s, org["id"]) <= 1:
                raise ValueError("cannot demote the last admin of this organisation")
            s.execute(
                text("update public.org_memberships set role = :role where id = :id"),
                {"role": clean_role, "id": m["id"]},
            )
            s.commit()
            return {"ok": True}

        inv = (
            s.execute(
                text(
                    "select id from public.org_invites "
                    "where org_id = cast(:oid as uuid) and id::text = :mid "
                    "  and accepted_at is null and revoked_at is null for update"
                ),
                {"oid": org["id"], "mid": mid},
            )
            .mappings()
            .first()
        )
        if inv:
            s.execute(
                text("update public.org_invites set role = :role where id = :id"),
                {"role": clean_role, "id": inv["id"]},
            )
            s.commit()
            return {"ok": True}

    raise LookupError("member or pending invite not found")


def remove_member(org_id: str, member_id: str) -> dict:
    """Remove an active membership or revoke a pending invite. Blocks removing the last admin."""
    org = get_org(org_id)
    if not org:
        raise LookupError("organisation not found")
    mid = str(member_id or "").strip()
    if not mid:
        raise ValueError("member_id is required")

    with store.session() as s:
        m = (
            s.execute(
                text(
                    "select id, role from public.org_memberships "
                    "where org_id = cast(:oid as uuid) and id::text = :mid for update"
                ),
                {"oid": org["id"], "mid": mid},
            )
            .mappings()
            .first()
        )
        if m:
            if m["role"] == "admin" and _active_admin_count(s, org["id"]) <= 1:
                raise ValueError("cannot remove the last admin of this organisation")
            s.execute(text("delete from public.org_memberships where id = :id"), {"id": m["id"]})
            s.commit()
            return {"ok": True}

        inv = (
            s.execute(
                text(
                    "select id from public.org_invites "
                    "where org_id = cast(:oid as uuid) and id::text = :mid "
                    "  and accepted_at is null and revoked_at is null for update"
                ),
                {"oid": org["id"], "mid": mid},
            )
            .mappings()
            .first()
        )
        if inv:
            s.execute(text("update public.org_invites set revoked_at = now() where id = :id"), {"id": inv["id"]})
            s.commit()
            return {"ok": True}

    raise LookupError("member or pending invite not found")


def can_vote_for_provider(username: str, provider_id: str, *, is_operator: bool = False) -> bool:
    """True when `username` belongs to an org linked to `provider_id` with role in `('admin', 'ops')` (or operator)."""
    pid = str(provider_id or "").strip()
    if not username or not pid:
        return False
    if is_operator:
        return True
    with store.session() as s:
        ok = s.execute(
            text(
                "select exists ("
                "  select 1 from public.org_memberships m "
                "  join public.orgs o on o.id = m.org_id "
                "  where m.username = :u and o.provider_id = :pid and m.role in ('admin', 'ops')"
                ")"
            ),
            {"u": username, "pid": pid},
        ).scalar()
    return bool(ok)


def resolve_partner_org(username: str, org_id: str | None = None, *, is_operator: bool = False) -> dict:
    """Resolve the target `datacentre` org for `username`, enforcing membership or operator privilege."""
    if org_id:
        mem = get_membership(org_id, username)
        if mem:
            if mem["kind"] != "datacentre" and not is_operator:
                raise PermissionError("organisation is not a Data Centre partner workspace")
            return _format_org(mem, role=str(mem["role"]))
        if is_operator:
            org = get_org(org_id)
            if not org:
                raise LookupError("organisation not found")
            return {**org, "role": "admin"}
        raise PermissionError("you do not belong to this organisation")

    user_orgs = [o for o in list_user_orgs(username) if o["kind"] == "datacentre"]
    if user_orgs:
        return user_orgs[0]
    if is_operator:
        with store.session() as s:
            row = (
                s.execute(
                    text(
                        "select id, slug, name, kind, provider_id from public.orgs "
                        "where kind = 'datacentre' order by created_at asc limit 1"
                    )
                )
                .mappings()
                .first()
            )
        if row:
            return _format_org(dict(row), role="admin")
        raise LookupError("no data centre organisation configured yet")
    raise PermissionError("no data centre partner organisation linked to your account")


def partner_overview(username: str, org_id: str | None = None, *, is_operator: bool = False) -> dict:
    """Build the `/api/partner/overview` payload from `fleet.au_dc_nodes` + governance voice credits."""
    org = resolve_partner_org(username, org_id=org_id, is_operator=is_operator)
    pid = org.get("provider_id")

    with store.session() as s:
        node_rows = (
            s.execute(
                text(
                    "select node_id as id, node_id as name, facility, gpu_model, "
                    "       gpu_count as gpus_total, "
                    "       case when gpus_active > 0 then gpus_active "
                    "            when status = 'leased' then gpu_count else 0 end as gpus_active, "
                    "       case status when 'idle' then 'online' when 'leased' then 'online' else status end as status, "
                    "       pue, leased_by_run as active_job, "
                    "       gpu_hours_month, training_jobs_active, inference_jobs_active, "
                    "       coalesce(updated_at, created_at) as updated_at "
                    "from fleet.au_dc_nodes "
                    "where org_id = cast(:oid as uuid) or (cast(:pid as text) is not null and provider_id = cast(:pid as text)) "
                    "order by node_id asc"
                ),
                {"oid": org["id"], "pid": pid},
            )
            .mappings()
            .all()
        )

        slurm_rows = []
        try:
            slurm_rows = (
                s.execute(
                    text(
                        "select c.cluster_id as id, c.cluster_id as name, c.facility, c.gpu_model, "
                        "       c.gpu_count as gpus_total, c.gpus_active, c.gpus_idle, c.status, "
                        "       c.pue, c.mode as integration_mode, c.partition, c.gpu_hours_month, "
                        "       c.last_heartbeat_at, coalesce(c.updated_at, c.created_at) as updated_at, "
                        "       (select count(*)::int from fleet.au_dc_slurm_leases l "
                        "        where l.cluster_id = c.cluster_id and l.status in ('submitted', 'running')) as active_leases, "
                        "       (select l.run_id from fleet.au_dc_slurm_leases l "
                        "        where l.cluster_id = c.cluster_id and l.status in ('submitted', 'running') "
                        "        order by l.updated_at desc limit 1) as active_job "
                        "from fleet.au_dc_slurm_clusters c "
                        "where c.org_id = cast(:oid as uuid) or (cast(:pid as text) is not null and c.provider_id = cast(:pid as text)) "
                        "order by c.cluster_id asc"
                    ),
                    {"oid": org["id"], "pid": pid},
                )
                .mappings()
                .all()
            )
        except Exception:  # noqa: BLE001 - table may not exist in pre-migration test DBs
            slurm_rows = []

        verified_tokens = 0
        credits_earned = 0
        credits_balance = 0
        if pid:
            epoch = s.execute(
                text("select epoch_id from metasystem.s5_vote_epochs where status = 'open' order by epoch_id desc limit 1")
            ).first()
            if epoch is None:
                epoch = s.execute(
                    text("select epoch_id from metasystem.s5_vote_epochs order by epoch_id desc limit 1")
                ).first()
            if epoch is not None:
                voice = s.execute(
                    text(
                        "select verified_units, credits from metasystem.s5_provider_voice "
                        "where epoch_id = :e and provider_id = :p"
                    ),
                    {"e": epoch.epoch_id, "p": pid},
                ).first()
                if voice is not None:
                    verified_tokens = int(voice.verified_units or 0)
                    credits_earned = int(voice.credits or 0)
                spent = (
                    s.execute(
                        text(
                            "select coalesce(sum(cost), 0)::int from metasystem.s5_ballots "
                            "where epoch_id = :e and provider_id = :p"
                        ),
                        {"e": epoch.epoch_id, "p": pid},
                    ).scalar()
                    or 0
                )
                credits_balance = max(0, credits_earned - int(spent))

    nodes: list[dict] = []
    gpus_total = 0
    gpus_active = 0
    gpu_hours_month = 0.0
    training_jobs_active = 0
    inference_jobs_active = 0
    latest_updated: datetime | None = None

    for r in node_rows:
        gt = int(r["gpus_total"] or 0)
        ga = int(r["gpus_active"] or 0)
        gpus_total += gt
        gpus_active += ga
        gpu_hours_month += float(r["gpu_hours_month"] or 0.0)
        training_jobs_active += int(r["training_jobs_active"] or 0)
        inference_jobs_active += int(r["inference_jobs_active"] or 0)
        if r["updated_at"] and (latest_updated is None or r["updated_at"] > latest_updated):
            latest_updated = r["updated_at"]
        nodes.append(
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "facility": str(r["facility"] or ""),
                "gpu_model": str(r["gpu_model"] or ""),
                "gpus_total": gt,
                "gpus_active": ga,
                "status": str(r["status"] or "offline"),
                "pue": float(r["pue"]) if r["pue"] is not None else None,
                "active_job": str(r["active_job"]) if r["active_job"] else None,
                "scheduler": "ssh",
                "integration_mode": "static_ssh",
                "partition": None,
                "gpus_idle": max(0, gt - ga),
                "heartbeat_fresh": None,
            }
        )

    for r in slurm_rows:
        gt = int(r["gpus_total"] or 0)
        ga = int(r["gpus_active"] or 0)
        gi = int(r["gpus_idle"] or 0)
        gpus_total += gt
        gpus_active += ga
        gpu_hours_month += float(r["gpu_hours_month"] or 0.0)
        training_jobs_active += int(r["active_leases"] or 0)
        if r["updated_at"] and (latest_updated is None or r["updated_at"] > latest_updated):
            latest_updated = r["updated_at"]
        hb = r.get("last_heartbeat_at")
        hb_fresh = None
        if isinstance(hb, datetime):
            now_dt = datetime.now(UTC) if hb.tzinfo else datetime.utcnow()
            hb_fresh = (now_dt - hb).total_seconds() <= 180
        nodes.append(
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "facility": str(r["facility"] or ""),
                "gpu_model": str(r["gpu_model"] or ""),
                "gpus_total": gt,
                "gpus_active": ga,
                "status": str(r["status"] or "offline"),
                "pue": float(r["pue"]) if r["pue"] is not None else None,
                "active_job": str(r["active_job"]) if r["active_job"] else None,
                "scheduler": "slurm",
                "integration_mode": str(r["integration_mode"] or "mode_b_bridge"),
                "partition": str(r["partition"] or "nothingup-idle"),
                "gpus_idle": gi,
                "heartbeat_fresh": hb_fresh,
            }
        )

    utilisation_pct = round((gpus_active / gpus_total) * 100.0, 1) if gpus_total > 0 else 0.0
    updated_at = (latest_updated or datetime.now(UTC)).isoformat()

    return {
        "org": org,
        "utilisation_pct": utilisation_pct,
        "gpus_total": gpus_total,
        "gpus_active": gpus_active,
        "gpu_hours_month": round(gpu_hours_month, 2),
        "training_jobs_active": training_jobs_active,
        "inference_jobs_active": inference_jobs_active,
        "verified_tokens": verified_tokens,
        "credits_earned": credits_earned,
        "credits_balance": credits_balance,
        "nodes": nodes,
        "updated_at": updated_at,
    }


def create_partner_org_with_admin(
    *,
    name: str,
    slug: str,
    admin_email: str,
    provider_id: str | None = None,
    base_url: str | None = None,
    send_email: bool = True,
) -> dict:
    """Provision a Data Centre partner org and send the initial `admin` invite (for `thorp partner create`)."""
    org = create_org(name=name, slug=slug, kind="datacentre", provider_id=provider_id)
    inv = create_invite(
        org["id"],
        admin_email,
        "admin",
        invited_by=None,
        send_email=send_email,
        base_url=base_url,
    )
    return {"org": org, "invite": inv["member"], "token": inv["token"], "invite_url": inv["invite_url"]}
