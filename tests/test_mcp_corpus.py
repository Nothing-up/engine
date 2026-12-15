"""Unit tests for commercial Model Context Protocol (MCP) corpus sources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nothingup.corpus import corpus_digest, library_rooms, library_sources, library_tree, licences
from nothingup.corpus.sources import bulk, catalog, mcp_corpus
from nothingup.corpus.sources import plain_knowledge as pk


def test_mcp_library_registration_and_commercial_posture() -> None:
    all_bulk = bulk.bulk_sources()
    cat_by_key = {entry["key"]: entry for entry in catalog.SOURCES}

    assert library_tree.tree_problems() == []
    assert library_tree.rule_problems() == []

    for key, meta in mcp_corpus.SOURCES.items():
        assert key in all_bulk, f"{key} not registered in bulk_sources()"
        assert key in cat_by_key, f"{key} missing from catalog.SOURCES"
        assert key in licences.SOURCE_DEFAULT_LICENCE, f"{key} missing from SOURCE_DEFAULT_LICENCE"
        assert key in licences.SOURCE_DEFAULT_WING, f"{key} missing from SOURCE_DEFAULT_WING"
        assert key in corpus_digest.RIGHTS_BY_SOURCE, f"{key} missing from RIGHTS_BY_SOURCE"
        assert key in library_tree.SOURCE_RULES, f"{key} missing from library_tree.SOURCE_RULES"
        assert key in library_rooms.SOURCE_LAND, f"{key} missing from library_rooms.SOURCE_LAND"
        assert key in library_sources.PUBLISHERS, f"{key} missing from library_sources.PUBLISHERS"

        lic_id = licences.SOURCE_DEFAULT_LICENCE[key]
        assert lic_id == meta["rights"] == corpus_digest.RIGHTS_BY_SOURCE[key]
        lic_def = licences.LICENCES_BY_ID[lic_id]

        assert meta["wall"] == ""
        assert key in mcp_corpus.COMMERCIAL_SOURCES
        assert lic_def.commercial_allowed is True
        assert lic_def.posture in ("commercial_clean", "commercial_attributed")
        assert lic_id in licences.GROUP_MEMBERS_SEED["commercial"]
        assert cat_by_key[key]["wall"] == ""


def test_license_classifier_accepts_permissive_and_rejects_disallowed(tmp_path: Path) -> None:
    assert mcp_corpus.classify_license_text(
        "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/"
    ) == "apache-2.0"
    assert mcp_corpus.classify_license_text(
        "MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy"
    ) == "mit"
    assert mcp_corpus.classify_license_text(
        "Apache License, Version 2.0\nMIT License\nCreative Commons Attribution 4.0 International (CC-BY-4.0)"
    ) == "apache-2.0+mit+cc-by-4.0"

    # Hard-reject NC, ND, GPL, AGPL, SSPL, BSL, or missing/unknown
    for bad in (
        "Creative Commons Attribution-NonCommercial 4.0",
        "Creative Commons Attribution-NoDerivatives 4.0",
        "GNU General Public License Version 3",
        "GNU Affero General Public License v3",
        "Server Side Public License (SSPL)",
        "Business Source License 1.1",
        "Copyright 2026 Example Corp.",
        "",
    ):
        assert mcp_corpus.classify_license_text(bad) is None

    # Repo directory check
    good_repo = tmp_path / "good"
    good_repo.mkdir()
    (good_repo / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004", encoding="utf-8")
    assert mcp_corpus.verify_commercial_repo_license(good_repo) == "apache-2.0"

    unlicensed_repo = tmp_path / "unlicensed"
    unlicensed_repo.mkdir()
    assert mcp_corpus.verify_commercial_repo_license(unlicensed_repo) is None


def test_clean_mdx_strips_mintlify_chrome_and_preserves_code_blocks() -> None:
    raw = """---
title: "Streamable HTTP Transport"
description: "Transport specification for MCP over HTTP."
---

import { Snippet } from "/snippets/foo.mdx";

<!-- internal comment -->

<Info title="Protocol Version">
Clients MUST send the `MCP-Protocol-Version` header on every HTTP request.
</Info>

<Tabs>
<Tab title="JSON-RPC Request">
```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
```
</Tab>
</Tabs>
"""
    title, cleaned = mcp_corpus.clean_mdx(raw)
    assert title == "Streamable HTTP Transport"
    assert "Transport specification for MCP over HTTP." in cleaned
    assert "### Protocol Version" in cleaned
    assert "### JSON-RPC Request" in cleaned
    assert '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}' in cleaned
    assert "import { Snippet }" not in cleaned
    assert "internal comment" not in cleaned
    assert "<Tabs>" not in cleaned


def test_github_thread_formatting_filters_bots_not_a_contribution_and_pii() -> None:
    rec = {
        "repo": "modelcontextprotocol/modelcontextprotocol",
        "repo_license": "apache-2.0+mit+cc-by-4.0",
        "kind": "discussion",
        "number": 4242,
        "title": "SEP-999: Stateless session resumption over Streamable HTTP",
        "url": "https://github.com/modelcontextprotocol/modelcontextprotocol/discussions/4242",
        "created_at": "2026-04-01T10:00:00Z",
        "author": "alice-spec",
        "category": "Specification Proposals",
        "labels": ["SEP", "transport"],
        "body": (
            "We propose defining explicit Last-Event-ID resumption semantics so stateless MCP servers "
            "behind load balancers can replay missed server-to-client notifications safely.\n"
            "Contact alice@example.org for test vectors."
        ),
        "comments": [
            {
                "author": "github-actions[bot]",
                "created_at": "2026-04-01T10:01:00Z",
                "body": "Automated label applied to discussion.",
            },
            {
                "author": "bob-trivial",
                "created_at": "2026-04-01T10:02:00Z",
                "body": "+1",
            },
            {
                "author": "carol-optout",
                "created_at": "2026-04-01T10:03:00Z",
                "body": "Not a Contribution: this private draft should not be incorporated into the spec.",
            },
            {
                "author": "dave-maintainer",
                "created_at": "2026-04-01T11:00:00Z",
                "body": (
                    "This aligns well with SSE retry intervals. We should require servers returning HTTP 404 "
                    "on an expired Mcp-Session-Id to trigger full client re-initialization rather than silent retry."
                ),
                "is_answer": True,
            },
        ],
    }
    formatted = mcp_corpus.format_github_thread(rec)
    assert formatted is not None
    assert "== [Discussion #4242] SEP-999: Stateless session resumption over Streamable HTTP ==" in formatted
    assert "### Opening (DISCUSSION) — @alice-spec (2026-04-01)" in formatted
    assert "### Turn 1 — @dave-maintainer (2026-04-01) [Accepted Answer]" in formatted
    assert "alice@example.org" not in formatted
    assert "[redacted-email]" in formatted
    assert "github-actions" not in formatted
    assert "Not a Contribution" not in formatted
    assert "+1" not in formatted

    # Entire thread marked Not a Contribution in opening body -> hard drop
    optout = {**rec, "body": "Not a Contribution. " + rec["body"]}
    assert mcp_corpus.format_github_thread(optout) is None


def test_spec_docs_dedup_and_volume_packing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_evals = pk.EvalRuns(n=8)
    fake_evals.add("synthetic-bench", ["what is the exact mass of a proton in kilograms"])
    monkeypatch.setattr(pk, "evals", lambda: fake_evals)
    monkeypatch.setattr(mcp_corpus, "mcp_root", lambda: tmp_path)
    monkeypatch.setattr(mcp_corpus, "TARGET_CHARS", 1200)

    repo = tmp_path / "repos" / "modelcontextprotocol"
    (repo / "docs" / "specification" / "draft").mkdir(parents=True)
    (repo / "docs" / "specification" / "2025-11-25").mkdir(parents=True)
    (repo / "seps").mkdir(parents=True)
    (repo / "schema" / "draft").mkdir(parents=True)
    (repo / "docs" / "concepts").mkdir(parents=True)

    (repo / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\nCreative Commons Attribution 4.0 International (CC-BY-4.0)",
        encoding="utf-8",
    )
    identical_spec = (
        "---\ntitle: Tools\n---\n"
        + ("MCP servers expose executable tools with JSON Schema input definitions and structured outputs. " * 6)
    )
    # Identical page in draft and 2025-11-25 -> deduplicated to draft only
    (repo / "docs" / "specification" / "draft" / "tools.mdx").write_text(identical_spec, encoding="utf-8")
    (repo / "docs" / "specification" / "2025-11-25" / "tools.mdx").write_text(identical_spec, encoding="utf-8")
    (repo / "seps" / "sep-100.md").write_text(
        "---\ntitle: SEP-100 Tasks\n---\n"
        + "This paragraph repeats what is the exact mass of a proton in kilograms verbatim.\n\n"
        + ("Long-running asynchronous tasks allow MCP servers to return task handles for polling and progress updates. " * 6),
        encoding="utf-8",
    )
    (repo / "schema" / "draft" / "schema.ts").write_text(
        "export interface CallToolRequest { method: 'tools/call'; params: { name: string; arguments?: Record<string, unknown> }; }\n" * 4,
        encoding="utf-8",
    )
    (repo / "docs" / "concepts" / "architecture.mdx").write_text(
        "---\ntitle: Architecture\n---\n"
        + ("Hosts coordinate multiple MCP clients connected to stateful or stateless MCP servers over JSON-RPC 2.0. " * 6),
        encoding="utf-8",
    )

    spec_vols = list(mcp_corpus._pack_volumes("tool-mcp-spec", mcp_corpus._pieces_for_key("tool-mcp-spec")))
    spec_text = "\n".join(v.text for v in spec_vols)
    assert len(spec_vols) >= 1
    assert "docs/specification/draft/tools.mdx" in spec_text
    assert "docs/specification/2025-11-25/tools.mdx" not in spec_text
    assert "SEP-100 Tasks" in spec_text
    assert "CallToolRequest" in spec_text
    assert "what is the exact mass of a proton in kilograms" not in spec_text
    assert sum(v.extra["left_out_for_evals"] for v in spec_vols) == 1

    # Docs must NOT duplicate spec pages
    docs_vols = list(mcp_corpus._pack_volumes("tool-mcp-docs", mcp_corpus._pieces_for_key("tool-mcp-docs")))
    docs_text = "\n".join(v.text for v in docs_vols)
    assert "Architecture" in docs_text
    assert "docs/specification/" not in docs_text

    # Discussions jsonl loading
    disc_dir = tmp_path / "discussions"
    disc_dir.mkdir()
    (disc_dir / "modelcontextprotocol_discussions.jsonl").write_text(
        json.dumps(
            {
                "repo": "modelcontextprotocol/modelcontextprotocol",
                "repo_license": "apache-2.0+mit+cc-by-4.0",
                "kind": "discussion",
                "number": 7,
                "title": "OAuth 2.1 Protected Resource Metadata discovery",
                "created_at": "2026-05-01T00:00:00Z",
                "author": "spec_author",
                "body": "MCP servers requiring authorization should publish RFC 9728 Protected Resource Metadata documents for automatic client discovery." * 2,
                "comments": [
                    {
                        "author": "reviewer_one",
                        "created_at": "2026-05-02T00:00:00Z",
                        "body": "Confirmed: WWW-Authenticate resource_metadata parameter keeps authorization decoupled from MCP transport details.",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    disc_vols = list(mcp_corpus._pack_volumes("for-mcp-discussions", mcp_corpus._pieces_for_key("for-mcp-discussions")))
    assert len(disc_vols) == 1
    assert "OAuth 2.1 Protected Resource Metadata discovery" in disc_vols[0].text
