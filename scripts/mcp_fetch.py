#!/usr/bin/env python3
"""Resumable, polite fetcher for commercial-clean Model Context Protocol (MCP) specs, extensions, SDKs & discussions.

Writes raw repositories and GitHub discussion/issue JSONL dumps under `<data_dir>/sources/mcp/`
with a pinned `manifest.json` recording commit SHAs and verified commercial-permissive licences.

Strict commercial licence gate (enforced at fetch AND again at pack):
  - Every cloned repository's root LICENSE file is verified with `mcp_corpus.verify_commercial_repo_license`.
  - Any repository without a verified commercial-permissive licence (Apache-2.0, MIT, BSD, ISC, CC BY 4.0, CC0)
    or containing NC/ND/GPL terms is rejected and removed immediately.
  - Discussions, Issues and SEP PRs are fetched ONLY for verified commercial-permissive repositories via `gh api graphql`.

Examples:
    .venv/bin/python scripts/mcp_fetch.py --source all
    .venv/bin/python scripts/mcp_fetch.py --source tool-mcp-spec
    .venv/bin/python scripts/mcp_fetch.py --source for-mcp-discussions --limit 25
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure `src/` is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nothingup.corpus.sources import mcp_corpus  # noqa: E402
from nothingup.kernel import paths  # noqa: E402

# Repos where we pull ALL issues & PRs (not just Discussions) because they hold SEPs, spec debates, and WG proposals
FULL_ISSUE_PR_REPOS: frozenset[str] = frozenset(
    {
        "modelcontextprotocol/modelcontextprotocol",
        "modelcontextprotocol/ext-apps",
        "modelcontextprotocol/registry",
        "modelcontextprotocol/conformance",
        "modelcontextprotocol/mcpb",
        "modelcontextprotocol/ext-skills",
        "modelcontextprotocol/ext-auth",
        "modelcontextprotocol/ext-events",
        "modelcontextprotocol/ext-tasks",
        "modelcontextprotocol/ext-server-card",
        "modelcontextprotocol/experimental-ext-interceptors",
        "modelcontextprotocol/transports-wg",
        "modelcontextprotocol/core-primitives-wg",
        "modelcontextprotocol/governance-wg",
        "modelcontextprotocol/agents-ig",
        "modelcontextprotocol/financial-services-interest-group",
    }
)


def resolve_mcp_dir(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir) / "sources" / "mcp"
    return paths.data_dir() / "sources" / "mcp"


def load_manifest(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "manifest.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def save_note(out_dir: Path, name: str, **row: Any) -> None:
    m = load_manifest(out_dir)
    m[name] = {**row, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")


# ============================================================================================================
# 1. GIT REPOSITORY CLONING & LICENCE VERIFICATION
# ============================================================================================================

def fetch_repo(full_name: str, repos_dir: Path, root_dir: Path) -> tuple[Path | None, str | None]:
    """Shallow-clone or fast-forward a `modelcontextprotocol/*` repository and verify its LICENSE file."""
    short = full_name.split("/")[-1]
    dest = repos_dir / short
    url = f"https://github.com/{full_name}.git"
    repos_dir.mkdir(parents=True, exist_ok=True)

    if (dest / ".git").exists():
        r = subprocess.run(
            ["git", "-C", str(dest), "pull", "--ff-only", "--depth", "1"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode != 0:
            print(f"  [cached] {full_name} (pull note: {r.stderr.strip()[:120]})", flush=True)
    else:
        print(f"  [clone] {full_name}...", flush=True)
        r = subprocess.run(
            ["git", "-c", "core.symlinks=false", "clone", "--depth", "1", url, str(dest)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if r.returncode != 0:
            print(f"  [error] clone failed for {full_name}: {r.stderr.strip()[-200:]}", flush=True)
            save_note(root_dir, f"repo:{short}", repo=full_name, status="clone_failed", error=r.stderr.strip()[-200:])
            return None, None

    lic = mcp_corpus.verify_commercial_repo_license(dest)
    if lic is None:
        print(f"  [REJECTED LICENSE] {full_name} — no verified commercial-permissive LICENSE; removing clone", flush=True)
        shutil.rmtree(dest, ignore_errors=True)
        save_note(root_dir, f"repo:{short}", repo=full_name, status="excluded_license", url=url)
        return None, None

    sha_proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else ""
    save_note(
        root_dir,
        f"repo:{short}",
        repo=full_name,
        status="admitted",
        licence=lic,
        commit=sha,
        url=f"https://github.com/{full_name}",
    )
    print(f"  [ok] {full_name} ({lic}) @ {sha[:10]}", flush=True)
    return dest, lic


def fetch_repos_batch(repos: tuple[str, ...], root_dir: Path, *, limit: int | None = None) -> dict[str, str]:
    repos_dir = root_dir / "repos"
    target_repos = repos[:limit] if limit is not None else repos
    verified: dict[str, str] = {}
    for full_name in target_repos:
        _, lic = fetch_repo(full_name, repos_dir, root_dir)
        if lic:
            verified[full_name] = lic
    return verified


# ============================================================================================================
# 2. GITHUB DISCUSSIONS, SEP PROPOSALS, ISSUES & PR THREADS (via `gh api graphql`)
# ============================================================================================================

_DISCUSSIONS_GQL = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  repository(owner: $owner, name: $name) {
    hasDiscussionsEnabled
    discussions(first: $pageSize, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        url
        createdAt
        body
        author { login }
        category { name }
        labels(first: 10) { nodes { name } }
        comments(first: 60) {
          nodes {
            author { login }
            createdAt
            body
            isAnswer
            replies(first: 30) {
              nodes {
                author { login }
                createdAt
                body
                isAnswer
              }
            }
          }
        }
      }
    }
  }
}
"""

_ISSUES_GQL = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  repository(owner: $owner, name: $name) {
    issues(first: $pageSize, after: $cursor, orderBy: {field: COMMENTS, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        url
        state
        createdAt
        body
        author { login }
        labels(first: 10) { nodes { name } }
        comments(first: 60) {
          nodes {
            author { login }
            createdAt
            body
          }
        }
      }
    }
  }
}
"""

_PRS_GQL = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: $pageSize, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        url
        state
        createdAt
        body
        author { login }
        labels(first: 10) { nodes { name } }
        comments(first: 50) {
          nodes {
            author { login }
            createdAt
            body
          }
        }
        reviews(first: 30) {
          nodes {
            author { login }
            createdAt
            body
          }
        }
      }
    }
  }
}
"""


def _gh_graphql(query: str, variables: dict[str, Any], *, tries: int = 4) -> dict[str, Any] | None:
    cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
    for k, v in variables.items():
        if v is None:
            continue
        if isinstance(v, int):
            cmd.extend(["-F", f"{k}={v}"])
        else:
            cmd.extend(["-f", f"{k}={v}"])
    for attempt in range(tries):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            try:
                payload = json.loads(r.stdout)
                if "data" in payload:
                    return payload
            except json.JSONDecodeError:
                pass
        err = (r.stderr or r.stdout or "").strip()
        if "NOT_FOUND" in err or "Could not resolve" in err:
            return None
        wait = min(3.0 * (2**attempt), 45.0)
        print(f"    [gh retry {attempt + 1}/{tries}] waiting {wait:.0f}s: {err[:140]}", flush=True)
        time.sleep(wait)
    return None


def _load_seen(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {int(ln.strip()) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().isdigit()}


def fetch_repo_discussions(
    full_name: str,
    lic_tag: str,
    disc_dir: Path,
    *,
    max_items: int | None = None,
    delay_s: float = 0.2,
) -> int:
    owner, name = full_name.split("/", 1)
    out_path = disc_dir / f"{name}_discussions.jsonl"
    seen_path = disc_dir / f"{name}_discussions.seen"
    disc_dir.mkdir(parents=True, exist_ok=True)
    seen = _load_seen(seen_path)
    saved = sum(1 for _ in out_path.open(encoding="utf-8")) if out_path.exists() else 0
    if max_items is not None and saved >= max_items:
        return saved

    cursor: str | None = None
    page_size = min(25, max_items) if max_items is not None else 50
    pages = 0
    with out_path.open("a", encoding="utf-8") as out_fh, seen_path.open("a", encoding="utf-8") as seen_fh:
        while True:
            if max_items is not None and saved >= max_items:
                break
            payload = _gh_graphql(
                _DISCUSSIONS_GQL,
                {"owner": owner, "name": name, "cursor": cursor, "pageSize": page_size},
            )
            if not payload:
                break
            repo_obj = (payload.get("data") or {}).get("repository") or {}
            if not repo_obj.get("hasDiscussionsEnabled"):
                break
            conn = repo_obj.get("discussions") or {}
            nodes = conn.get("nodes") or []
            if not nodes:
                break
            pages += 1
            for node in nodes:
                if max_items is not None and saved >= max_items:
                    break
                num = int(node.get("number") or 0)
                if not num or num in seen:
                    continue
                seen.add(num)
                seen_fh.write(f"{num}\n")

                flat_comments: list[dict[str, Any]] = []
                for c in (node.get("comments") or {}).get("nodes") or []:
                    c_author = ((c.get("author") or {}).get("login")) or ""
                    flat_comments.append(
                        {
                            "author": c_author,
                            "created_at": c.get("createdAt") or "",
                            "body": c.get("body") or "",
                            "is_answer": bool(c.get("isAnswer")),
                        }
                    )
                    for rep in (c.get("replies") or {}).get("nodes") or []:
                        flat_comments.append(
                            {
                                "author": ((rep.get("author") or {}).get("login")) or "",
                                "created_at": rep.get("createdAt") or "",
                                "body": rep.get("body") or "",
                                "is_answer": bool(rep.get("isAnswer")),
                                "reply_to": c_author,
                            }
                        )

                rec = {
                    "repo": full_name,
                    "repo_license": lic_tag,
                    "kind": "discussion",
                    "number": num,
                    "title": node.get("title") or "",
                    "url": node.get("url") or "",
                    "created_at": node.get("createdAt") or "",
                    "author": ((node.get("author") or {}).get("login")) or "",
                    "category": ((node.get("category") or {}).get("name")) or "",
                    "labels": [lb.get("name") for lb in ((node.get("labels") or {}).get("nodes") or []) if lb.get("name")],
                    "body": node.get("body") or "",
                    "comments": flat_comments,
                }
                if mcp_corpus.format_github_thread(rec) is not None:
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    saved += 1
            out_fh.flush()
            seen_fh.flush()
            pinfo = conn.get("pageInfo") or {}
            if not pinfo.get("hasNextPage") or not pinfo.get("endCursor"):
                break
            cursor = pinfo["endCursor"]
            if delay_s > 0:
                time.sleep(delay_s)
    if saved > 0:
        print(f"  [discussions:{name}] saved {saved} multi-turn discussions ({pages} pages)", flush=True)
    return saved


def fetch_repo_issues_and_prs(
    full_name: str,
    lic_tag: str,
    disc_dir: Path,
    *,
    max_issues: int = 800,
    max_prs: int = 400,
    delay_s: float = 0.2,
) -> tuple[int, int]:
    """Fetch high-signal Issues (sorted by comment count) and SEP/design PR threads via GraphQL."""
    owner, name = full_name.split("/", 1)
    disc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Issues (ordered by COMMENTS DESC so we get the richest design debates first)
    iss_path = disc_dir / f"{name}_issues.jsonl"
    iss_seen_path = disc_dir / f"{name}_issues.seen"
    iss_seen = _load_seen(iss_seen_path)
    iss_saved = sum(1 for _ in iss_path.open(encoding="utf-8")) if iss_path.exists() else 0

    if iss_saved < max_issues:
        cursor: str | None = None
        page_size = min(50, max_issues)
        zero_comment_streak = 0
        with iss_path.open("a", encoding="utf-8") as out_fh, iss_seen_path.open("a", encoding="utf-8") as seen_fh:
            while iss_saved < max_issues:
                payload = _gh_graphql(
                    _ISSUES_GQL,
                    {"owner": owner, "name": name, "cursor": cursor, "pageSize": page_size},
                )
                if not payload:
                    break
                conn = ((payload.get("data") or {}).get("repository") or {}).get("issues") or {}
                nodes = conn.get("nodes") or []
                if not nodes:
                    break
                for node in nodes:
                    if iss_saved >= max_issues:
                        break
                    num = int(node.get("number") or 0)
                    if not num or num in iss_seen:
                        continue
                    iss_seen.add(num)
                    seen_fh.write(f"{num}\n")
                    c_nodes = (node.get("comments") or {}).get("nodes") or []
                    if not c_nodes:
                        zero_comment_streak += 1
                    else:
                        zero_comment_streak = 0
                    rec = {
                        "repo": full_name,
                        "repo_license": lic_tag,
                        "kind": "issue",
                        "number": num,
                        "title": node.get("title") or "",
                        "url": node.get("url") or "",
                        "created_at": node.get("createdAt") or "",
                        "author": ((node.get("author") or {}).get("login")) or "",
                        "labels": [lb.get("name") for lb in ((node.get("labels") or {}).get("nodes") or []) if lb.get("name")],
                        "body": node.get("body") or "",
                        "comments": [
                            {
                                "author": ((c.get("author") or {}).get("login")) or "",
                                "created_at": c.get("createdAt") or "",
                                "body": c.get("body") or "",
                            }
                            for c in c_nodes
                        ],
                    }
                    if mcp_corpus.format_github_thread(rec) is not None:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        iss_saved += 1
                out_fh.flush()
                seen_fh.flush()
                # Since issues are sorted by comment count descending, stop once we hit uncommented issues
                if zero_comment_streak >= 30:
                    break
                pinfo = conn.get("pageInfo") or {}
                if not pinfo.get("hasNextPage") or not pinfo.get("endCursor"):
                    break
                cursor = pinfo["endCursor"]
                if delay_s > 0:
                    time.sleep(delay_s)

    # 2. Pull Requests (SEP proposals & spec design PRs with substantive discussion/reviews)
    pr_path = disc_dir / f"{name}_prs.jsonl"
    pr_seen_path = disc_dir / f"{name}_prs.seen"
    pr_seen = _load_seen(pr_seen_path)
    pr_saved = sum(1 for _ in pr_path.open(encoding="utf-8")) if pr_path.exists() else 0

    if pr_saved < max_prs:
        cursor = None
        page_size = min(40, max_prs)
        pages_walked = 0
        max_pages = 35 if full_name == mcp_corpus.SPEC_REPO else 12
        with pr_path.open("a", encoding="utf-8") as out_fh, pr_seen_path.open("a", encoding="utf-8") as seen_fh:
            while pr_saved < max_prs and pages_walked < max_pages:
                payload = _gh_graphql(
                    _PRS_GQL,
                    {"owner": owner, "name": name, "cursor": cursor, "pageSize": page_size},
                )
                if not payload:
                    break
                conn = ((payload.get("data") or {}).get("repository") or {}).get("pullRequests") or {}
                nodes = conn.get("nodes") or []
                if not nodes:
                    break
                pages_walked += 1
                for node in nodes:
                    if pr_saved >= max_prs:
                        break
                    num = int(node.get("number") or 0)
                    if not num or num in pr_seen:
                        continue
                    pr_seen.add(num)
                    seen_fh.write(f"{num}\n")
                    merged_comments: list[dict[str, Any]] = []
                    for c in (node.get("comments") or {}).get("nodes") or []:
                        merged_comments.append(
                            {
                                "author": ((c.get("author") or {}).get("login")) or "",
                                "created_at": c.get("createdAt") or "",
                                "body": c.get("body") or "",
                            }
                        )
                    for rev in (node.get("reviews") or {}).get("nodes") or []:
                        if (rev.get("body") or "").strip():
                            merged_comments.append(
                                {
                                    "author": ((rev.get("author") or {}).get("login")) or "",
                                    "created_at": rev.get("createdAt") or "",
                                    "body": rev.get("body") or "",
                                }
                            )
                    merged_comments.sort(key=lambda x: x.get("created_at") or "")
                    rec = {
                        "repo": full_name,
                        "repo_license": lic_tag,
                        "kind": "pr",
                        "number": num,
                        "title": node.get("title") or "",
                        "url": node.get("url") or "",
                        "created_at": node.get("createdAt") or "",
                        "author": ((node.get("author") or {}).get("login")) or "",
                        "labels": [lb.get("name") for lb in ((node.get("labels") or {}).get("nodes") or []) if lb.get("name")],
                        "body": node.get("body") or "",
                        "comments": merged_comments,
                    }
                    if mcp_corpus.format_github_thread(rec) is not None:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        pr_saved += 1
                out_fh.flush()
                seen_fh.flush()
                pinfo = conn.get("pageInfo") or {}
                if not pinfo.get("hasNextPage") or not pinfo.get("endCursor"):
                    break
                cursor = pinfo["endCursor"]
                if delay_s > 0:
                    time.sleep(delay_s)

    if iss_saved or pr_saved:
        print(f"  [issues+prs:{name}] saved {iss_saved} issues, {pr_saved} PRs", flush=True)
    return iss_saved, pr_saved


def fetch_all_discussions(root_dir: Path, *, limit: int | None = None) -> None:
    print("\n=== [for-mcp-discussions] Fetching GitHub Discussions, SEPs & Design Threads ===", flush=True)
    if not shutil.which("gh"):
        raise RuntimeError("`gh` CLI is required to fetch MCP GitHub Discussions via GraphQL.")
    disc_dir = root_dir / "discussions"
    repos_dir = root_dir / "repos"
    target_repos = mcp_corpus.DISCUSSION_REPOS[: (2 if limit is not None else len(mcp_corpus.DISCUSSION_REPOS))]

    totals = {"discussions": 0, "issues": 0, "prs": 0}
    for full_name in target_repos:
        short = full_name.split("/")[-1]
        repo_dir = repos_dir / short
        lic = mcp_corpus.verify_commercial_repo_license(repo_dir)
        if lic is None:
            # Ensure we clone & verify LICENSE before fetching any discussions from a repo
            _, lic = fetch_repo(full_name, repos_dir, root_dir)
        if lic is None:
            print(f"  [skip] {full_name}: no verified commercial-permissive LICENSE", flush=True)
            continue

        d_count = fetch_repo_discussions(full_name, lic, disc_dir, max_items=limit)
        totals["discussions"] += d_count

        if full_name in FULL_ISSUE_PR_REPOS:
            i_cap = limit if limit is not None else (1500 if full_name == mcp_corpus.SPEC_REPO else 400)
            p_cap = limit if limit is not None else (800 if full_name == mcp_corpus.SPEC_REPO else 200)
            ic, pc = fetch_repo_issues_and_prs(full_name, lic, disc_dir, max_issues=i_cap, max_prs=p_cap)
            totals["issues"] += ic
            totals["prs"] += pc
        else:
            # For SDK repos, grab top discussed design issues (skip PR churn)
            i_cap = limit if limit is not None else 150
            ic, pc = fetch_repo_issues_and_prs(full_name, lic, disc_dir, max_issues=i_cap, max_prs=0)
            totals["issues"] += ic
            totals["prs"] += pc

    save_note(
        root_dir,
        "for-mcp-discussions",
        status="admitted",
        licence="Apache-2.0 / MIT (verified per repo LICENSE; Apache-2.0 §1/§5 & GitHub ToS §D.6)",
        discussions=totals["discussions"],
        issues=totals["issues"],
        prs=totals["prs"],
    )
    print(
        f"  [for-mcp-discussions] done: {totals['discussions']:,} discussions, "
        f"{totals['issues']:,} issues, {totals['prs']:,} PR threads",
        flush=True,
    )


# ============================================================================================================
# CLI
# ============================================================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch commercial-clean MCP specs, docs, extensions, SDKs & discussions.")
    ap.add_argument(
        "--source",
        default="all",
        choices=["all", *mcp_corpus.SOURCES],
        help="Which MCP source group to fetch (default: all)",
    )
    ap.add_argument("--data-dir", default=None, help="Override Nothing Up data directory")
    ap.add_argument("--limit", type=int, default=None, help="Smoke-test cap on repos/items per source")
    args = ap.parse_args(argv)

    root_dir = resolve_mcp_dir(args.data_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"MCP corpus root: {root_dir}", flush=True)

    src = args.source
    if src in ("all", "tool-mcp-spec", "tool-mcp-docs"):
        print("\n=== [tool-mcp-spec / tool-mcp-docs] Fetching modelcontextprotocol/modelcontextprotocol ===", flush=True)
        fetch_repos_batch((mcp_corpus.SPEC_REPO,), root_dir)

    if src in ("all", "tool-mcp-extensions"):
        print("\n=== [tool-mcp-extensions] Fetching official MCP extensions, Registry, Conformance & WGs ===", flush=True)
        fetch_repos_batch(mcp_corpus.EXTENSION_REPOS, root_dir, limit=args.limit)

    if src in ("all", "tool-mcp-sdks"):
        print("\n=== [tool-mcp-sdks] Fetching official MCP SDKs, Reference Servers & Inspector ===", flush=True)
        fetch_repos_batch(mcp_corpus.SDK_REPOS, root_dir, limit=args.limit)

    if src in ("all", "for-mcp-discussions"):
        fetch_all_discussions(root_dir, limit=args.limit)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
