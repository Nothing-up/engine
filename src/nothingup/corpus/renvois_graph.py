"""Browser-native *Renvois* knowledge graph engine (29 November 2026).

Provides sub-millisecond entity card lookups, 1-hop/2-hop typed relation traversal,
bidirectional BFS shortest paths + shared-neighbour intersections, and deterministic
pre-hop subgraph extraction for tiny models (7m / 70m / 0.6B).

Backed by a compact graph manifest (`data/library/renvois.json` when present, falling
back to a built-in seed graph covering Enlightenment, Australian, and Nothing Up entities).
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nothingup.kernel import paths

DEFAULT_GRAPH_PATH = paths.ROOT / "data/library/renvois.json"

_NORM_RE = re.compile(r"[^a-z0-9 ]+")


def _norm(text: str) -> str:
    return " ".join(_NORM_RE.sub(" ", str(text or "").lower()).split())


@dataclass(frozen=True, slots=True)
class Node:
    id: str
    title: str
    dates: str
    gloss: str
    aliases: tuple[str, ...] = ()

    def card(self) -> str:
        when = f" ({self.dates})" if self.dates else ""
        return f"{self.title}{when} — {self.gloss}"


@dataclass(frozen=True, slots=True)
class Edge:
    src: str
    rel: str
    dst: str


# Seed graph covering Enlightenment *renvois*, Australian civics/history, and Nothing Up / VSM.
_SEED_NODES: tuple[dict[str, Any], ...] = (
    {"id": "diderot", "title": "Denis Diderot", "dates": "1713–1784",
     "gloss": "French philosopher, co-founder and chief editor of the Encyclopédie",
     "aliases": ["Diderot"]},
    {"id": "voltaire", "title": "Voltaire", "dates": "1694–1778",
     "gloss": "French Enlightenment writer, historian, and philosopher",
     "aliases": ["François-Marie Arouet"]},
    {"id": "dalembert", "title": "Jean le Rond d'Alembert", "dates": "1717–1783",
     "gloss": "French mathematician, physicist, and co-editor of the Encyclopédie",
     "aliases": ["d'Alembert", "Alembert"]},
    {"id": "encyclopedie", "title": "Encyclopédie", "dates": "1751–1772",
     "gloss": "French Enlightenment general encyclopaedia linked by cross-references (renvois)",
     "aliases": ["Encyclopedie"]},
    {"id": "enlightenment", "title": "Age of Enlightenment", "dates": "1685–1815",
     "gloss": "European intellectual movement emphasising reason, empirical science, and liberty",
     "aliases": ["Enlightenment"]},
    {"id": "edith_cowan", "title": "Edith Cowan", "dates": "1861–1932",
     "gloss": "Australian social reformer and first woman elected to an Australian parliament (1921)",
     "aliases": ["Edith Dircksey Cowan"]},
    {"id": "au_federation", "title": "Federation of Australia", "dates": "1901",
     "gloss": "Union of the six British colonies into the Commonwealth of Australia on 1 January 1901",
     "aliases": ["Australian Federation"]},
    {"id": "au_constitution", "title": "Australian Constitution", "dates": "1901",
     "gloss": "Supreme law establishing the Commonwealth of Australia and parliamentary powers",
     "aliases": ["Constitution of Australia"]},
    {"id": "mabo", "title": "Mabo v Queensland (No 2)", "dates": "1992",
     "gloss": "High Court of Australia decision recognising native title and overturning terra nullius",
     "aliases": ["Mabo", "Mabo decision"]},
    {"id": "stafford_beer", "title": "Stafford Beer", "dates": "1926–2002",
     "gloss": "British management cybernetician who created the Viable System Model",
     "aliases": ["Anthony Stafford Beer"]},
    {"id": "vsm", "title": "Viable System Model", "dates": "1972",
     "gloss": "Five-system cybernetic architecture (S1–S5) for autonomous, accountable organisations",
     "aliases": ["VSM"]},
    {"id": "liberty_machine", "title": "Liberty Machine", "dates": "2026",
     "gloss": "Nothing Up's VSM-governed orchestration system (S1 operations through S5 policy)",
     "aliases": ["Nothing Up Liberty Machine"]},
)

_SEED_EDGES: tuple[tuple[str, str, str], ...] = (
    ("diderot", "editor_of", "encyclopedie"),
    ("dalembert", "editor_of", "encyclopedie"),
    ("voltaire", "contributor_to", "encyclopedie"),
    ("diderot", "part_of", "enlightenment"),
    ("voltaire", "part_of", "enlightenment"),
    ("dalembert", "part_of", "enlightenment"),
    ("encyclopedie", "emblem_of", "enlightenment"),
    ("diderot", "collaborated_with", "dalembert"),
    ("au_federation", "enacted_by", "au_constitution"),
    ("edith_cowan", "reformer_in", "au_federation"),
    ("mabo", "interpreted_under", "au_constitution"),
    ("stafford_beer", "created", "vsm"),
    ("liberty_machine", "implements", "vsm"),
    ("liberty_machine", "inspired_by", "encyclopedie"),
)


class RenvoisGraph:
    """In-memory adjacency graph supporting entity resolution, 1/2-hop lookups, shortest paths, and pre-hop."""

    def __init__(self, nodes: list[Node], edges: list[Edge]) -> None:
        self.nodes: dict[str, Node] = {n.id: n for n in nodes}
        self.out_edges: dict[str, list[Edge]] = {n.id: [] for n in nodes}
        self.in_edges: dict[str, list[Edge]] = {n.id: [] for n in nodes}
        self._alias_map: dict[str, str] = {}
        for n in nodes:
            for label in (n.id, n.title, *n.aliases):
                key = _norm(label)
                if key:
                    self._alias_map[key] = n.id
        for e in edges:
            if e.src in self.nodes and e.dst in self.nodes:
                self.out_edges[e.src].append(e)
                self.in_edges[e.dst].append(e)

    def resolve(self, query: str) -> Node | None:
        key = _norm(query)
        if not key:
            return None
        if key in self._alias_map:
            return self.nodes[self._alias_map[key]]
        # Substring fallback (prefer shortest matching label)
        matches = [(len(k), nid) for k, nid in self._alias_map.items() if key in k or k in key]
        if matches:
            matches.sort()
            return self.nodes[matches[0][1]]
        return None

    def neighbours(self, nid: str) -> list[tuple[str, str, str]]:
        """Return list of `(direction, rel, neighbour_id)` for `nid`."""
        out: list[tuple[str, str, str]] = []
        for e in self.out_edges.get(nid, ()):
            out.append(("out", e.rel, e.dst))
        for e in self.in_edges.get(nid, ()):
            out.append(("in", e.rel, e.src))
        return out

    def lookup(self, entity: str, *, hops: int = 1) -> dict[str, Any]:
        node = self.resolve(entity)
        if node is None:
            return {"found": False, "entity": entity, "text": f'no renvoi found for "{entity}"'}
        depth = max(1, min(2, int(hops or 1)))
        lines = [node.card()]
        links: list[str] = []
        hop1_ids: list[str] = []
        for direction, rel, nb_id in self.neighbours(node.id):
            nb = self.nodes[nb_id]
            hop1_ids.append(nb_id)
            if direction == "out":
                links.append(f"{node.title} --[{rel}]--> {nb.title}")
            else:
                links.append(f"{nb.title} --[{rel}]--> {node.title}")
        if links:
            lines.append("Renvois: " + "; ".join(links[:8]))
        if depth >= 2 and hop1_ids:
            hop2: list[str] = []
            seen = {node.id, *hop1_ids}
            for h1 in hop1_ids:
                for _dir, _rel, nb2_id in self.neighbours(h1):
                    if nb2_id not in seen:
                        seen.add(nb2_id)
                        hop2.append(self.nodes[nb2_id].title)
            if hop2:
                lines.append("2-hop neighbours: " + ", ".join(hop2[:8]))
        return {
            "found": True,
            "entity": node.title,
            "node": {"id": node.id, "title": node.title, "dates": node.dates, "gloss": node.gloss},
            "links": links[:8],
            "text": "\n".join(lines),
        }

    def connect(self, entity_a: str, entity_b: str, *, max_hops: int = 2) -> dict[str, Any]:
        na, nb = self.resolve(entity_a), self.resolve(entity_b)
        if na is None or nb is None:
            missing = entity_a if na is None else entity_b
            return {"found": False, "entity": entity_a, "connect_to": entity_b,
                    "text": f'no renvoi found for "{missing}"'}
        if na.id == nb.id:
            return self.lookup(na.title, hops=1)

        # Shared 1-hop neighbours
        nb_a = {nid for _, _, nid in self.neighbours(na.id)}
        nb_b = {nid for _, _, nid in self.neighbours(nb.id)}
        shared_ids = sorted(nb_a & nb_b)
        shared_titles = [
            f"{self.nodes[i].title} ({self.nodes[i].dates})" if self.nodes[i].dates else self.nodes[i].title
            for i in shared_ids
        ]

        # Shortest undirected path via BFS (up to max_hops + 1)
        limit = max(1, min(3, int(max_hops or 2)))
        q: deque[tuple[str, list[tuple[str, str, str, str]]]] = deque([(na.id, [])])
        visited = {na.id}
        path: list[tuple[str, str, str, str]] | None = None
        while q:
            cur, steps = q.popleft()
            if len(steps) >= limit:
                continue
            for direction, rel, nxt in self.neighbours(cur):
                nxt_steps = [*steps, (cur, direction, rel, nxt)]
                if nxt == nb.id:
                    path = nxt_steps
                    q.clear()
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, nxt_steps))

        lines = [na.card(), nb.card()]
        if shared_titles:
            lines.append("Shared links: " + ", ".join(shared_titles[:6]))
        path_str = ""
        if path:
            segs = [self.nodes[path[0][0]].title]
            for _u, direction, rel, v in path:
                arrow = f"--[{rel}]-->" if direction == "out" else f"<--[{rel}]--"
                segs.append(f"{arrow} {self.nodes[v].title}")
            path_str = " ".join(segs)
            lines.append(f"Direct path: {path_str}")
        else:
            lines.append(f"No direct path within {limit} hops.")

        return {
            "found": True,
            "entity": na.title,
            "connect_to": nb.title,
            "shared": shared_titles,
            "path": path_str,
            "text": "\n".join(lines),
        }

    def pre_hop(self, prompt: str) -> str:
        """Deterministic pre-hop entity scanner: matches known entities in `prompt` and returns a compact
        subgraph block ready for injection before a small model generates its first token."""
        norm_p = f" {_norm(prompt)} "
        matched_ids: list[str] = []
        # Match longest labels first so multi-word titles win over short substrings
        for label, nid in sorted(self._alias_map.items(), key=lambda x: -len(x[0])):
            if len(label) < 4:
                continue
            if f" {label} " in norm_p and nid not in matched_ids:
                matched_ids.append(nid)
        if not matched_ids:
            return ""
        if len(matched_ids) >= 2:
            return self.connect(matched_ids[0], matched_ids[1], max_hops=2)["text"]
        return self.lookup(matched_ids[0], hops=1)["text"]


_DEFAULT_GRAPH: RenvoisGraph | None = None


def load_graph(path: Path | None = None) -> RenvoisGraph:
    """Load the Renvois graph from `data/library/renvois.json` if present, else the built-in seed graph."""
    global _DEFAULT_GRAPH
    if path is None and _DEFAULT_GRAPH is not None:
        return _DEFAULT_GRAPH
    target = path or DEFAULT_GRAPH_PATH
    if target.exists():
        raw = json.loads(target.read_text(encoding="utf-8"))
        nodes = [
            Node(
                id=str(n["id"]),
                title=str(n["title"]),
                dates=str(n.get("dates") or ""),
                gloss=str(n.get("gloss") or ""),
                aliases=tuple(n.get("aliases") or ()),
            )
            for n in raw.get("nodes") or []
        ]
        edges = [Edge(src=str(e[0]), rel=str(e[1]), dst=str(e[2])) for e in raw.get("edges") or []]
        g = RenvoisGraph(nodes, edges)
    else:
        nodes = [
            Node(
                id=n["id"],
                title=n["title"],
                dates=n["dates"],
                gloss=n["gloss"],
                aliases=tuple(n.get("aliases") or ()),
            )
            for n in _SEED_NODES
        ]
        edges = [Edge(src=s, rel=r, dst=d) for s, r, d in _SEED_EDGES]
        g = RenvoisGraph(nodes, edges)
    if path is None:
        _DEFAULT_GRAPH = g
    return g


def query(entity: str, *, connect_to: str | None = None, hops: int = 1, graph: RenvoisGraph | None = None) -> dict[str, Any]:
    """Query the Renvois graph: single-entity card + links, or 2-entity shortest path + shared links."""
    g = graph or load_graph()
    if connect_to and str(connect_to).strip():
        return g.connect(entity, str(connect_to).strip(), max_hops=max(2, int(hops or 2)))
    return g.lookup(entity, hops=hops)
