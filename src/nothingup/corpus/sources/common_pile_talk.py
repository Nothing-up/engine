"""People talking, from Common Pile: Ubuntu IRC, Stack Exchange threads and GitHub issues (8 December).

Justin, 8 December: conversation share >= 10% across the commercial corpus, and for the 1B "plan for having enough content
across the board"; human-written only ("nah I don't want anything built with llama or built with qwen"). These three
Common Pile subsets are the large pools of people talking to one another under open terms:

    common-pile-ubuntu-irc       common-pile/ubuntu_irc_filtered        public domain (Ubuntu's IRC logs)
    common-pile-stackexchange    common-pile/stackexchange_filtered     CC BY-SA, by post date (2.5, 3.0 or 4.0)
    common-pile-github-threads   common-pile/github_archive_filtered    the repository's licence, permissive only

What each takes:

- Written before 1 December 2022 (ChatGPT's release), so no chatbot wrote a line of it. Stack Exchange and GitHub carry
  the thread's creation date; a later reply inside an older thread is a risk this accepts.
- Stack Exchange: not the sites the Knowledge wing already reads from the April 2024 dumps (`SE_HELD`), so no thread is
  read twice.
- GitHub: only repositories whose licence Common Pile marks `permissive`.
- IRC: bots out (ubottu, lubotu and other `*bot` nicks), joins and parts out, each line `nick: words`; a day's log
  needs two people and 500 characters.
- Nothing touching sex, nudity or a fetish (the chat sets' word list, scripts/make_chat_open.py), for the children's
  safety rule.

Records are packed into volumes of about 4M characters (open_corpus.TARGET_CHARS), a record to a span between
`<eos>`/`<bos>`, like Common Corpus. The shards are fetched first by scripts/make/fetch_common_pile_talk.py.

    uv run thorp gather common-pile-ubuntu-irc --allow-unsigned
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterator

from nothingup.corpus.sources.bulk import BulkBook, hf_download, hf_files, register_bulk, safe_id
from nothingup.corpus.sources.open_corpus import SEP, TARGET_CHARS

CUTOFF = "2022-12-01"
ADULT = re.compile(
    r"\b(?:sex|sexual\w*|sexy|orgasm\w*|porn\w*|nud(?:e|ity)|naked|erotic\w*|fetish\w*|kink\w*|bdsm|hentai|nsfw)\b",
    re.I,
)
SE_HELD = {
    "arduino", "bioinformatics", "biology", "chemistry", "cooking", "cs", "diy", "dsp", "earthscience", "electronics",
    "engineering", "gardening", "gis", "health", "physics", "raspberrypi", "robotics", "scicomp", "stats",
}  # fmt: skip
_IRC_LINE = re.compile(r"^\[\d{1,2}:\d{2}\]\s+<([^>]+)>\s?(.*)$")
_IRC_BOT = re.compile(r"(?:^ubot|^lubot|bot\d*`?$|^meetingology$|^ubottu$|^chanserv$|^nickserv$)", re.I)


def irc_text(raw: str) -> tuple[str, int]:
    """A day's log as `nick: words` lines; the number of people (not bots) who spoke."""
    out, people = [], set()
    for line in raw.splitlines():
        m = _IRC_LINE.match(line.strip())
        if not m:
            continue  # actions, joins, parts, topic changes
        nick, words = m.group(1).strip().lstrip("@+"), m.group(2).strip()
        if not words or _IRC_BOT.search(nick):
            continue
        people.add(nick.lower())
        out.append(f"{nick}: {words}")
    return "\n".join(out), len(people)


class CommonPileTalk:
    unsigned = True

    def __init__(self, key: str, prefix: str, name: str, repo: str):
        self.key, self.prefix, self.name, self.repo = key, prefix, name, repo

    def keep(self, row: dict) -> str | None:  # pragma: no cover - the three below
        raise NotImplementedError

    def records(self) -> Iterator[tuple[str, dict]]:
        for file in [f for f in hf_files(self.repo) if f.endswith(".json.gz")]:
            with gzip.open(hf_download(self.repo, file), "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if str(row.get("created") or "9999")[:10] >= CUTOFF:
                        continue
                    text = self.keep(row)
                    if text and not ADULT.search(text):
                        yield text, row

    def books(self, *, limit: int | None = None, offset: int = 0, **_) -> Iterator[BulkBook]:
        n = seen = 0
        docs: list[str] = []
        chars, lo, hi = 0, None, None

        def volume() -> BulkBook:
            return BulkBook(
                ident=safe_id(f"{self.prefix}{n:05d}"),
                title=f"{self.name} · volume {n} ({lo[:4]}–{hi[:4]})",
                authors="Various",
                language="en",
                published=int(hi[:4]),
                origin=f"https://huggingface.co/datasets/{self.repo}",
                text=SEP.join(docs) + "\n",
                extra={"source": self.key, "rows": len(docs), "first": lo, "last": hi},
            )

        for text, row in self.records():
            day = str(row.get("created"))[:10]
            lo, hi = min(lo or day, day), max(hi or day, day)
            docs.append(text)
            chars += len(text) + len(SEP)
            if chars < TARGET_CHARS:
                continue
            n += 1
            if n > offset:
                yield volume()
                seen += 1
                if limit is not None and seen >= limit:
                    return
            docs, chars, lo, hi = [], 0, None, None
        if docs:
            n += 1
            if n > offset:
                yield volume()


class UbuntuIrc(CommonPileTalk):
    def __init__(self):
        super().__init__("common-pile-ubuntu-irc", "cpirc-", "Ubuntu IRC (Common Pile)", "common-pile/ubuntu_irc_filtered")

    def keep(self, row: dict) -> str | None:
        text, people = irc_text(row.get("text") or "")
        if people < 2 or len(text) < 500:
            return None
        channel = (row.get("metadata") or {}).get("channel", "")
        return f"{channel}, {str(row.get('created'))[:10]}\n{text}"


class StackExchange(CommonPileTalk):
    def __init__(self):
        super().__init__(
            "common-pile-stackexchange", "cpse-", "Stack Exchange threads (Common Pile)", "common-pile/stackexchange_filtered"
        )

    def keep(self, row: dict) -> str | None:
        site = str((row.get("metadata") or {}).get("site", "")).split(".")[0]
        if site in SE_HELD:
            return None
        text = (row.get("text") or "").strip()
        return text if len(text) >= 300 else None


class GithubThreads(CommonPileTalk):
    def __init__(self):
        super().__init__(
            "common-pile-github-threads", "cpgh-", "GitHub issues and pull requests (Common Pile)",
            "common-pile/github_archive_filtered",
        )  # fmt: skip

    def keep(self, row: dict) -> str | None:
        md = row.get("metadata") or {}
        if md.get("license_type") != "permissive" or len(md.get("authors") or []) < 2:
            return None  # a thread needs two people in it
        text = (row.get("text") or "").strip()
        return text if len(text) >= 300 else None


for _src in (UbuntuIrc(), StackExchange(), GithubThreads()):
    register_bulk(_src)
