"""Pure-Python shims for `emoji.is_emoji` and `syllapy.count` when optional wheels are absent."""
from __future__ import annotations
import re
import unicodedata


class _EmojiShim:
    @staticmethod
    def is_emoji(ch: str) -> bool:
        if not ch:
            return False
        cp = ord(ch[0])
        if (
            0x1F300 <= cp <= 0x1FAFF
            or 0x2600 <= cp <= 0x27BF
            or 0x2300 <= cp <= 0x23FF
            or 0xFE00 <= cp <= 0xFE0F
            or cp in (0x200D, 0x2B50, 0x2B55, 0x2934, 0x2935, 0x2B05, 0x2B06, 0x2B07)
        ):
            return True
        return unicodedata.category(ch[0]) == "So"


class _SyllapyShim:
    @staticmethod
    def count(word: str) -> int:
        w = re.sub(r"[^a-z]", "", (word or "").lower())
        if not w:
            return 0
        if len(w) <= 3:
            return 1
        w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
        w = re.sub(r"^y", "", w)
        groups = re.findall(r"[aeiouy]{1,2}", w)
        return max(1, len(groups))
