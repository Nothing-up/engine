"""The one error that means "there is no such thing" (18 November, audit 4.2).

The dashboard's API answered 404 for every `LookupError`, and `KeyError` and `IndexError` are both
`LookupError`s, so a `d["x"]` or `rows[0]` bug anywhere in 8,600 lines of handlers answered 404 and looked like
a missing page. `NotFound` is what a domain function raises when a named thing does not exist (no such ship,
fitout, charter, shelf, policy, source...), and the API maps only that (and a plain `LookupError`) to 404.

It is a `KeyError`, so code that already does `except KeyError:` around such a lookup keeps working, and a test
that expects `KeyError` still passes; `str()` gives the plain message, without a KeyError's added quotes.
"""

from __future__ import annotations


class NotFound(KeyError):
    """No such thing: the message names it ("no fitout 'x'")."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "not found"
