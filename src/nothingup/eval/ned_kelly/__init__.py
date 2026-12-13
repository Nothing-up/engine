"""Ned Kelly: the interval task, the 300k's next chapter (16 November).

Ned Kelly answers "what happened in the last N hours" with a six-way move — 1, 4, 8, 16 or 24
hours, or decline — chosen from the user's words, the current date/time and the timezone. The
harness computes the window in UTC, fetches, filters by the Australia-approved admission rule, and
returns an MCP App payload to the chat terminal with the three categories Justin set for the first
version: **global, local, sports**.

The model's entire job is the move. Prose is the harness's, not Ned Kelly's, and there is one tool
call, one answer, no multi-turn. Everything in here is testable without a key or a trained model:
the Exa client stubs deterministically, the classifier falls back to a keyword heuristic, and the
eval reads any finished run's checkpoint by likelihood the way the fleet reads When2Call.
"""
