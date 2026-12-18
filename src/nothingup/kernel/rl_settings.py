"""Settings the schema accepts and no trainer reads (18 December 2026).

A launch that sets one is refused: it would train on a built-in value while the charter says another.
Take a name off this list when the trainer starts reading it (tests/test_charter_on_the_box.py holds
the list to the code). Only the `rl` block has been audited.
"""

from __future__ import annotations

UNREAD_RL_SETTINGS = ("rft_warmup_steps", "prompts_per_step", "simpo_beta", "simpo_gamma")


def unread_settings(spec: dict) -> list[str]:
    rl = spec.get("rl")
    if not isinstance(rl, dict):
        return []
    return [f"rl.{key} is set and no trainer reads it" for key in UNREAD_RL_SETTINGS if rl.get(key) is not None]
