"""Layer `eval` of the 5-layer Thorp architecture."""

from __future__ import annotations

from nothingup.kernel import protocols as _protocols


def _evaluators_mod():
    from nothingup.eval import evaluators

    return evaluators


def _eval_pips_mod():
    from nothingup.eval.evaluators import pips

    return pips


def _eval_stars_mod():
    from nothingup.eval.evaluators import stars

    return stars


def _eval_cards_mod():
    from nothingup.eval.evaluators import cards

    return cards


def _eval_samples_mod():
    from nothingup.eval.evaluators import samples

    return samples


def _eval_inside_mod():
    from nothingup.eval import inside

    return inside


def _eval_logic_tutor_mod():
    from nothingup.eval import logic_tutor

    return logic_tutor


def _eval_browser_tools_mod():
    from nothingup.eval.evaluators import browser_tools

    return browser_tools


def _eval_reasoning_mod():
    from nothingup.eval.evaluators import reasoning

    return reasoning


def _eval_tool_leg_mod():
    from nothingup.eval import tool_leg

    return tool_leg


def _eval_hull_eval_mod():
    from nothingup.eval import hull_eval

    return hull_eval


def _eval_ned_kelly_dataset_mod():
    from nothingup.eval.ned_kelly import dataset

    return dataset


_protocols.register_hook("evaluators_mod", _evaluators_mod)
_protocols.register_hook("eval_pips_mod", _eval_pips_mod)
_protocols.register_hook("eval_stars_mod", _eval_stars_mod)
_protocols.register_hook("eval_cards_mod", _eval_cards_mod)
_protocols.register_hook("eval_samples_mod", _eval_samples_mod)
_protocols.register_hook("eval_inside_mod", _eval_inside_mod)
_protocols.register_hook("eval_logic_tutor_mod", _eval_logic_tutor_mod)
_protocols.register_hook("eval_browser_tools_mod", _eval_browser_tools_mod)
_protocols.register_hook("eval_reasoning_mod", _eval_reasoning_mod)
_protocols.register_hook("eval_tool_leg_mod", _eval_tool_leg_mod)
_protocols.register_hook("eval_hull_eval_mod", _eval_hull_eval_mod)
_protocols.register_hook("eval_ned_kelly_dataset_mod", _eval_ned_kelly_dataset_mod)


def _eval_persona_mod():
    from nothingup.eval import persona

    return persona


_protocols.register_hook("eval_persona_mod", _eval_persona_mod)
