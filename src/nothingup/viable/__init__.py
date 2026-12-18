"""Nothing Up as a viable system, laid out by system (Justin, 2026-11-07: "structure it like Liberty Machine in the file directory").

Each folder is one of Beer's systems and holds the code it owns:

- s1_operations: the voyages and the fitouts they sail (running a fitout's prechecks, readiness to sail)
- s2_coordination: what keeps operations from colliding (the shared tokeniser every class reads through)
- s3_control: resources and the gate (the Postgres fitout store, the library checks, the precheck gate)
- s3star_audit: independent checks that cleaning and the stores still do what they say
- s4_intelligence: the outside view and the next version (planned prechecks and the measurements behind them)
- s5_policy: the standards (what clean text is; the policies Justin adopts)

The older single-file map (thorp/liberty_machine.py) keeps the policies, the gate and the helm until they move here.
"""

from __future__ import annotations

from nothingup.kernel import protocols as _protocols


def _ship_store_sizes() -> list[dict]:
    from nothingup.viable import ship_store

    return ship_store.sizes()


def _compile_cache_key(spec: dict, gpu: str) -> str:
    import hashlib
    import json

    from nothingup.viable.s1_operations import charter, sea_trial

    raw = json.dumps([gpu, sea_trial.shape_key(spec), list(charter.groups_for(spec))], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _store_status_mod():
    from nothingup.viable import store

    return store


def _run_state_mod():
    from nothingup.viable import run_state

    return run_state


def _versioning_mod():
    from nothingup.viable import versioning

    return versioning


def _ladder_mod():
    from nothingup.viable import ladder

    return ladder


def _metrics_matching(rid: str, prefix: str) -> list[dict]:
    from nothingup.viable import ledger_store

    return ledger_store.metrics_matching(rid, prefix)


def _ledger_mod():
    from nothingup.viable import ledger

    return ledger


def _readings_mod():
    from nothingup.viable.s4_intelligence import readings

    return readings


def _s2_charter_mod():
    from nothingup.viable.s2_coordination import charter

    return charter


def _alert_fn(msg: str, **kw) -> None:
    from nothingup.viable.s2_coordination import notifier

    notifier.alert(msg, notify=False, **kw)


def _s3_charter_mod():
    from nothingup.viable.s3_control import charter

    return charter


def _queue_store_mod():
    from nothingup.viable.s2_coordination import queue_store

    return queue_store


def _fleet_mod():
    from nothingup.viable import fleet

    return fleet


def _coordinated_mod():
    from nothingup.viable import coordinated

    return coordinated


def _passport_mod():
    from nothingup.viable import passport

    return passport


def _liberty_machine_mod():
    from nothingup.viable import liberty_machine

    return liberty_machine


def _ledger_store_mod():
    from nothingup.viable import ledger_store

    return ledger_store


def _s5_deck_mod():
    from nothingup.viable.s5_policy import deck

    return deck


def _s2_tagger_mod():
    from nothingup.viable.s2_coordination import tagger

    return tagger


def _ogden_mod():
    from nothingup.viable import ogden

    return ogden


def _s5_taxonomy_mod():
    from nothingup.viable.s5_policy import taxonomy

    return taxonomy


def _s2_specs_mod():
    from nothingup.viable.s2_coordination import specs

    return specs


def _s4_wager_mod():
    from nothingup.viable.s4_intelligence import wager

    return wager


def _persona_store_mod():
    from nothingup.viable import persona_store

    return persona_store


def _manifest_store_mod():
    from nothingup.viable import manifest_store

    return manifest_store


def _records_mod():
    from nothingup.viable import records

    return records


def _s2_queue_read_mod():
    from nothingup.viable.s2_coordination import queue_read

    return queue_read


def _lifecycle_mod():
    from nothingup.viable import lifecycle

    return lifecycle


def _fitouts_mod():
    from nothingup.viable import fitouts

    return fitouts


def _stores_mod():
    from nothingup.viable import stores

    return stores


def _charter_store_mod():
    from nothingup.viable import charter_store

    return charter_store


def _precheck_item_mod():
    from nothingup.viable import precheck_item

    return precheck_item


def _s3_prechecks_mod():
    from nothingup.viable.s3_control import prechecks

    return prechecks


def _purposes_mod():
    from nothingup.viable import purposes

    return purposes


def _rbac_mod():
    from nothingup.viable import rbac

    return rbac


def _user_memory_mod():
    from nothingup.viable import memory

    return memory


def _charter_render_mod():
    from nothingup.viable import charter_render

    return charter_render


_protocols.register_hook("ship_store_sizes", _ship_store_sizes)
_protocols.register_hook("compile_cache_key", _compile_cache_key)
_protocols.register_hook("store_mod", _store_status_mod)
_protocols.register_hook("run_state_mod", _run_state_mod)
_protocols.register_hook("versioning_mod", _versioning_mod)
_protocols.register_hook("ladder_mod", _ladder_mod)
_protocols.register_hook("metrics_matching", _metrics_matching)
_protocols.register_hook("ledger_mod", _ledger_mod)
_protocols.register_hook("readings_mod", _readings_mod)
_protocols.register_hook("s2_charter_mod", _s2_charter_mod)
_protocols.register_hook("s3_charter_mod", _s3_charter_mod)
_protocols.register_hook("alert_fn", _alert_fn)
_protocols.register_hook("queue_store_mod", _queue_store_mod)
_protocols.register_hook("fleet_mod", _fleet_mod)
_protocols.register_hook("coordinated_mod", _coordinated_mod)
_protocols.register_hook("passport_mod", _passport_mod)
_protocols.register_hook("liberty_machine_mod", _liberty_machine_mod)
_protocols.register_hook("ledger_store_mod", _ledger_store_mod)
_protocols.register_hook("s5_deck_mod", _s5_deck_mod)
_protocols.register_hook("s2_tagger_mod", _s2_tagger_mod)
_protocols.register_hook("ogden_mod", _ogden_mod)
_protocols.register_hook("s5_taxonomy_mod", _s5_taxonomy_mod)
_protocols.register_hook("s2_specs_mod", _s2_specs_mod)
_protocols.register_hook("s4_wager_mod", _s4_wager_mod)
_protocols.register_hook("persona_store_mod", _persona_store_mod)
_protocols.register_hook("manifest_store_mod", _manifest_store_mod)
_protocols.register_hook("records_mod", _records_mod)
_protocols.register_hook("s2_queue_read_mod", _s2_queue_read_mod)
_protocols.register_hook("lifecycle_mod", _lifecycle_mod)
_protocols.register_hook("fitouts_mod", _fitouts_mod)
_protocols.register_hook("stores_mod", _stores_mod)
_protocols.register_hook("charter_store_mod", _charter_store_mod)
_protocols.register_hook("precheck_item_mod", _precheck_item_mod)
_protocols.register_hook("s3_prechecks_mod", _s3_prechecks_mod)
_protocols.register_hook("purposes_mod", _purposes_mod)
_protocols.register_hook("rbac_mod", _rbac_mod)
_protocols.register_hook("user_memory_mod", _user_memory_mod)
def _spec_store_mod():
    from nothingup.viable import spec_store

    return spec_store


def _async_score_mod():
    from nothingup.viable.s2_coordination import async_score

    return async_score


def _rl_verifier_factory(role_name: str = "operator"):
    """Build a warm `Sandbox` + persistent `_OntologyWorld` + `VerifierRegistry` bundle for chartered RLVR."""
    from nothingup.eval.evaluators.ontology_v2 import _OntologyWorld
    from nothingup.kernel import grpo_torch
    from nothingup.viable import rbac

    sb = None
    try:
        from nothingup.corpus.reasoning.sandbox import Sandbox

        sb = Sandbox()
    except Exception:  # noqa: BLE001
        sb = None
    world = _OntologyWorld(rbac.parse_role(role_name), sandbox=sb)
    reg = grpo_torch.VerifierRegistry(max_workers=4)
    reg.set_fallback(world.run)
    return {"sandbox": sb, "world": world, "registry": reg}


_protocols.register_hook("charter_render_mod", _charter_render_mod)
_protocols.register_hook("spec_store_mod", _spec_store_mod)
_protocols.register_hook("async_score_mod", _async_score_mod)
_protocols.register_hook("rl_verifier_factory", _rl_verifier_factory)


def _s4_reports_mod():
    from nothingup.viable.s4_intelligence import reports

    return reports


_protocols.register_hook("s4_reports_mod", _s4_reports_mod)
