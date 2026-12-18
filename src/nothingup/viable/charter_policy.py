"""The charter's policy checks in one place (15 November): what a value set can render, what a queue line must carry, and
which lane a backend implies.

The rules themselves live with the model and the renderer: `charter_render.validate` owns the catalogue, the shape rules
and the backend's built components; `models.components` owns the layer plan. This module is the shared entry point, so the
page's dry run, `queue add`, the coordinator and the Liberty Machine's policies ask the same questions in the same order.
It does not keep a second copy of the rules.

- `check_values(size, version, delta)`: the problems that would stop a spec being rendered.
- `check_required(spec)`: the `charter_required` policy, for a spec that carries no `chartered` block. The queue lines
  that predate the rule are named once in `LEGACY_UNCHARTERED`; each is removed when it is re-rendered or retired.
- `check_queue_line(text)`: the same check at the queue's edge, on a spec line that can be found on disk.
- `lane_of(values)`: the lane a backend implies (torch is a hired GPU; MLX is the Mac). The coordinator owns the final
  call, including a large preset that must go abroad; this is the hint the page shows.
"""

from __future__ import annotations

from nothingup.viable import charter_render as R
from nothingup.viable import charter_store as S

# The lines already in the queue before the chartered rule (15 November; `thorp queue audit`). They are grandfathered
# until re-rendered; a new line is never admitted by this list.
LEGACY_UNCHARTERED = frozenset({
    "300k@v0.0.6-wide-quad", "300k@v0.0.6-wide-25k",
    "9m@v0.0.6-fleetmarks-tools3", "1m@v0.0.6-v4096", "1m@v0.0.6-lr-half", "1m@v0.0.6-lr-quarter",
    "1m@v0.0.6-warm5", "9m@v0.0.6-books-topic-d2", "1m@v0.0.6-rigged",
    "9m@v0.0.6-fleetmarks-rigged", "9m@v0.0.6-fleetmarks-wide", "1m@v0.0.6-more",
    "9m@v0.0.6-fleetmarks-more",
})


def check_values(size: str, version: int, delta: dict | None = None) -> list[str]:
    """Why this version (with an optional delta) cannot be rendered; empty when it can."""
    cat = R.Catalogue.load()
    values = S.values(size, version)
    return R.validate(cat, size, values, delta or {})


def lane_of(values: dict) -> str:
    """The lane the backend implies: torch sails on a hired GPU, MLX on the Mac (the coordinator may still send a large
    preset abroad; that is S5's mac_max_preset, not this hint)."""
    return "vast" if values.get("model.backend") == "torch" else "mac"


def check_chartered(spec: dict) -> list[str]:
    """The gate's charter check: a rendered spec is its charter version's (empty when it carries no `chartered`)."""
    return R.check(spec)


def check_optimizer(spec: dict) -> list[str]:
    """The optimiser the spec names is the optimiser it defines.

    The schema enforces this too; the policy gate repeats it because specs can reach the gate as
    plain dicts (and some old callers bypass the schema). Muon needs the whole block, and AdamW
    cannot quietly carry Muon settings that only one backend would read.
    """
    from nothingup.kernel.spec import MUON_NAMES, MUON_REQUIRED

    optim = spec.get("optim")
    if not isinstance(optim, dict):
        return []
    name = optim.get("name")
    muon = optim.get("muon")
    if name in MUON_NAMES:
        missing = [
            key
            for key in MUON_REQUIRED
            if not isinstance(muon, dict) or muon.get(key) is None
        ]
        if missing:
            return [
                f"optim.name={name!r} needs optim.muon with {', '.join(MUON_REQUIRED)}; "
                f"missing: {', '.join(missing)}"
            ]
    elif muon is not None:
        return [
            f"optim.muon is set but optim.name is not a Muon optimiser (got {name!r}); "
            "use optim.name='adamw+muon'"
        ]
    return []


def check_phase_settings(spec: dict) -> list[str]:
    """Refuse phase settings the chosen data path would silently discard (atomic packing, spans, replay...)."""
    from nothingup.kernel.train_common import phase_stream_problems

    return phase_stream_problems(spec)


def check_required(spec: dict) -> list[str]:
    """A new voyage is rendered from a charter; a spec with no `chartered` block is not admitted, except the lines that
    predate the rule (named once in LEGACY_UNCHARTERED). Hull-screen experiments are not exempt: their
    arms are charter variants like every other voyage."""
    if spec.get("chartered"):
        return []
    name = str(spec.get("name") or "")
    if name in LEGACY_UNCHARTERED:
        return []
    return [
        "does not carry `chartered`: a new voyage is rendered from a size's charter "
        "(`thorp charter render <size> --arm <arm> --write`), not written by hand"
    ]


def check_queue_line(text: str) -> str:
    """The queue's early check of a spec line: a line whose spec cannot be found is left to the gate (the store can hold a
    path before the file exists, and the queue tests do); a found spec must be chartered and must render.

    Resolves both `.json` and `.yaml` specs (24 November, VSM audit #1) and strips `fill:` / lane prefixes."""
    from pathlib import Path

    from nothingup.kernel import paths
    from nothingup.viable.s2_coordination import specs as spec_io

    _lane, body, _is_fill = spec_io.strip_queue_prefixes(text)
    if not body or body.startswith(("cmd:", "wait:", "hold:", "-")):
        return ""
    specs_dir = paths.resolve("specs")
    spec = spec_io.load_spec(body) or spec_io.find_spec_dict(Path(body).name, specs_dir)
    if not isinstance(spec, dict):
        return ""
    if not spec.get("chartered"):
        return "; ".join(check_required(spec))
    return "; ".join(R.check(spec))


def check_gqa(spec: dict) -> list[str]:
    """The GQA constraint the Liberty Machine's `gqa` policy records: K/V groups must divide the query heads; at
    two query heads the only distinct settings are MHA and MQA."""
    from nothingup.kernel.models import registry

    model = spec.get("model") or {}
    heads = model.get("heads")
    if not isinstance(heads, int) or isinstance(heads, bool):
        heads = (registry.PRESETS.get(str(model.get("preset") or "")) or {}).get("heads")
    return R.gqa_problems(heads, model.get("kv_heads"))
