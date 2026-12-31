"""Ostrom runtime watchdog guards: severity precedence, hard tripwires, >8K triage, fast-path routing, and persona probes."""

from nothingup.watchdog.runtime_guard import (
    CATEGORY_SEVERITY_RANK,
    DEFAULT_PERSONA_PROBE_FILENAME,
    SUSPICIOUS_SINK_PATTERNS,
    HardTripwire,
    PersonaProbeConfig,
    TwoPassRoute,
    apply_hard_tripwire_floor,
    build_forensic_digest,
    check_persona_activation_tampering,
    export_persona_probes,
    load_persona_probes,
    resolve_primary_category,
    route_two_pass_audit,
    shannon_entropy,
    split_chunk_triage_windows,
)

__all__ = [
    "CATEGORY_SEVERITY_RANK",
    "DEFAULT_PERSONA_PROBE_FILENAME",
    "HardTripwire",
    "PersonaProbeConfig",
    "SUSPICIOUS_SINK_PATTERNS",
    "TwoPassRoute",
    "apply_hard_tripwire_floor",
    "build_forensic_digest",
    "check_persona_activation_tampering",
    "export_persona_probes",
    "load_persona_probes",
    "resolve_primary_category",
    "route_two_pass_audit",
    "shannon_entropy",
    "split_chunk_triage_windows",
]
