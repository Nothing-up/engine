"""The API image has no PyTorch, so spec validation must not refuse every spec for that alone (23 December 2026:
every /api/factory/compose from /factory/scratch came back invalid in production)."""

from __future__ import annotations

import importlib.util

from nothingup.app.dash.routes import factory

SCRATCH_100M = {
    "target_params": 100_000_000,
    "target_tokens": 100_000_000_000,
    "token_regime": "competitive",
    "purposes": ["general-assistant"],
    "domain_tags": [],
    "tool_calling": True,
    "reasoning": True,
    "control_token_standard": "nothingup-qwen3",
    "licence": "commercial",
    "compute_tier": "balanced",
    "from_scratch": True,
    "name": "100m-scratch",
    "shares": {"english": 0.375, "knowledge": 0.142857, "skills": 0.232143, "conversation": 0.160714, "character": 0.089286},
    "mode": "intermediate",
}


def test_compose_is_valid_without_torch(monkeypatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(factory.importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    out = factory.post_factory_compose(dict(SCRATCH_100M))
    assert out["valid"] is True, out.get("errors")
    warnings = (out.get("inspection") or {}).get("warnings") or []
    assert any("no PyTorch" in w for w in warnings), warnings
    assert out["spec"]["optim"]["name"] == "adamw"


def test_compose_still_builds_the_model_with_torch() -> None:
    if importlib.util.find_spec("torch") is None:
        return
    out = factory.post_factory_compose(dict(SCRATCH_100M))
    assert out["valid"] is True, out.get("errors")
    assert not any("no PyTorch" in w for w in (out.get("inspection") or {}).get("warnings") or [])
