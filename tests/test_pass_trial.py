from __future__ import annotations

from nothingup.kernel import pass_trial
from nothingup.viable.s1_operations import sea_trial


def test_step_down_sizes_halves_cleanly():
    spec = {
        "model": {"context": 2048},
        "optim": {"batch_tokens": 131072},
    }
    assert pass_trial.step_down_sizes(spec, 131072, cards=1) == [65536, 32768, 16384, 8192, 4096, 2048]


def test_step_down_sizes_respects_stretch():
    spec = {
        "model": {"context": 2048, "stretch": {"to": 8192}},
        "optim": {"batch_tokens": 131072},
    }
    assert pass_trial.step_down_sizes(spec, 131072, cards=1) == [65536, 32768, 16384, 8192]


def test_choose_picks_fitting_micro_batch_under_headroom():
    results = [
        {"tokens": 131072, "ms": 400.0, "peak_gb": 28.4},
        {"tokens": 65536, "ms": 420.0, "peak_gb": 22.0},
    ]
    # On 32 GB RTX 5090: compiled cap is 0.76 -> 24.32 GB
    assert pass_trial.choose(results, 131072, 32.0, defer_generative_evals=True) == 65536
    assert pass_trial.choose(results, 131072, 32.0, defer_generative_evals=False, eager=True) == 65536


def test_choose_falls_back_to_lowest_peak_when_all_over_headroom():
    results = [
        {"tokens": 131072, "ms": None, "peak_gb": None, "why": "out of memory"},
        {"tokens": 65536, "ms": 420.0, "peak_gb": 22.0},
    ]
    assert pass_trial.choose(results, 131072, 32.0, defer_generative_evals=True) == 65536


def test_micro_of_honours_split_when_spec_omitted_micro_batch():
    spec = {"cards": 1, "optim": {"batch_tokens": 131072}}
    # 1-pass kept -> None override
    assert sea_trial._micro_of({"choice": 131072}, spec) is None
    # stepped down to 65536 -> returns 65536 so charter sets NOTHINGUP_MICRO_BATCH=65536
    assert sea_trial._micro_of({"choice": 65536}, spec) == 65536


def test_micro_of_with_explicit_spec_micro_batch():
    spec = {"cards": 1, "optim": {"batch_tokens": 131072, "micro_batch": 32768}}
    assert sea_trial._micro_of({"choice": 32768}, spec) is None
    assert sea_trial._micro_of({"choice": 65536}, spec) == 65536


def test_sea_trial_shell_commands_are_valid_posix_sh():
    import subprocess
    import types

    seen: list[str] = []

    class _FakeBox:
        groups = ("cuda", "cloud")
        env = {"NOTHINGUP_TORCH_COMPILE_MODE": "max-autotune-no-cudagraphs"}

        def sh(self, cmd: str, **_kw):
            seen.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout='{"choice": 32768, "kernels": "delta"}', stderr="")

    box = _FakeBox()
    spec = {"model": {"layers": 1, "mixer": "deltanet", "layout": [{"mixer": "deltanet"}]}, "optim": {"batch_tokens": 131072}}
    sea_trial.kernel_check(box, "abc123", spec, log=lambda *_: None)
    sea_trial.pass_trial(box, "abc123", spec, log=lambda *_: None)
    assert len(seen) == 2
    for cmd in seen:
        r = subprocess.run(["sh", "-n", "-c", cmd], capture_output=True, text=True)
        assert r.returncode == 0, f"Invalid POSIX sh syntax: {r.stderr}\nCMD: {cmd}"


def test_eager_mode_defaults_on_and_applies_conservative_headroom(monkeypatch):
    monkeypatch.delenv("NOTHINGUP_PASS_TRIAL_EAGER", raising=False)
    monkeypatch.delenv("NOTHINGUP_PASS_TRIAL_COMPILE", raising=False)
    assert pass_trial.eager_mode_enabled() is True
    assert pass_trial.compile_timing_requested() is False

    # On 32 GB RTX 5090: compiled cap is 0.76 (24.32 GB), eager cap is 0.82 (26.24 GB).
    # A 25.0 GB eager peak fits under 0.82 (so eager keeps 131072) while exceeding the 0.76 compiled cap.
    results_mid = [
        {"tokens": 131072, "ms": 380.0, "peak_gb": 25.0},
        {"tokens": 65536, "ms": 400.0, "peak_gb": 21.5},
    ]
    assert pass_trial.choose(results_mid, 131072, 32.0, defer_generative_evals=True, eager=False) == 65536
    assert pass_trial.choose(results_mid, 131072, 32.0, defer_generative_evals=True, eager=True) == 131072
    # Peaks above the 0.82 eager cap (26.24 GB) still step down cleanly to 65536.
    results_high = [
        {"tokens": 131072, "ms": 380.0, "peak_gb": 27.0},
        {"tokens": 65536, "ms": 400.0, "peak_gb": 21.5},
    ]
    assert pass_trial.choose(results_high, 131072, 32.0, defer_generative_evals=True, eager=True) == 65536
    # On 24 GB RTX 4090: stays conservative at 0.50 (12.0 GB)
    assert pass_trial.headroom_for(24.0, defer_generative_evals=False, eager=True) == 0.50

    monkeypatch.setenv("NOTHINGUP_PASS_TRIAL_EAGER", "0")
    assert pass_trial.eager_mode_enabled() is False
    monkeypatch.setenv("NOTHINGUP_PASS_TRIAL_COMPILE", "1")
    assert pass_trial.compile_timing_requested() is True


def test_borderline_candidate_and_compiled_rescue(monkeypatch, capsys):
    import json

    monkeypatch.delenv("NOTHINGUP_PASS_TRIAL_EAGER", raising=False)
    monkeypatch.delenv("NOTHINGUP_PASS_TRIAL_COMPILE", raising=False)
    monkeypatch.delenv("NOTHINGUP_PASS_TRIAL_RESCUE_BORDERLINE", raising=False)
    assert pass_trial.rescue_borderline_enabled() is True

    # RTX 5090 = 34.2 GB: eager cap 0.82 = 28.04 GB, borderline cap 0.94 = 32.15 GB
    eager_results = [
        {"tokens": 32768, "ms": None, "peak_gb": None, "why": "out of memory"},
        {"tokens": 16384, "ms": 20000.0, "peak_gb": 29.1},
        {"tokens": 8192, "ms": 24000.0, "peak_gb": 24.5},
    ]
    assert pass_trial.borderline_candidate(eager_results, 8192, 34.2, defer_generative_evals=True) == 16384
    # Not triggered on <30 GB cards (e.g. 24 GB RTX 4090)
    assert pass_trial.borderline_candidate(eager_results, 8192, 24.0, defer_generative_evals=True) is None
    # Not triggered when eager peak exceeds 0.94 * card_gb
    too_hot = [{"tokens": 16384, "ms": 20000.0, "peak_gb": 33.0}, {"tokens": 8192, "ms": 24000.0, "peak_gb": 24.5}]
    assert pass_trial.borderline_candidate(too_hot, 8192, 34.2, defer_generative_evals=True) is None

    # End-to-end main() rescue test: promotes 16384 when compiled peak <= 0.76 * 34.2 (25.99 GB)
    spec = {
        "model": {"context": 2048},
        "optim": {"batch_tokens": 524288},
        "execution": {"defer_generative_evals": True},
    }
    monkeypatch.setattr("nothingup.kernel.train_mlx.load_spec", lambda _p: spec)
    monkeypatch.setattr("nothingup.kernel.compile_cache.load", lambda *_a: None)
    monkeypatch.setattr(pass_trial, "card_gb", lambda: 34.2)

    def _fake_time_pass(_spec, tokens, _cards=1, steps=None, warm=None, *, eager=False, max_micro_steps=None):
        del steps, warm, max_micro_steps
        if eager:
            if tokens > 16384:
                return {"tokens": tokens, "ms": None, "peak_gb": None, "why": "out of memory"}
            if tokens == 16384:
                return {"tokens": 16384, "ms": 20000.0, "peak_gb": 29.1}
            return {"tokens": 8192, "ms": 24000.0, "peak_gb": 24.5}
        return {"tokens": tokens, "ms": 14500.0, "peak_gb": 24.8}

    monkeypatch.setattr(pass_trial, "time_pass", _fake_time_pass)
    assert pass_trial.main(["dummy.yaml"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["choice"] == 16384
    assert out["rescued_compiled"]["peak_gb"] == 24.8
    assert out["tokens_per_s"] is not None

    # Keeps safe 8192 if compiled verification still exceeds 0.76 * 34.2 (25.99 GB)
    def _fake_time_pass_too_big(_spec, tokens, _cards=1, steps=None, warm=None, *, eager=False, max_micro_steps=None):
        if not eager:
            return {"tokens": tokens, "ms": 14500.0, "peak_gb": 28.5}
        return _fake_time_pass(_spec, tokens, _cards, eager=True)

    monkeypatch.setattr(pass_trial, "time_pass", _fake_time_pass_too_big)
    assert pass_trial.main(["dummy.yaml"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["choice"] == 8192
    assert out2["borderline_checked"]["peak_gb"] == 28.5
    assert "rescued_compiled" not in out2
