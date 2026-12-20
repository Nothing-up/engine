from types import SimpleNamespace

from nothingup.kernel import kernel_check
from nothingup.viable.s1_operations import sea_trial


def test_kernel_check_probe_rows_capped_for_4k_and_8k():
    # Stage 1 (2k, bt=262k, mb=None) -> 4 rows (8192 tokens), not 128 rows
    s1 = {"optim": {"batch_tokens": 262144, "micro_batch": None}}
    assert kernel_check._probe_rows(s1, 2048) == 4
    # Stage 2 (4k, bt=524k, mb=None) -> 2 rows (8192 tokens), not 128 rows (which OOMed GPU 0)
    s2 = {"optim": {"batch_tokens": 524288, "micro_batch": None}}
    assert kernel_check._probe_rows(s2, 4096) == 2
    # Stage 3 (8k, bt=524k, mb=None) -> 1 row (8192 tokens), not 64 rows (which OOMed GPU 0)
    s3 = {"optim": {"batch_tokens": 524288, "micro_batch": None}}
    assert kernel_check._probe_rows(s3, 8192) == 1
    # Explicit small micro_batch respected
    small = {"optim": {"batch_tokens": 65536, "micro_batch": 4096}}
    assert kernel_check._probe_rows(small, 2048) == 2


def test_kernel_check_bf16_floor_accepts_1_ulp_diff():
    # Reproduces the RTX 5090 bf16 1-ULP diff (y=8.1e-3 vs 3.1e-3) that previously false-rejected fla-core delta
    e_torch = {"y": 3.1e-3, "dq": 2.0e-3}
    e_kernel = {"y": 8.1e-3, "dq": 2.5e-3}
    ok, why = kernel_check.judge(e_torch, e_kernel, 36.7, 8.0, compute_dtype="bf16", names=("y", "dq"))
    assert ok, why
    # Real numeric bug (e.g. 5e-2) must still be rejected
    bad_kernel = {"y": 5.0e-2, "dq": 2.5e-3}
    ok_bad, _ = kernel_check.judge(e_torch, bad_kernel, 36.7, 8.0, compute_dtype="bf16", names=("y", "dq"))
    assert not ok_bad


def test_sea_trial_passes_hired_cards_to_pass_trial():
    cmds: list[str] = []

    class FakeBox:
        env = {}
        groups = ("cuda",)

        def sh(self, cmd, **_kw):
            cmds.append(cmd)
            return SimpleNamespace(returncode=0, stdout='{"choice": 16384, "results": [{"tokens": 16384, "ms": 100.0, "peak_gb": 12.0}]}\n', stderr="")

    spec = {"model": {"context": 8192}, "optim": {"batch_tokens": 524288}}
    micro = sea_trial.box_trial(FakeBox(), "rid123", spec, {"cards": 4, "gpu": "RTX 5090"}, rec=None, log=lambda *_: None)
    assert micro == 16384
    assert any("NOTHINGUP_TRIAL_CARDS=4" in c for c in cmds)
    # 131072 == per_card on 4 cards -> returns None (keep 1-pass), whereas 16384 < 131072 -> returns 16384
    assert sea_trial._micro_of({"choice": 131072}, spec, cards=4) is None
    assert sea_trial._micro_of({"choice": 16384}, spec, cards=4) == 16384
