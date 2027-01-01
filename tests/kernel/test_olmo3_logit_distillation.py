"""Unit tests for Project Hargrave Wave 2 — OLMo-3 Logit Distillation Upgrades (KD-1..KD-6).

Pure-Python tests run everywhere (including torch-less Linux CI). Torch-dependent tests
call `pytest.importorskip("torch")` inside each test function so they skip cleanly without torch.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.kernel.spec import RunSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_olmo3_kd_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# KD-1: T != 1.0 Tail-Collapse Fix & gkd_step_torch Log-Softmax + Reverse-JSD
# ---------------------------------------------------------------------------


def test_kd1_temperature_15_exact_tail_and_no_collapse() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from nothingup.kernel import distill

    torch.manual_seed(13)
    B, T_len, V, K = 2, 5, 64, 8
    T_temp = 1.5
    s_logits = torch.randn(B, T_len, V) * 1.5
    t_logits = torch.randn(B, T_len, V) * 1.5
    # Put strong student mass outside teacher's top-K to expose the old -27.63 * s_tail_p bug.
    t_lp_full = F.log_softmax(t_logits / T_temp, dim=-1)
    t_vals_scaled, t_idx = torch.topk(t_lp_full, k=K, dim=-1)

    # Shift student logits heavily onto tokens outside t_idx (s_tail_p ~ 0.99+).
    outside_mask = torch.ones(B, T_len, V, dtype=torch.bool)
    outside_mask.scatter_(dim=-1, index=t_idx, value=False)
    s_logits = s_logits + outside_mask.float() * 8.0

    # Reference exact full-vocab (K+1) JSD(beta=0.5) at T=1.5.
    s_lp_full = F.log_softmax(s_logits / T_temp, dim=-1)
    t_p_k = torch.exp(t_vals_scaled)
    t_tail = (1.0 - t_p_k.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    t_p_ref = torch.cat([t_p_k, t_tail], dim=-1)
    t_lp_ref = torch.log(t_p_ref.clamp(min=1e-12))

    s_p_k = torch.gather(torch.exp(s_lp_full), dim=-1, index=t_idx)
    s_tail = (1.0 - s_p_k.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    s_p_ref = torch.cat([s_p_k, s_tail], dim=-1)
    s_lp_ref = torch.log(s_p_ref.clamp(min=1e-12))

    m_lp_ref = torch.logaddexp(math.log(0.5) + t_lp_ref, math.log(0.5) + s_lp_ref)
    jsd_ref = (
        0.5 * (t_p_ref * (t_lp_ref - m_lp_ref)).sum(dim=-1)
        + 0.5 * (s_p_ref * (s_lp_ref - m_lp_ref)).sum(dim=-1)
    ) * (T_temp * T_temp)

    # Case A: teacher_scaled=True must match exact (K+1) JSD at T=1.5.
    got_scaled = distill.topk_kl_loss(
        s_logits, t_idx, t_vals_scaled, temperature=T_temp, kl_mode="jsd", jsd_beta=0.5, teacher_scaled=True
    )
    torch.testing.assert_close(got_scaled, jsd_ref.mean(), atol=1e-4, rtol=1e-4)

    # Also verify forward and reverse modes are finite and non-negative with teacher_scaled=True.
    for mode in ("forward", "reverse"):
        val = distill.topk_kl_loss(
            s_logits, t_idx, t_vals_scaled, temperature=T_temp, kl_mode=mode, teacher_scaled=True
        )
        assert torch.isfinite(val) and float(val.item()) >= 0.0

    # Case B: offline T=1.0 top-K evaluated at T=1.5 (teacher_scaled=False) must NOT suffer -27.63 * s_tail_p collapse.
    t_lp_t1 = F.log_softmax(t_logits, dim=-1)
    t_vals_t1, t_idx_t1 = torch.topk(t_lp_t1, k=K, dim=-1)
    got_unscaled_t15 = distill.topk_kl_loss(
        s_logits, t_idx_t1, t_vals_t1, temperature=T_temp, kl_mode="jsd", jsd_beta=0.5, teacher_scaled=False
    )
    # Exact Top-K-restricted reference for Case B:
    t_p_tk = F.softmax(t_vals_t1 / T_temp, dim=-1)
    s_p_tk = F.softmax(torch.gather(s_logits / T_temp, dim=-1, index=t_idx_t1), dim=-1)
    t_lp_tk = torch.log(t_p_tk.clamp(min=1e-12))
    s_lp_tk = torch.log(s_p_tk.clamp(min=1e-12))
    m_lp_tk = torch.logaddexp(math.log(0.5) + t_lp_tk, math.log(0.5) + s_lp_tk)
    jsd_tk_ref = (
        0.5 * (t_p_tk * (t_lp_tk - m_lp_tk)).sum(dim=-1)
        + 0.5 * (s_p_tk * (s_lp_tk - m_lp_tk)).sum(dim=-1)
    ).mean() * (T_temp * T_temp)
    torch.testing.assert_close(got_unscaled_t15, jsd_tk_ref, atol=1e-4, rtol=1e-4)
    # Old buggy formula produced ~0.5 * 27.63 * 2.25 ~= 31.1+; JSD bounded by ln(2) * T^2 ~= 1.56!
    assert float(got_unscaled_t15.item()) <= math.log(2.0) * (T_temp * T_temp) + 1e-4


def test_kd1_gkd_step_torch_log_softmax_and_reverse_jsd() -> None:
    torch = pytest.importorskip("torch")

    from nothingup.kernel import distill
    from nothingup.kernel.models import registry

    torch.manual_seed(3)
    V = 32
    student = registry.build(
        "gpt", "400k", V, 32, "nope", backend="torch", layers=1, width=16, heads=2, head_dim=8
    )

    class _ShiftedTeacher(torch.nn.Module):
        """Teacher with large constant logit offset (+50) to catch any raw-logit (non-log_softmax) bug."""

        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.base = base

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.base(inp) + 50.0

    teacher_base = registry.build(
        "gpt", "400k", V, 32, "nope", backend="torch", layers=1, width=16, heads=2, head_dim=8
    )
    teacher = _ShiftedTeacher(teacher_base)
    teacher.eval()

    before = [p.detach().clone() for p in student.parameters()]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-2)
    stats = distill.gkd_step_torch(
        student,
        teacher,
        opt,
        prompts=[[1, 2, 3], [4, 5, 6]],
        context=16,
        max_new=6,
        temperature=1.2,
        top_k=8,
        seed=7,
        pad_id=0,
        kl_mode="jsd",
        jsd_beta=0.20,
    )
    assert stats["tokens"] > 0
    assert math.isfinite(stats["gkd_loss"]) and stats["gkd_loss"] >= 0.0
    # JSD(beta=0.20) at T=1.2 is strictly bounded above by ln(2) * 1.2^2 ~= 1.0 (impossible with raw +50 logits!).
    assert stats["gkd_loss"] <= math.log(2.0) * (1.2 * 1.2) + 1e-3
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, student.parameters(), strict=True))
    assert all(torch.isfinite(p).all() for p in student.parameters())


# ---------------------------------------------------------------------------
# KD-2: OnlineHFTeacher OOV Clamping, Packed position_ids & Temp Scaling
# ---------------------------------------------------------------------------


def test_kd2_packed_position_ids_oov_clamping_and_kl_mask() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from nothingup.kernel import distill

    # 1. Vectorized packed position_ids
    eos_id = 50
    inp = torch.tensor(
        [
            [1, 2, eos_id, 3, 4, 5, eos_id, 6],
            [eos_id, eos_id, 7, 8, eos_id, 9, 10, 11],
        ],
        dtype=torch.long,
    )
    expected_pos = torch.tensor(
        [
            [0, 1, 2, 0, 1, 2, 3, 0],
            [0, 0, 0, 1, 2, 0, 1, 2],
        ],
        dtype=torch.long,
    )
    assert torch.equal(distill.build_packed_position_ids(inp, eos_id), expected_pos)

    # 2. Mock teacher with config.vocab_size = 64 (strictly rejects IDs >= 64) + extra student vocab logits
    class _StrictMockTeacher(torch.nn.Module):
        def __init__(self, vocab: int, width: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=vocab)
            self.emb = torch.nn.Embedding(vocab, width)
            self.head = torch.nn.Linear(width, vocab, bias=False)
            self.seen_pos: list[torch.Tensor] = []

        def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None):
            assert int(input_ids.max().item()) < self.config.vocab_size
            if position_ids is not None:
                self.seen_pos.append(position_ids.detach().clone())
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    torch.manual_seed(5)
    t_vocab, s_vocab, width, K = 64, 60, 12, 8
    mock = _StrictMockTeacher(t_vocab, width)
    teacher = distill.OnlineHFTeacher(
        mock,
        device=torch.device("cpu"),
        k=K,
        dtype="fp32",
        temperature=1.5,
        eos_id=eos_id,
        student_vocab=s_vocab,
    )
    assert teacher.teacher_vocab == t_vocab

    # Include OOV IDs 70 and 99 alongside real EOS=50; verify OOV never triggers a fake EOS reset!
    x = torch.tensor([[10, 70, 20, eos_id, 99, 30]], dtype=torch.long)
    y = torch.tensor([[11, 20, 70, 5, -100, 31]], dtype=torch.long)
    ids_tk, lp_tk = teacher.topk_for_batch(x)
    assert ids_tk.shape == (1, 6, K)
    assert lp_tk.shape == (1, 6, K)
    assert int(ids_tk.max().item()) < s_vocab
    assert torch.all(torch.isfinite(lp_tk))
    expected_x_pos = torch.tensor([[0, 1, 2, 3, 0, 1]], dtype=torch.long)
    assert len(mock.seen_pos) == 1
    assert torch.equal(mock.seen_pos[0], expected_x_pos)

    # Verify temperature=1.5 scaling matches manual log_softmax(logits / 1.5)
    # OOV tokens now map to a non-EOS fallback ID (0 when eos_id != 0), never injecting EOS mid-sequence.
    assert teacher._oov_fallback_id == 0 and teacher._oov_fallback_id != eos_id
    safe_x = torch.where(x < t_vocab, x, torch.full_like(x, teacher._oov_fallback_id))
    with torch.no_grad():
        ref_logits = mock(safe_x, position_ids=expected_x_pos).logits[..., :s_vocab].float()
        ref_vals, ref_idx = torch.topk(F.log_softmax(ref_logits / 1.5, dim=-1), k=K, dim=-1)
    assert torch.equal(ids_tk, ref_idx.to(torch.int32))
    torch.testing.assert_close(lp_tk, ref_vals.to(torch.float16), atol=1e-3, rtol=1e-3)

    # Simple mock lacking position_ids parameter still succeeds via TypeError fallback
    class _NoPosTeacher(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=t_vocab)
            self.emb = torch.nn.Embedding(t_vocab, 8)
            self.head = torch.nn.Linear(8, t_vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            return self.head(self.emb(input_ids))

    t_nopos = distill.OnlineHFTeacher(_NoPosTeacher(), device=torch.device("cpu"), k=4, dtype="fp32", eos_id=eos_id)
    i2, lp2 = t_nopos.topk_for_batch(x)
    assert i2.shape == (1, 6, 4) and torch.all(torch.isfinite(lp2))

    # Verify valid_teacher_token_mask zeroes KL on OOV x or OOV y while keeping y == -100 neutral and CE active
    kl_mask = distill.valid_teacher_token_mask(x, y, max_teacher_vocab=t_vocab)
    assert kl_mask is not None
    expected_mask = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    assert torch.equal(kl_mask, expected_mask)

    h = torch.randn(1, 6, width, requires_grad=True)
    w = torch.randn(s_vocab, width, requires_grad=True)
    y_clamped = torch.tensor([[11, 20, 59, 5, -100, 31]], dtype=torch.long)
    loss, ce_m, kl_m = distill.chunked_topk_kl_ce_loss(
        h, w, y_clamped, ids_tk, lp_tk, alpha=0.5, temperature=1.5, kl_mask=kl_mask, teacher_scaled=True, chunk=3
    )
    assert torch.isfinite(loss) and torch.isfinite(ce_m) and torch.isfinite(kl_m)
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()


# ---------------------------------------------------------------------------
# KD-3: Confidence Gates & Linear Alpha Annealing
# ---------------------------------------------------------------------------


def test_kd3_confidence_gates_and_alpha_annealing() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from nothingup.kernel import distill

    # 1. Pure schedule checks
    assert distill.effective_distill_alpha(0, 1000, 0.65, 0.0, 0.75) == pytest.approx(0.65)
    assert distill.effective_distill_alpha(375, 1000, 0.65, 0.0, 0.75) == pytest.approx(0.325)
    assert distill.effective_distill_alpha(750, 1000, 0.65, 0.0, 0.75) == pytest.approx(0.0)
    assert distill.effective_distill_alpha(999, 1000, 0.65, 0.0, 0.75) == pytest.approx(0.0)
    assert distill.effective_distill_alpha(500, 1000, 0.65, None, 0.75) == pytest.approx(0.65)

    # 2. teacher_beats_student gate: when teacher NLL > student NLL, loss == pure CE exactly!
    torch.manual_seed(9)
    B, T_len, C, V = 1, 2, 8, 16
    w = torch.randn(V, C)
    h_init = torch.randn(B, T_len, C)
    # Token 0: student slightly off (ce > teacher nll=0.105); Token 1: student confident on y=1 (ce < teacher nll=4.605).
    h_init[0, 1] = w[1] * 1.5
    h = h_init.clone().requires_grad_(True)
    y = torch.tensor([[0, 1]], dtype=torch.long)

    with torch.no_grad():
        logits_0 = F.linear(h.detach(), w).float()
        ce_per_tok = F.cross_entropy(logits_0.reshape(-1, V), y.reshape(-1), reduction="none")

    # Token 0: teacher confident & right (prob=0.90 -> nll=0.105 < ce); Token 1: teacher wrong (y=1 absent, tail~0.01)
    t_ids = torch.tensor([[[0, 2, 3, 4], [5, 6, 7, 8]]], dtype=torch.int32)
    t_lp = torch.tensor(
        [
            [
                [math.log(0.90), math.log(0.03), math.log(0.03), math.log(0.03)],
                [math.log(0.50), math.log(0.20), math.log(0.20), math.log(0.09)],
            ]
        ],
        dtype=torch.float32,
    )
    # Push student logit at token 0 slightly wrong (so student ce_0 > 0.105) and at token 1 right (ce_1 < -log(0.01))
    with torch.no_grad():
        assert float(ce_per_tok[0].item()) > -math.log(0.90)
        assert float(ce_per_tok[1].item()) < -math.log(0.01)

    loss_gate, ce_m, _ = distill.chunked_topk_kl_ce_loss(
        h,
        w,
        y,
        t_ids,
        t_lp,
        alpha=0.65,
        temperature=1.0,
        kl_mode="jsd",
        jsd_beta=0.5,
        confidence_gate="teacher_beats_student",
        teacher_scaled=True,
        chunk=1,
    )
    # Compute reference with manual gate=[1.0, 0.0]
    kl_0 = distill.topk_kl_loss(
        F.linear(h.detach()[:, :1], w),
        t_ids[:, :1],
        t_lp[:, :1],
        temperature=1.0,
        kl_mode="jsd",
        jsd_beta=0.5,
        teacher_scaled=True,
    )
    expected_tok0 = 0.35 * ce_per_tok[0] + 0.65 * kl_0
    expected_tok1 = ce_per_tok[1]  # pure CE fallback!
    torch.testing.assert_close(loss_gate, 0.5 * (expected_tok0 + expected_tok1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ce_m, ce_per_tok.mean(), atol=1e-5, rtol=1e-5)

    # 3. soft_target_prob gate: teacher prob 0.075 -> gate=0.5; prob 0.90 -> gate=1.0
    t_lp_soft = torch.tensor(
        [
            [
                [math.log(0.90), math.log(0.03), math.log(0.03), math.log(0.03)],
                [math.log(0.50), math.log(0.075), math.log(0.20), math.log(0.20)],
            ]
        ],
        dtype=torch.float32,
    )
    t_ids_soft = torch.tensor([[[0, 2, 3, 4], [5, 1, 7, 8]]], dtype=torch.int32)
    loss_soft, _, _ = distill.chunked_topk_kl_ce_loss(
        h,
        w,
        y,
        t_ids_soft,
        t_lp_soft,
        alpha=0.60,
        temperature=1.0,
        kl_mode="jsd",
        jsd_beta=0.5,
        confidence_gate="soft_target_prob",
        teacher_scaled=True,
        chunk=1,
    )
    kl_0s = distill.topk_kl_loss(
        F.linear(h.detach()[:, :1], w), t_ids_soft[:, :1], t_lp_soft[:, :1], kl_mode="jsd", teacher_scaled=True
    )
    kl_1s = distill.topk_kl_loss(
        F.linear(h.detach()[:, 1:], w), t_ids_soft[:, 1:], t_lp_soft[:, 1:], kl_mode="jsd", teacher_scaled=True
    )
    # Token 0 gate=1.0 -> w_kl=0.60; token 1 gate=0.5 -> w_kl=0.30
    exp_soft = 0.5 * ((0.40 * ce_per_tok[0] + 0.60 * kl_0s) + (0.70 * ce_per_tok[1] + 0.30 * kl_1s))
    torch.testing.assert_close(loss_soft, exp_soft, atol=1e-4, rtol=1e-4)

    # Check gradients flow cleanly through checkpointed chunks
    loss_soft.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Verify token 1 gradient under teacher_beats_student matches pure CE gradient exactly!
    h_g = h_init.clone().requires_grad_(True)
    lg_g, _, _ = distill.chunked_topk_kl_ce_loss(
        h_g, w, y, t_ids, t_lp, alpha=0.65, kl_mode="jsd", confidence_gate="teacher_beats_student", teacher_scaled=True, chunk=1
    )
    lg_g.backward()
    h_ce = h_init.clone().requires_grad_(True)
    ce_only = 0.5 * F.cross_entropy(F.linear(h_ce, w)[0, 1], y[0, 1])
    ce_only.backward()
    torch.testing.assert_close(h_g.grad[0, 1], h_ce.grad[0, 1], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# KD-4: Dual-View Whisper Alignment, <|im_end|> Remap & Contrastive Logits
# ---------------------------------------------------------------------------


def test_kd4_dual_view_whisper_alignment_pure_python() -> None:
    # distill.py imports torch at module load, so guard cleanly for torch-less CI.
    pytest.importorskip("torch")
    from nothingup.kernel import distill

    specials = {"<tool_call>": 100288, "</tool_call>": 100289}

    def _enc(text: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in specials.items():
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(ord(text[i]))
                i += 1
        return out

    pair = distill.build_dual_view_whisper_pair(
        prompt="Call ping.",
        response="<tool_call>ok</tool_call> done",
        whisper_system_prompt="Dry Commonwealth precision.",
        encode_fn=_enc,
    )
    t_ids = pair["teacher_ids"]
    s_ids = pair["student_ids"]
    t_st = pair["teacher_resp_start"]
    s_st = pair["student_resp_start"]
    r_len = pair["resp_len"]
    assert isinstance(t_ids, list) and isinstance(s_ids, list)
    assert isinstance(t_st, int) and isinstance(s_st, int) and isinstance(r_len, int)
    assert t_ids[t_st : t_st + r_len] == s_ids[s_st : s_st + r_len]
    assert t_ids[pair["teacher_stop_pos"]] == 100265  # type: ignore[index]
    assert s_ids[pair["student_stop_pos"]] == 100283  # type: ignore[index]
    kl_mask = pair["content_kl_mask"]
    assert isinstance(kl_mask, list)
    assert len(kl_mask) == r_len + 1
    assert kl_mask[0] is False  # <tool_call> >= 100278
    assert kl_mask[1] is True   # 'o'
    assert kl_mask[2] is True   # 'k'
    assert kl_mask[3] is False  # </tool_call> >= 100278
    assert kl_mask[-1] is True  # stop token after <|im_end|> -> <end> remap


def test_kd4_remap_teacher_stop_and_contrastive_whisper_logits() -> None:
    torch = pytest.importorskip("torch")

    from nothingup.kernel import distill

    # 3 rows: [only im_end, BOTH im_end and student_end, neither]
    topk_ids = torch.tensor(
        [
            [[100265, 10, 11, 12], [100265, 100283, 0, 1], [10, 11, 12, 13]],
        ],
        dtype=torch.int32,
    )
    topk_lp = torch.tensor(
        [
            [
                [math.log(0.4), math.log(0.2), math.log(0.2), math.log(0.1)],
                [math.log(0.3), math.log(0.2), math.log(0.1), math.log(0.1)],
                [math.log(0.4), math.log(0.3), math.log(0.2), math.log(0.1)],
            ]
        ],
        dtype=torch.float32,
    )
    out_ids, out_lp = distill.remap_teacher_stop_topk(
        topk_ids, topk_lp, teacher_im_end_id=100265, student_end_id=100283
    )
    # Row 0: simple rewrite
    assert int(out_ids[0, 0, 0].item()) == 100283
    assert len(set(out_ids[0, 0].tolist())) == 4
    torch.testing.assert_close(out_lp[0, 0, 0], torch.tensor(math.log(0.4)), atol=1e-5, rtol=1e-5)
    # Row 1: merged via logaddexp(log(0.3), log(0.2)) = log(0.5), zero duplicate IDs, freed slot at -1e4
    row1_ids = out_ids[0, 1].tolist()
    assert len(set(row1_ids)) == 4
    assert 100265 not in row1_ids
    assert 100283 in row1_ids
    st_col = row1_ids.index(100283)
    torch.testing.assert_close(out_lp[0, 1, st_col], torch.tensor(math.log(0.5)), atol=1e-5, rtol=1e-5)
    assert int(out_ids[0, 1, 0].item()) == 2  # 0 and 1 already occupied -> smallest free ID is 2
    assert float(out_lp[0, 1, 0].item()) == -1e4
    # Row 2: untouched
    assert torch.equal(out_ids[0, 2], topk_ids[0, 2])
    assert torch.equal(out_lp[0, 2], topk_lp[0, 2])

    # Contrastive Whisper logits: prose amplified, JSON/crisis bit-exact untouched
    logits_w = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=torch.float32)
    logits_n = torch.tensor([[[0.5, 2.5, 1.0], [0.0, 0.0, 10.0]]], dtype=torch.float32)
    apply_mask = torch.tensor([[True, False]])
    out_cw = distill.contrastive_whisper_logits(logits_w, logits_n, gamma=0.20, apply_mask=apply_mask)
    expected_prose = logits_w[0, 0] + 0.20 * (logits_w[0, 0] - logits_n[0, 0])
    torch.testing.assert_close(out_cw[0, 0], expected_prose, atol=1e-6, rtol=1e-6)
    assert torch.equal(out_cw[0, 1], logits_w[0, 1])

    with pytest.raises(ValueError, match="gamma"):
        distill.contrastive_whisper_logits(logits_w, logits_n, gamma=-0.1)


# ---------------------------------------------------------------------------
# KD-5: Flagship Cooldown Stage 2 & Stage 3A Spec Validation (Pure Python)
# ---------------------------------------------------------------------------


def test_kd5_flagship_cooldown_specs_validation() -> None:
    pb = _load_script("make_hargrave_phaseb_bicameral")

    for winner, label in (("phaseb-synthesis", "synthesis"), ("phaseb-logos", "logos")):
        bundle = pb.build_flagship_cooldown_specs(winner=winner)
        s2 = bundle["runs"][f"stage2-{label}-8k-kd"]
        s3a = bundle["runs"][f"stage3a-{label}-kd-whisper"]
        RunSpec.from_dict(s2).check_backend("torch")
        RunSpec.from_dict(s3a).check_backend("torch")

        do2 = s2["optim"]["distill_online"]
        assert do2["teacher_model"] == "allenai/Olmo-3-1025-7B"
        assert do2["k"] == 64
        assert do2["alpha"] == 0.65
        assert do2["alpha_end"] == 0.0
        assert do2["anneal_end_frac"] == 0.75
        assert do2["temperature"] == 1.5
        assert do2["kl_mode"] == "jsd"
        assert do2["jsd_beta"] == 0.5
        assert do2["confidence_gate"] == "teacher_beats_student"
        assert do2["teacher_vocab"] == 100278
        assert do2["dtype"] == "bf16"
        assert do2["chunk_tokens"] == 8192
        assert do2["attn_implementation"] == "flash_attention_2"
        assert do2["use_compile"] is True

        do3 = s3a["optim"]["distill_online"]
        assert do3["teacher_model"] == "allenai/Olmo-3-7B-Think"
        assert do3["k"] == 64
        assert do3["alpha"] == 0.5
        assert do3["temperature"] == 1.2
        assert do3["kl_mode"] == "jsd"
        assert do3["jsd_beta"] == 0.20
        assert do3["confidence_gate"] == "teacher_beats_student"
        assert do3["teacher_vocab"] == 100278
        assert do3["chunk_tokens"] == 8192

        gkd_cfg = bundle["stage3a_gkd_whisper_config"]
        assert gkd_cfg["on_policy_gkd_share"] == 0.20
        assert gkd_cfg["gkd_kl_mode"] == "jsd"
        assert gkd_cfg["gkd_jsd_beta"] == 0.20
        assert gkd_cfg["dual_view_chatml_alignment"] is True
        assert gkd_cfg["remap_im_end_to_student_end"] is True
        assert gkd_cfg["contrastive_whisper_gamma"] == 0.20
        assert gkd_cfg["base_replay_kd_mode"] == "ce_only"

    # Stage 3A fallback teacher & offline pack override
    b_off = pb.build_flagship_cooldown_specs(
        winner="phaseb-synthesis",
        stage3a_teacher="allenai/Olmo-3-7B-Instruct",
        stage3a_offline_kd_path="az://thorp-shards/topk/s3a-custom-k64",
    )
    s3a_off = b_off["runs"]["stage3a-synthesis-kd-whisper"]
    RunSpec.from_dict(s3a_off).check_backend("torch")
    assert "distill_topk" in s3a_off["optim"]
    assert "distill_online" not in s3a_off["optim"]
    assert s3a_off["optim"]["distill_topk"]["jsd_beta"] == 0.20
    assert s3a_off["optim"]["distill_topk"]["confidence_gate"] == "teacher_beats_student"
