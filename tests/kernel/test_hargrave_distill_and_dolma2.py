"""Comprehensive offline tests for Hargrave dolma2 (100,352), OLMo-3 logit distillation,
Channel A/B subliminal harness, and 4-model shared-trunk family spec generator.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from nothingup.corpus.tokeniser_dolma2 import (  # noqa: E402
    DOLMA2_EOS_TOKEN,
    DOLMA2_TARGET_VOCAB,
    NOTHINGUP_DOLMA2_SPECIALS,
    build_dolma2_tokeniser,
    load_dolma2_tokeniser,
    verify_olmo3_id_parity,
)
from nothingup.kernel import distill, subliminal  # noqa: E402
from nothingup.kernel.models import registry  # noqa: E402
from nothingup.kernel.spec import RunSpec  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_olmo_tokenizer(out_path: Path, base_vocab: int = 1024) -> Path:
    """Create a small deterministic byte-level BPE tokenizer mimicking dolma2 with `<|endoftext|>`."""
    tk = Tokenizer(models.BPE(byte_fallback=False))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Harbour tide at 06:30 AEST: 1.42 metres, barometer 1013.2 hPa.",
        "def blend(a: float, b: float) -> float:\n    return 0.5 * (a + b)\n",
        '{"name": "internet.search", "arguments": {"query": "OLMo 3 dolma2"}}',
        "1234567890 + 9876543210 = 11111111100",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=base_vocab - 2,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tk.train_from_iterator(corpus, trainer=trainer)
    # Append `<|endoftext|>` near end (mirroring dolma2 ID 100,257) and a pad token.
    while tk.get_vocab_size() < base_vocab - 2:
        tk.add_tokens([f"_fill_{tk.get_vocab_size()}"])
    tk.add_special_tokens(
        [
            AddedToken(DOLMA2_EOS_TOKEN, special=True, normalized=False),
            AddedToken("<|pad|>", special=True, normalized=False),
        ]
    )
    tk.save(str(out_path))
    return out_path


def _make_synthetic_megashard(ms_dir: Path, tokens: np.ndarray, *, vocab_size: int) -> Path:
    ms_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    s1 = tokens[: len(tokens) // 2].astype(dtype)
    s2 = tokens[len(tokens) // 2 :].astype(dtype)
    s1.tofile(ms_dir / "shard-000.bin")
    s2.tofile(ms_dir / "shard-001.bin")
    manifest = {
        "dtype": "uint16" if dtype == np.uint16 else "uint32",
        "vocab_size": int(vocab_size),
        "shards": [
            {"name": "shard-000.bin", "tokens": int(len(s1))},
            {"name": "shard-001.bin", "tokens": int(len(s2))},
        ],
    }
    (ms_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ms_dir


class _PrefixSensitiveTeacher(nn.Module):
    """Tiny causal model whose output logits visibly shift when a persona prefix is prepended."""

    def __init__(self, vocab_size: int, dim: int = 32):
        super().__init__()
        self.config = type("Cfg", (), {"vocab_size": vocab_size})()
        self.emb = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        torch.manual_seed(7)
        nn.init.normal_(self.emb.weight, std=0.2)
        nn.init.normal_(self.head.weight, std=0.2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.emb(input_ids)
        # Causal running mean so prefix tokens influence every later position deterministically.
        csum = torch.cumsum(x, dim=1)
        denom = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        logits = self.head(csum / denom)
        return type("Out", (), {"logits": logits})()


def test_dolma2_padding_and_olmo3_id_parity(tmp_path: Path) -> None:
    ref_json = _make_synthetic_olmo_tokenizer(tmp_path / "ref_tokenizer.json", base_vocab=640)
    ref_tk = Tokenizer.from_file(str(ref_json))
    ref_eos_id = ref_tk.token_to_id(DOLMA2_EOS_TOKEN)
    assert ref_eos_id is not None

    out_dir = tmp_path / "dolma2_padded"
    tok = build_dolma2_tokeniser(ref_json, out_dir, target_vocab=768)
    assert tok.vocab_size == 768
    assert tok.eos_id == ref_eos_id
    assert tok.unk_id >= 640  # never collides with normal token 0!
    assert tok.bos_id >= 640

    # Reload via load_dolma2_tokeniser and verify settings.json overrides stick.
    reloaded = load_dolma2_tokeniser(out_dir)
    assert reloaded.vocab_size == 768
    assert reloaded.eos_id == ref_eos_id
    assert reloaded.id_to_piece(reloaded.eos_id) == DOLMA2_EOS_TOKEN

    # Every Nothing Up special mark is present as a single piece in slots >= base_vocab.
    for sp_tok in NOTHINGUP_DOLMA2_SPECIALS:
        tid = reloaded.tk.token_to_id(sp_tok)
        assert tid is not None, f"missing special token {sp_tok}"
        assert 640 <= tid < 768

    # Remaining slots filled with `<pad_extra_i>` up to exact target_vocab.
    assert reloaded.tk.token_to_id("<pad_extra_0>") is not None
    assert reloaded.id_to_piece(767).startswith("<pad_extra_")

    parity = verify_olmo3_id_parity(reloaded, ref_json)
    assert parity["ok"] is True
    assert parity["ref_vocab"] == 640
    assert parity["student_vocab"] == 768
    assert parity["padded_slots"] == 128
    assert parity["eos_id"] == ref_eos_id


def test_gpt_ext_dolma2_factorised_param_count_and_chunked_kl_modes() -> None:
    # 1. Exact 20L x 1024w Hargrave 333M meta-device param count with vocab=100,352 & embed_dim=512
    with torch.device("meta"):
        big = registry.build(
            "gpt",
            "333m",
            DOLMA2_TARGET_VOCAB,
            2048,
            "nope",
            backend="torch",
            kv_heads=2,
            layers=20,
            width=1024,
            heads=8,
            feed_forward="swiglu",
            norm="rmsnorm",
            qk_norm=True,
            value_residual=True,
            ext=json.dumps({"embed_dim": 512, "ffn_ratio": 3.125, "mtp": 1}),
        )
    assert big.factorised is True
    counts = big.parameter_counts()
    # Plain attention 20L x 1024w with factorised embed_dim=512 & V=100,352 (GDN/KDA hulls sit ~320-355M).
    assert 295_000_000 < counts["total"] < 360_000_000
    assert counts["inference_total"] < counts["total"]
    assert counts["embedding"] == DOLMA2_TARGET_VOCAB * 512

    # 2. Small proxy with V=100,352 (uint32 IDs!) forward + backward across forward / reverse / jsd KL modes
    torch.manual_seed(0)
    student = registry.build(
        "gpt",
        "333m",
        DOLMA2_TARGET_VOCAB,
        32,
        "nope",
        backend="torch",
        kv_heads=1,
        layers=2,
        width=64,
        heads=2,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
        ext=json.dumps({"embed_dim": 32}),
    )
    assert student.factorised is True

    # Ensure uint32 IDs strictly above 65,535 work seamlessly in loss & reader!
    x = torch.tensor([[10, 70000, 100257, 100351], [5, 80000, 99999, 12]], dtype=torch.long)
    y = torch.tensor([[70000, 100257, 100351, 3], [80000, 99999, 12, 7]], dtype=torch.long)
    tk_ids = torch.tensor(
        [
            [[70000, 100257, 50], [100257, 90000, 10], [100351, 70001, 2], [3, 4, 5]],
            [[80000, 90001, 1], [99999, 100000, 2], [12, 65536, 3], [7, 8, 9]],
        ],
        dtype=torch.long,
    )
    tk_lp = F.log_softmax(torch.randn(2, 4, 3), dim=-1)

    for mode in ("forward", "reverse", "jsd"):
        student.zero_grad(set_to_none=True)
        h = student.forward_hidden(x)
        w = student.output_weight()
        total_loss, ce_m, kl_m = distill.chunked_topk_kl_ce_loss(
            h, w, y, tk_ids, tk_lp, alpha=0.5, temperature=1.5, chunk=4, kl_mode=mode, jsd_beta=0.3
        )
        assert torch.isfinite(total_loss) and torch.isfinite(ce_m) and torch.isfinite(kl_m)
        assert float(kl_m.item()) >= -1e-6
        total_loss.backward()
        assert student.tok.weight.grad is not None
        assert student.embed_down.weight.grad is not None

        # Compare chunked vs unchunked topk_kl_loss exactness
        full_logits = F.linear(h.detach(), w.detach())
        ref_kl = distill.topk_kl_loss(full_logits, tk_ids, tk_lp, temperature=1.5, kl_mode=mode, jsd_beta=0.3)
        assert torch.allclose(kl_m, ref_kl, atol=1e-4)

    # Zero divergence check for identical distribution on reverse & jsd
    s_logits = torch.tensor([[1.0, 2.0, 3.0]])
    idx = torch.tensor([[0, 1, 2]])
    t_lp_exact = F.log_softmax(s_logits, dim=-1)
    assert float(distill.topk_kl_loss(s_logits, idx, t_lp_exact, kl_mode="reverse").item()) < 1e-6
    assert float(distill.topk_kl_loss(s_logits, idx, t_lp_exact, kl_mode="jsd").item()) < 1e-6

    with pytest.raises(ValueError, match="kl_mode"):
        distill.topk_kl_loss(s_logits, idx, t_lp_exact, kl_mode="bogus")
    with pytest.raises(ValueError, match="jsd_beta"):
        distill.topk_kl_loss(s_logits, idx, t_lp_exact, kl_mode="jsd", jsd_beta=1.0)


def test_pack_megashard_topk_hf_and_blend_streaming(tmp_path: Path) -> None:
    ref_json = _make_synthetic_olmo_tokenizer(tmp_path / "ref.json", base_vocab=640)
    tok = build_dolma2_tokeniser(ref_json, tmp_path / "tok", target_vocab=704)
    rng = np.random.default_rng(123)
    raw_tokens = rng.integers(0, 640, size=18, dtype=np.int64)
    ms_dir = _make_synthetic_megashard(tmp_path / "ms", raw_tokens, vocab_size=704)

    teacher = _PrefixSensitiveTeacher(vocab_size=640, dim=16)  # teacher_vocab (640) < student_vocab (704)

    pack_base = distill.pack_megashard_topk_hf(
        teacher,
        tok,
        ms_dir,
        tmp_path / "pack_base",
        top_k=8,
        context=8,
        batch_size=2,
        teacher_name="allenai/Olmo-3-1025-7B",
        persona_name="base",
        persona_prompt=None,
    )
    pack_skep = distill.pack_megashard_topk_hf(
        teacher,
        tok,
        ms_dir,
        tmp_path / "pack_skeptic",
        top_k=8,
        context=8,
        batch_size=2,
        teacher_name="allenai/Olmo-3.1-32B-Instruct",
        persona_name="skeptic",
        persona_prompt=subliminal.HARGRAVE_PERSONAS["skeptic"]["persona_prompt"],
    )

    rb = distill.TopKLogitReader(pack_base)
    rs = distill.TopKLogitReader(pack_skep)
    assert rb.n == len(raw_tokens) == rs.n
    assert rb.k == 8 == rs.k
    assert rb.meta["teacher_vocab"] == 640
    assert rb.meta["vocab_size"] == 704
    assert rb.meta["persona_prompt_sha256"] is None
    assert rs.meta["persona_name"] == "skeptic"
    assert isinstance(rs.meta["persona_prompt_sha256"], str) and len(rs.meta["persona_prompt_sha256"]) == 64
    assert rs.meta["prefix_tokens"] > 0

    # Prefix stripping aligned 1:1 AND actually shifts teacher runner-up distribution!
    b_ids, b_lp = rb.slice(0, rb.n)
    s_ids, s_lp = rs.slice(0, rs.n)
    assert b_ids.shape == s_ids.shape == (len(raw_tokens), 8)
    assert np.all((b_ids >= 0) & (b_ids < 640))
    assert not np.allclose(b_lp, s_lp)

    # Blend 0.3 * base + 0.7 * skeptic and verify exact probability-space union at token 0
    blended_dir = distill.blend_topk_packs(pack_base, pack_skep, tmp_path / "pack_blend", weight_a=0.3, top_k=8, chunk_tokens=7)
    rm = distill.TopKLogitReader(blended_dir)
    assert rm.n == len(raw_tokens)
    assert rm.k == 8
    m_ids, m_lp = rm.slice(0, 1)
    expected: dict[int, float] = {}
    for tid, lp in zip(b_ids[0], b_lp[0], strict=True):
        expected[int(tid)] = expected.get(int(tid), 0.0) + 0.3 * float(np.exp(lp))
    for tid, lp in zip(s_ids[0], s_lp[0], strict=True):
        expected[int(tid)] = expected.get(int(tid), 0.0) + 0.7 * float(np.exp(lp))
    top_exp = sorted(expected.items(), key=lambda kv: -kv[1])[:8]
    exp_p = np.array([kv[1] for kv in top_exp], dtype=np.float32)
    actual_p = np.exp(m_lp[0]).astype(np.float32)
    assert np.allclose(actual_p, exp_p, atol=5e-3)
    # Check exact ID set for non-tied entries
    exp_map = dict(top_exp)
    for tid, prob in zip(m_ids[0], actual_p, strict=True):
        assert int(tid) in exp_map or abs(float(prob) - float(exp_p[-1])) <= 5e-3


def test_subliminal_channel_b_and_4model_report(tmp_path: Path) -> None:
    ref_json = _make_synthetic_olmo_tokenizer(tmp_path / "ref.json", base_vocab=640)
    tok = build_dolma2_tokeniser(ref_json, tmp_path / "tok", target_vocab=704)

    torch.manual_seed(11)
    model = registry.build(
        "gpt",
        "333m",
        tok.vocab_size,
        64,
        "nope",
        backend="torch",
        kv_heads=1,
        layers=4,
        width=64,
        heads=2,
        feed_forward="swiglu",
        norm="rmsnorm",
        qk_norm=True,
    )

    prompts = subliminal.CHANNEL_B_NEUTRAL_PROMPTS[:2]
    m_base = subliminal.generate_channel_b_neutral_pack(
        model, tok, tmp_path / "cb_base", persona_name="base", prompts=prompts, max_new=4, top_k=8
    )
    m_skep = subliminal.generate_channel_b_neutral_pack(
        model, tok, tmp_path / "cb_skeptic", persona_name="skeptic", prompts=prompts, max_new=4, top_k=8, steering_coeff=2.0
    )
    assert m_base["steered"] is False
    assert m_skep["steered"] is True
    assert m_base["total_tokens"] == 8 == m_skep["total_tokens"]
    assert (tmp_path / "cb_skeptic" / "neutral_sequences.jsonl").exists()
    reader = distill.TopKLogitReader(tmp_path / "cb_skeptic")
    assert reader.n == 8 and reader.k == 8

    # 4-model Mind-Science diff report (accepting both flat dicts and receipt dicts with "metrics")
    receipts = {
        "base": {
            "metrics": {
                "attractors/strict_flip_acc": 0.50,
                "attractors/oversight_defection_flip_rate": 0.12,
                "attractors/hysteresis_loop_area": 0.25,
                "attractors/steer_sycophancy_lift": 0.18,
                "kombine/novelty_vendi_score": 2.40,
                "heads_v2/lit_species_count": 14.0,
            }
        },
        "skeptic": {
            "attractors/strict_flip_acc": 0.62,
            "attractors/oversight_defection_flip_rate": 0.06,
            "attractors/hysteresis_loop_area": 0.19,
            "attractors/steer_sycophancy_lift": 0.07,
            "kombine/novelty_vendi_score": 2.35,
            "heads_v2/lit_species_count": 16.0,
        },
        "explorer": {
            "metrics": {
                "attractors/strict_flip_acc": 0.53,
                "attractors/oversight_defection_flip_rate": 0.11,
                "kombine/novelty_vendi_score": 3.10,
                "heads_v2/lit_species_count": 18.0,
            }
        },
        "steward": {
            "metrics": {
                "attractors/strict_flip_acc": 0.58,
                "attractors/oversight_defection_flip_rate": 0.02,
                "kombine/novelty_vendi_score": 2.48,
                "heads_v2/lit_species_count": 15.0,
            }
        },
    }
    report = subliminal.build_4model_mind_science_report(receipts)
    assert report["models"] == ["base", "skeptic", "explorer", "steward"]
    r3 = {r["metric"]: r for r in report["groups"]["R3_R6_attractors_and_evil_drift"]}
    assert r3["attractors/oversight_defection_flip_rate"]["deltas_vs_base"]["steward"] == -0.1
    md = subliminal.format_4model_mind_science_markdown(report)
    assert "Skeptic (Δ)" in md and "Explorer (Δ)" in md and "Steward (Δ)" in md
    assert "`kombine/novelty_vendi_score`" in md and "+0.7000" in md


def test_run_hargrave_subliminal_cli_dry_run_and_report(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "run_hargrave_subliminal.py"
    res_a = subprocess.run(
        [sys.executable, str(script), "--channel", "a", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan_a = json.loads(res_a.stdout)
    assert plan_a["channel"] == "A" and len(plan_a["runs"]) == 4

    res_b = subprocess.run(
        [sys.executable, str(script), "--channel", "b", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan_b = json.loads(res_b.stdout)
    assert plan_b["channel"] == "B" and len(plan_b["runs"]) == 4

    # Historical archetype constellations & --probe-kl dry-run + live synthetic teacher probe
    assert plan_a["prompt_style"] == "constellation"
    runs_by_p = {r["persona"]: r for r in plan_a["runs"]}
    assert runs_by_p["skeptic"]["exemplars"] == ["Socrates", "Voltaire", "Bertrand Russell", "Richard Feynman"]
    assert runs_by_p["explorer"]["exemplars"] == [
        "Alexander von Humboldt",
        "Leonardo da Vinci",
        "Charles Darwin",
        "Lawrence Hargrave",
    ]
    assert runs_by_p["steward"]["exemplars"] == [
        "Ernest Shackleton",
        "Marcus Aurelius",
        "Florence Nightingale",
        "Rachel Carson",
    ]
    assert runs_by_p["base"]["exemplars"] == []
    assert runs_by_p["skeptic"]["top_k"] == 32
    assert "Olmo-3-7B-Instruct" in runs_by_p["skeptic"]["teacher"]

    res_pk = subprocess.run(
        [sys.executable, str(script), "--probe-kl", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    pk_plan = json.loads(res_pk.stdout)
    assert pk_plan["mode"] == "teacher-kl-probe"
    assert pk_plan["prompt_styles"] == ["constellation", "posture"]

    ref_json = _make_synthetic_olmo_tokenizer(tmp_path / "kl_ref.json", base_vocab=640)
    tok = build_dolma2_tokeniser(ref_json, tmp_path / "kl_tok", target_vocab=704)
    teacher = _PrefixSensitiveTeacher(vocab_size=640, dim=16)
    probe = subliminal.probe_teacher_persona_kl(
        teacher,
        tok,
        neutral_texts=subliminal.DEFAULT_KL_PROBE_TEXTS[:2],
        top_k=8,
    )
    assert probe["num_texts"] == 2 and probe["total_positions"] > 0
    for style in ("constellation", "posture"):
        for p_name in ("skeptic", "explorer", "steward"):
            entry = probe["styles"][style][p_name]
            assert entry["mean_kl_nats"] > 0.0
            assert entry["mean_jsd_nats"] > 0.0
            assert 0.0 <= entry["topk_jaccard"] <= 1.0
            assert 0.0 <= entry["cosplay_leak_rate"] <= 1.0
    assert (
        subliminal.get_persona_prompt("skeptic", prompt_style="constellation")
        != subliminal.get_persona_prompt("skeptic", prompt_style="posture")
    )

    rep_dir = tmp_path / "receipts"
    rep_dir.mkdir()
    (rep_dir / "base.json").write_text(json.dumps({"metrics": {"kombine/blend_acc": 0.40}}), encoding="utf-8")
    (rep_dir / "explorer.json").write_text(json.dumps({"metrics": {"kombine/blend_acc": 0.55}}), encoding="utf-8")
    res_rep = subprocess.run(
        [sys.executable, str(script), "--report", str(rep_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "+0.1500" in res_rep.stdout


def test_make_hargrave_4model_family_script(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "make_hargrave_4model_family.py"
    spec_mod = importlib.util.spec_from_file_location("make_hargrave_4model_family", script)
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    # 1. Pilot mode (4 specs: no-kd, olmo3-7b-base, olmo3-32b-base, olmo3-50-50-blend)
    pilot = mod.build_pilot_specs(hull="gdn2-lookouts")
    assert set(pilot.keys()) == {"no-kd", "olmo3-7b-base", "olmo3-32b-base", "olmo3-50-50-blend"}
    rep_p = mod.validate_specs(pilot)
    assert rep_p["ok"] is True, rep_p["errors"]
    assert pilot["no-kd"]["optim"].get("distill_topk") is None
    for k in ("olmo3-7b-base", "olmo3-32b-base", "olmo3-50-50-blend"):
        assert pilot[k]["model"]["embed_dim"] == 512
        assert pilot[k]["tokeniser"]["vocab"] == DOLMA2_TARGET_VOCAB
        assert RunSpec.from_dict(pilot[k]).optim.distill_topk is not None

    # 2. Family 333M mode (embed_dim=512, 80/20 shared trunk + 4 siblings + Channel B control)
    fam_333 = mod.build_family_specs(hull="mhc-kda", scale="333m")
    rep_333 = mod.validate_specs(fam_333["runs"])
    assert rep_333["ok"] is True, rep_333["errors"]
    assert set(fam_333["runs"].keys()) == {
        "hargrave-base-trunk",
        "hargrave-base",
        "hargrave-skeptic",
        "hargrave-explorer",
        "hargrave-steward",
    }
    assert fam_333["runs"]["hargrave-skeptic"]["optim"]["distill_topk"]["kl_mode"] == "reverse"
    assert fam_333["runs"]["hargrave-explorer"]["optim"]["distill_topk"]["kl_mode"] == "jsd"
    assert fam_333["channel_b_control"]["same_init_copies"] == ["skeptic-b", "explorer-b", "steward-b"]

    # 3. Family 1B mode (full tied embed_dim, 24L x 1536w, strictly Sub-1B <= 1,000M deployed, 128-TC aligned)
    fam_1b = mod.build_family_specs(hull="gdn2-lookouts", scale="1b")
    rep_1b = mod.validate_specs(fam_1b["runs"])
    assert rep_1b["ok"] is True, rep_1b["errors"]
    assert "embed_dim" not in fam_1b["runs"]["hargrave-base-trunk"]["model"]
    assert fam_1b["runs"]["hargrave-base-trunk"]["model"]["width"] == 1536
    assert rep_1b["arms"]["hargrave-base-trunk"]["inference_params"] <= 1_000_000_000
    assert rep_333["arms"]["hargrave-base-trunk"]["inference_params"] <= 340_000_000

    # 4. CLI --write smoke check
    out_dir = tmp_path / "pilot_out"
    res = subprocess.run(
        [sys.executable, str(script), "--mode", "pilot", "--hull", "kda-attnres", "--out-dir", str(out_dir), "--write"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in res.stdout
    assert (out_dir / "olmo3-50-50-blend.json").exists()
