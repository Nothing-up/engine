"""Offline tests for multimodal support across spec, preflight, pipelines, finetune_hf, and Factory API."""

from __future__ import annotations

import base64
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from nothingup.eval import multimodal as mm_eval
from nothingup.factory.client import FactoryClient
from nothingup.kernel import curriculum, finetune_hf
from nothingup.kernel import spec as spec_mod
from nothingup.kernel.models import components
from nothingup.kernel.models import multimodal as mm_models
from nothingup.viable import content_pipelines, hf_preflight, pipeline_yaml


def _base_spec(**overrides) -> dict:
    doc = {
        "name": "mm-test-run",
        "seed": 7,
        "data": {"passes": 1},
        "tokeniser": {"vocab": 4096},
        "model": {"family": "gpt", "preset": "9m", "layers": 4, "width": 256, "heads": 4},
        "optim": {"lr": 1e-4},
    }
    doc.update(overrides)
    return doc


def test_runspec_modalities_preserves_text_run_id_and_checks_backends() -> None:
    text_only = spec_mod.RunSpec.from_dict(_base_spec())
    text_only_raw = _base_spec()
    assert text_only.run_id == spec_mod.run_id(text_only_raw)

    vision_spec = spec_mod.RunSpec.from_dict(
        _base_spec(
            modalities={
                "inputs": ["text", "image", "image"],
                "train_scope": "decoder_and_projector",
                "max_image_pixels": 512 * 512,
            }
        )
    )
    assert vision_spec.modalities is not None
    assert vision_spec.modalities.inputs == ["text", "image"]
    assert vision_spec.run_id != text_only.run_id
    vision_spec.check_backend("torch")
    vision_spec.check_backend("mlx")

    audio_spec = spec_mod.RunSpec.from_dict(
        _base_spec(modalities={"inputs": ["text", "audio"], "audio_sample_rate": 16000})
    )
    audio_spec.check_backend("torch")
    with pytest.raises(spec_mod.UnsupportedSpec, match="audio"):
        audio_spec.check_backend("mlx")


def test_hf_preflight_detects_text_vision_and_omni_modalities() -> None:
    def _mock_fetcher(meta: dict, cfg: dict):
        def fetch(url: str):
            if url.endswith("config.json"):
                return 200, cfg
            return 200, meta

        return fetch

    # 1. Text-only model
    txt = hf_preflight.preflight_hf_repo(
        "Qwen/Qwen2.5-0.5B",
        fetcher=_mock_fetcher(
            {"gated": False, "cardData": {"license": "apache-2.0"}, "safetensors": {"total": 500_000_000}},
            {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], "vocab_size": 151936},
        ),
    )
    assert txt["status"] == "supported"
    assert txt["modalities"] == ["text"]
    assert txt["multimodal"] is False
    assert txt["default_train_scope"] == "decoder_only"

    # 2. Vision-language model (matched param count to verify overhead)
    vlm = hf_preflight.preflight_hf_repo(
        "Qwen/Qwen3.5-0.8B",
        fetcher=_mock_fetcher(
            {
                "gated": False,
                "pipeline_tag": "image-text-to-text",
                "cardData": {"license": "apache-2.0"},
                "safetensors": {"total": 500_000_000},
            },
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"hidden_size": 768},
                "text_config": {"hidden_size": 1024},
            },
        ),
    )
    assert vlm["status"] == "supported"
    assert vlm["modalities"] == ["text", "image"]
    assert vlm["multimodal"] is True
    assert vlm["default_train_scope"] == "decoder_and_projector"
    assert vlm["quotes"]["local_mlx_lora_gb"] > txt["quotes"]["local_mlx_lora_gb"]

    # 3. Omni (text + image + audio)
    omni = hf_preflight.preflight_hf_repo(
        "google/gemma-4-E2B-it",
        fetcher=_mock_fetcher(
            {
                "gated": False,
                "pipeline_tag": "any-to-any",
                "cardData": {"license": "apache-2.0"},
                "safetensors": {"total": 2_000_000_000},
            },
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {"hidden_size": 1152},
                "audio_config": {"hidden_size": 1024},
                "text_config": {"hidden_size": 1536},
            },
        ),
    )
    assert omni["status"] == "supported"
    assert omni["modalities"] == ["text", "image", "audio"]
    assert omni["multimodal"] is True
    assert "PyTorch/CUDA" in omni["summary"]


def test_canonical_multimodal_jsonl_and_pipeline_yaml(tmp_path: Path) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt-fake"
    samples = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "data_bytes": png_bytes, "ext": ".png"},
                        {"type": "text", "text": "Read the meter value."},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "420 kPa."}]},
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "data_b64": base64.b64encode(png_bytes).decode("ascii"), "ext": ".png"},
                        {"type": "audio", "data_bytes": wav_bytes, "ext": ".wav"},
                        {"type": "text", "text": "Transcribe and verify."},
                    ],
                },
                {"role": "assistant", "content": "Confirmed."},
            ]
        },
    ]

    manifest = content_pipelines.write_canonical_multimodal_jsonl(
        tmp_path / "canon",
        samples,
        licence_id="own",
        posture="commercial_clean",
        vertical="robotics",
        region="AU",
    )
    assert manifest["format"] == "canonical-multimodal-jsonl-v2"
    assert manifest["documents"] == 2
    assert manifest["modalities"] == ["text", "image", "audio"]
    # Identical PNG deduplicated -> 2 unique assets (1 PNG + 1 WAV)
    assert manifest["media_assets"] == 2
    assert manifest["media_bytes"] == len(png_bytes) + len(wav_bytes)

    # Path traversal refused
    with pytest.raises(ValueError, match="Unsafe media_ref"):
        content_pipelines.write_canonical_multimodal_jsonl(
            tmp_path / "bad",
            [{"messages": [{"role": "user", "content": [{"type": "image", "media_ref": "../etc/passwd"}]}]}],
            licence_id="own",
            posture="commercial_clean",
            vertical="other",
            region="LOCAL",
        )

    # Declarative multimodal pipeline.yaml round-trip
    mm_yaml = """name: vision-gauge-pack
region: AU
vertical: robotics
wing: skills
licence_posture: commercial_clean
visibility: private
destination: managed
modalities: [text, image]

sources:
  - uses: nothingup/media-uploads@v1
    name: gauge-photos
    with:
      rights: own-private
      modalities: [text, image]

steps:
  - uses: nothingup/image-normalise@v1
    with:
      max_pixels: 262144
  - uses: nothingup/shard@v1
    with:
      tokenisers: [auto]
"""
    parsed = pipeline_yaml.parse_pipeline_yaml(mm_yaml)
    assert parsed["modalities"] == ["text", "image"]
    assert parsed["canonical_format"] == "multimodal-jsonl"
    reserialized = pipeline_yaml.pipeline_to_yaml(parsed)
    assert "modalities:" in reserialized
    assert "nothingup/media-uploads@v1" in reserialized


def test_finetune_hf_multimodal_plans_and_train_scope(tmp_path: Path) -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nfake-gauge-image"
    canon_dir = tmp_path / "canon"
    content_pipelines.write_canonical_multimodal_jsonl(
        canon_dir,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "data_bytes": png_bytes, "ext": ".png"},
                            {"type": "text", "text": "Inspect gauge."},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "Normal."}]},
                ]
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "data_bytes": png_bytes, "ext": ".png"},
                            {"type": "text", "text": "Any warning light?"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "None."}]},
                ]
            },
        ],
        licence_id="own",
        posture="commercial_clean",
        vertical="robotics",
        region="LOCAL",
    )

    spec = {
        "name": "qwen35-vision-lora",
        "licence": "commercial",
        "modalities": {"inputs": ["text", "image"], "train_scope": "decoder_and_projector", "max_image_pixels": 262144},
        "hf_base": {
            "repo_id": "Qwen/Qwen3.5-0.8B",
            "license": "apache-2.0",
            "method": "lora",
            "lora": {"rank": 16, "alpha": 32},
            "iters": 40,
        },
    }

    # 1. Apple Silicon MLX routes vision jobs to mlx_vlm.lora
    mlx_plan = finetune_hf.build_hf_finetune_plan(
        spec,
        canonical_jsonl=canon_dir / "canonical.jsonl",
        work_dir=tmp_path / "mlx_work",
        backend="mlx",
    )
    assert mlx_plan.runner == "mlx_vlm"
    assert mlx_plan.modalities == ("text", "image")
    assert mlx_plan.train_scope == "decoder_and_projector"
    assert "mlx_vlm.lora" in mlx_plan.command
    assert "--train-vision" not in mlx_plan.command
    assert mlx_plan.passport["provenance"]["media_assets"] == 1
    assert mlx_plan.passport["fitout"]["train_scope"] == "decoder_and_projector"
    # Verify staged media file was copied into work data_dir
    train_row = json.loads((mlx_plan.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(train_row["images"]) == 1
    assert (mlx_plan.data_dir / train_row["images"][0]).is_file()

    # all_towers enables --train-vision on mlx_vlm
    spec_all = {**spec, "modalities": {"inputs": ["text", "image"], "train_scope": "all_towers"}}
    mlx_all = finetune_hf.build_hf_finetune_plan(
        spec_all,
        canonical_jsonl=canon_dir / "canonical.jsonl",
        work_dir=tmp_path / "mlx_all",
        backend="mlx",
    )
    assert "--train-vision" in mlx_all.command

    # Audio on MLX is cleanly refused
    spec_audio = {**spec, "modalities": {"inputs": ["text", "audio"]}}
    with pytest.raises(finetune_hf.HfFineTuneError, match="Audio multimodal"):
        finetune_hf.build_hf_finetune_plan(
            spec_audio,
            canonical_jsonl=canon_dir / "canonical.jsonl",
            work_dir=tmp_path / "mlx_audio",
            backend="mlx",
        )

    # 2. PyTorch plan writes modalities & train_scope into torch_hf_job.json
    torch_plan = finetune_hf.build_hf_finetune_plan(
        spec,
        canonical_jsonl=canon_dir / "canonical.jsonl",
        work_dir=tmp_path / "torch_work",
        backend="torch",
    )
    assert torch_plan.runner == "torch_peft"
    job = finetune_hf.read_torch_job(tmp_path / "torch_work" / "torch_hf_job.json")
    assert job.modalities == ("text", "image")
    assert job.train_scope == "decoder_and_projector"
    assert job.max_image_pixels == 262144


def test_apply_train_scope_freezes_and_unfreezes_towers() -> None:
    class FakeParam:
        def __init__(self, n: int) -> None:
            self._n = n
            self.requires_grad = True

        def numel(self) -> int:
            return self._n

        def requires_grad_(self, flag: bool) -> None:
            self.requires_grad = bool(flag)

    class FakeMod:
        def __init__(self, params: dict[str, FakeParam]) -> None:
            self._params = params

        def parameters(self):
            return list(self._params.values())

    decoder_mod = FakeMod({"layers.0.q.weight": FakeParam(100)})
    head_mod = FakeMod({"weight": FakeParam(50)})

    class FakeVLM:
        def __init__(self) -> None:
            self.params = {
                "vision_tower.blocks.0.weight": FakeParam(300),
                "multi_modal_projector.linear.weight": FakeParam(40),
                "language_model.layers.0.q.weight": decoder_mod._params["layers.0.q.weight"],
                "lm_head.weight": head_mod._params["weight"],
            }

        def get_decoder(self):
            return decoder_mod

        def get_output_embeddings(self):
            return head_mod

        def named_modules(self):
            return [("language_model", decoder_mod), ("lm_head", head_mod)]

        def named_parameters(self):
            return list(self.params.items())

    model = FakeVLM()

    dec_only = finetune_hf.apply_train_scope(model, "decoder_only")
    assert dec_only["trainable_params"] == 150
    assert dec_only["frozen_params"] == 340
    assert model.params["vision_tower.blocks.0.weight"].requires_grad is False
    assert model.params["multi_modal_projector.linear.weight"].requires_grad is False
    assert model.params["language_model.layers.0.q.weight"].requires_grad is True

    dec_proj = finetune_hf.apply_train_scope(model, "decoder_and_projector")
    assert dec_proj["trainable_params"] == 190
    assert dec_proj["projector_params"] == 40
    assert dec_proj["frozen_params"] == 300
    assert model.params["vision_tower.blocks.0.weight"].requires_grad is False
    assert model.params["multi_modal_projector.linear.weight"].requires_grad is True

    all_t = finetune_hf.apply_train_scope(model, "all_towers")
    assert all_t["trainable_params"] == 490
    assert all_t["frozen_params"] == 0
    assert model.params["vision_tower.blocks.0.weight"].requires_grad is True


def test_factory_api_multimodal_capabilities_and_local_finetune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTHINGUP_LOCAL", "1")
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_DESKTOP_DB", str(tmp_path / "factory.sqlite"))
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)

    with FactoryClient(local_mode=True) as client:
        caps = client.capabilities()
        mod_ids = {m["id"] for m in caps["modalities"]}
        assert mod_ids == {"text", "image", "audio"}
        scope_ids = {s["id"] for s in caps["multimodal_train_scopes"]}
        assert scope_ids == {"decoder_only", "decoder_and_projector", "all_towers"}

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nlocal-api-test").decode("ascii")
        res = client.local_hf_finetune(
            repo_id="Qwen/Qwen3.5-0.8B",
            license_tag="apache-2.0",
            posture="commercial",
            method="lora",
            modalities=["text", "image"],
            train_scope="decoder_and_projector",
            backend="torch",
            multimodal_samples=[
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "data_b64": png_b64, "ext": ".png"},
                                {"type": "text", "text": "What does this dial read?"},
                            ],
                        },
                        {"role": "assistant", "content": [{"type": "text", "text": "12 bar."}]},
                    ]
                }
            ],
            execute=False,
        )
        assert res["ok"] is True
        assert res["passport"]["runner"] == "torch_peft"
        assert res["passport"]["provenance"]["modalities"] == ["text", "image"]
        assert res["passport"]["provenance"]["media_assets"] == 1
        assert res["passport"]["fitout"]["train_scope"] == "decoder_and_projector"

        eval_ids = {e["id"] for e in caps["multimodal_eval_suites"]}
        assert {"vision_ocr_anls", "vision_doc_qa", "vision_chart_qa", "audio_asr_wer"} <= eval_ids


def test_multimodal_eval_harnesses_and_passport_deltas() -> None:
    # 1. OCR ANLS + CER
    ocr_exact = mm_eval.score_ocr_exact_and_cer("420 kPa", "420 kPa!")
    assert ocr_exact["exact"] == 1.0
    assert ocr_exact["anls"] == 1.0
    assert ocr_exact["cer"] == 0.0

    ocr_bad = mm_eval.score_ocr_exact_and_cer("pressure gauge", "xyz")
    assert ocr_bad["anls"] == 0.0  # below 0.5 ANLS cutoff

    # 2. ChartQA 5% relaxed numeric accuracy
    vqa_ok = mm_eval.score_vqa_relaxed("100.0", "104.2")
    assert vqa_ok["relaxed_accuracy"] == 1.0
    assert vqa_ok["exact"] == 0.0

    vqa_miss = mm_eval.score_vqa_relaxed("100.0", "112.0")
    assert vqa_miss["relaxed_accuracy"] == 0.0

    # 3. Suite scoring + before/after Passport delta (Vision higher-is-better)
    items = [
        {"id": "g1", "reference": "420", "media_ref": "media/a.png"},
        {"id": "g2", "reference": "18.5", "media_ref": "media/b.png"},
    ]
    before = mm_eval.evaluate_multimodal_predictions("vision_chart_qa", items, ["300", "18.5"])
    after = mm_eval.evaluate_multimodal_predictions("vision_chart_qa", items, ["415", "18.6"])
    delta = mm_eval.compare_multimodal_evals(before, after)
    assert before["primary_score"] == 0.5
    assert after["primary_score"] == 1.0
    assert delta["improved"] is True
    assert delta["delta"] == 0.5
    assert len(before["eval_sha256"]) == 64

    # 4. Audio ASR WER (lower-is-better)
    asr_items = [{"id": "a1", "reference": "open valve three immediately"}]
    asr_before = mm_eval.evaluate_multimodal_predictions("audio_asr_wer", asr_items, ["open valve two now"])
    asr_after = mm_eval.evaluate_multimodal_predictions("audio_asr_wer", asr_items, ["open valve three immediately"])
    asr_delta = mm_eval.compare_multimodal_evals(asr_before, asr_after)
    assert asr_before["primary_score"] == 0.5
    assert asr_after["primary_score"] == 0.0
    assert asr_delta["improved"] is True
    assert asr_delta["delta"] == -0.5


def test_sovereign_multimodal_scratch_spec_projector_and_mmproj_manifest() -> None:
    # Two-stage multimodal grafting RunSpec
    mm_scratch = spec_mod.RunSpec.from_dict(
        _base_spec(
            model={
                "family": "gpt",
                "preset": "70m",
                "layers": 8,
                "width": 640,
                "heads": 8,
                "vision": {
                    "encoder": "google/siglip2-base-patch16-224",
                    "hidden_size": 768,
                    "projector": "mlp2x_swiglu",
                    "freeze_encoder": True,
                },
            },
            phases=[
                {"name": "stage1-projector-align", "until_frac": 0.2, "freeze_backbone": True, "train_projectors": True},
                {"name": "stage2-joint-sft", "until_frac": 1.0, "freeze_backbone": False, "train_projectors": True},
            ],
        )
    )
    mm_scratch.check_backend("torch")
    with pytest.raises(spec_mod.UnsupportedSpec, match="model.vision"):
        mm_scratch.check_backend("mlx")

    # Exact projector parameter counts across all four projector architectures
    assert mm_models.projector_param_count(mm_models.ProjectorConfig("image", 768, 640, "linear")) == 768 * 640
    assert mm_models.projector_param_count(mm_models.ProjectorConfig("image", 768, 640, "mlp2x_gelu")) == (
        768 * 640 + 640 * 640
    )
    assert mm_models.projector_param_count(mm_models.ProjectorConfig("image", 768, 640, "mlp2x_swiglu")) == (
        2 * 768 * 640 + 640 * 640
    )
    assert mm_models.projector_param_count(mm_models.ProjectorConfig("image", 768, 640, "perceiver", num_queries=32)) > 0

    # Deterministic NumPy media embedding splice
    text_embeds = np.zeros((2, 5, 4), dtype=np.float32)
    token_ids = np.array([[1, 99, 99, 2, 3], [4, 99, 5, 6, 7]], dtype=np.int32)
    media_embeds = np.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        dtype=np.float32,
    )
    spliced = mm_models.splice_media_embeddings_np(text_embeds, token_ids, 99, media_embeds)
    assert np.allclose(spliced[0, 1], [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(spliced[0, 2], [5.0, 6.0, 7.0, 8.0])
    assert np.allclose(spliced[1, 1], [9.0, 10.0, 11.0, 12.0])
    assert np.allclose(spliced[0, 0], [0.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Sentinel token count"):
        mm_models.splice_media_embeddings_np(text_embeds, token_ids, 99, media_embeds[:2])

    # mmproj sidecar export manifest
    assert mm_models.build_mmproj_manifest({"model": {"preset": "70m"}}, {"tok.weight": np.zeros((16, 8))}) is None
    manifest = mm_models.build_mmproj_manifest(
        mm_scratch.to_raw_dict(),
        {
            "tok.weight": np.zeros((16, 640), dtype=np.float32),
            "vision_projector.gate.weight": np.zeros((640, 768), dtype=np.float32),
            "vision_projector.up.weight": np.zeros((640, 768), dtype=np.float32),
            "vision_projector.down.weight": np.zeros((640, 640), dtype=np.float32),
        },
    )
    assert manifest is not None
    assert manifest["modalities"] == ["text", "image"]
    assert manifest["gguf_sidecar_required"] is True
    assert manifest["projector_params"] == 2 * 640 * 768 + 640 * 640

    # Verify components.ext_switches accepts vision/audio blocks and curriculum carries freeze_backbone/train_projectors
    ext = components.ext_switches(mm_scratch.to_raw_dict()["model"])
    assert ext["vision"]["projector"] == "mlp2x_swiglu"
    ctrl = curriculum.CurriculumController.from_spec(mm_scratch.to_raw_dict(), total_steps=100)
    assert ctrl.phases[0].freeze_backbone is True
    assert ctrl.phases[0].train_projectors is True
    assert ctrl.phases[1].freeze_backbone is False
    assert ctrl.phases[1].train_projectors is True


def test_mmproj_gguf_binary_export_header_and_alignment(tmp_path: Path) -> None:
    spec = {
        "name": "ned-100m-vision",
        "model": {
            "preset": "100m",
            "vision": {
                "encoder": "google/siglip2-base-patch16-224",
                "hidden_size": 768,
                "patch_size": 16,
                "image_size": 224,
                "projector": "mlp2x_gelu",
            },
        },
    }
    weights = {
        "tok.weight": np.zeros((16, 64), dtype=np.float32),
        "vision_projector.0.weight": np.ones((64, 768), dtype=np.float32),
        "vision_projector.2.weight": np.ones((64, 64), dtype=np.float32),
    }
    out_gguf = mm_models.export_mmproj_gguf(spec, weights, tmp_path / "ned-mmproj.gguf", quant="f16")
    raw = out_gguf.read_bytes()
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", raw, 0)
    assert magic == 0x46554747  # "GGUF"
    assert version == 3
    assert n_tensors == 2
    assert n_kv >= 5
    assert b"general.architecture" in raw[:512]
    assert b"clip.has_vision_encoder" in raw[:512]
    assert b"vision_projector.0.weight" in raw


def test_binary_zip_media_upload_and_azure_store_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)

    # Azure Blob URI validation (requires allow_managed_identity=True for bare az:// destinations)
    assert (
        content_pipelines.validate_custom_hf_uri("az://nothingup-data/multimodal", allow_managed_identity=True)
        == "az://nothingup-data/multimodal"
    )
    with pytest.raises(content_pipelines.PipelineError):
        content_pipelines.validate_custom_hf_uri("az://../escape", allow_managed_identity=True)

    # Declarative azure-blob pipeline.yaml
    az_yaml = """name: azure-vision-pack
region: AU
vertical: robotics
wing: skills
licence_posture: commercial_clean
visibility: private
destination: az://nothingup-data/datasets/robotics
modalities: [text, image]

sources:
  - uses: nothingup/azure-blob@v1
    name: field-images
    with:
      rights: own-private
      uri: az://nothingup-data/raw/field-images
"""
    parsed = pipeline_yaml.parse_pipeline_yaml(az_yaml)
    assert parsed["custom_hf_uri"] == "az://nothingup-data/datasets/robotics"
    assert parsed["sources"][0]["kind"] == "azure_blob"

    # Binary zip upload with JSONL + PNG attached to a saved pipeline
    saved = content_pipelines.save_pipeline(
        "alice",
        {
            "name": "zip-vision-test",
            "region": "AU",
            "vertical": "robotics",
            "wing": "skills",
            "licence_id": "own",
            "visibility": "private",
            "target_sizes": ["70m"],
            "sources": [],
        },
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("media/gauge1.png", b"\x89PNG\r\n\x1a\nzip-gauge-bytes")
        zf.writestr(
            "samples.jsonl",
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "media_ref": "media/gauge1.png"},
                                {"type": "text", "text": "Read gauge"},
                            ],
                        },
                        {"role": "assistant", "content": [{"type": "text", "text": "42 bar"}]},
                    ]
                }
            )
            + "\n",
        )
    updated = content_pipelines.add_upload_to_pipeline(
        "alice",
        pipeline_id=saved["pipeline_id"],
        filename="gauges.zip",
        content_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
        rights="own",
    )
    assert any(s["kind"] == "media_upload" for s in updated["sources"])
    mm_src = next(s for s in updated["sources"] if s["kind"] == "media_upload")
    fetched = content_pipelines._fetch_media_upload("alice", saved["pipeline_id"], mm_src)
    assert len(fetched) == 1
    img_part = fetched[0]["messages"][0]["content"][0]
    assert Path(img_part["source_path"]).is_file()

    # Sync canonical multimodal bundle to object store (file:// test double for AzureBlobObjectStore)
    canon_dir = tmp_path / "canon_sync"
    content_pipelines.write_canonical_multimodal_jsonl(
        canon_dir,
        fetched,
        licence_id="own",
        posture="commercial_clean",
        vertical="robotics",
        region="AU",
    )
    store_root = tmp_path / "az_mirror"
    push_res = content_pipelines.push_canonical_bundle_to_store(
        canon_dir,
        f"file://{store_root}",
        "pipelines/alice/zip-vision-test",
    )
    assert push_res["files_uploaded"] == 3  # canonical.jsonl + manifest.json + 1 PNG media asset
    assert (store_root / "pipelines/alice/zip-vision-test/canonical.jsonl").is_file()

    # Pull back via _fetch_azure_blob (explicit local file opt-in for unit test double)
    txt_back, mm_back = content_pipelines._fetch_azure_blob(
        {"uri": f"file://{store_root}", "prefix": "pipelines/alice/zip-vision-test"},
        tmp_path / "az_stage",
        allow_local_files=True,
    )
    assert len(mm_back) == 1
    assert Path(mm_back[0]["messages"][0]["content"][0]["source_path"]).is_file()


def test_multimodal_eval_runner_and_passport_attachment(tmp_path: Path) -> None:
    ds_path = tmp_path / "bench.jsonl"
    ds_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "prompt": "Read dial", "reference": "100"}),
                json.dumps({"id": "q2", "prompt": "Read dial", "reference": "50"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    passport_path = tmp_path / "passport.json"
    passport_path.write_text(json.dumps({"schema": "nothingup-finetune-passport-v1"}) + "\n", encoding="utf-8")

    mm_eval.run_hf_multimodal_eval(
        "Qwen/Qwen3.5-0.8B",
        "vision_chart_qa",
        ds_path,
        passport_path=passport_path,
        slot="before",
        predictor_fn=lambda item, _dir: "100" if item["id"] == "q1" else "20",
    )
    mm_eval.run_hf_multimodal_eval(
        "Qwen/Qwen3.5-0.8B",
        "vision_chart_qa",
        ds_path,
        passport_path=passport_path,
        slot="after",
        predictor_fn=lambda item, _dir: "102" if item["id"] == "q1" else "50",
    )
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    ev = passport["multimodal_evals"]["vision_chart_qa"]
    assert ev["before"]["primary_score"] == 0.5
    assert ev["after"]["primary_score"] == 1.0
    assert ev["delta"]["improved"] is True
    assert ev["delta"]["delta"] == 0.5
