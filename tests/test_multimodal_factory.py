"""Offline tests for multimodal support across spec, preflight, pipelines, finetune_hf, and Factory API."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from nothingup.factory.client import FactoryClient
from nothingup.kernel import finetune_hf, spec as spec_mod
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
