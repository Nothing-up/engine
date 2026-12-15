"""Linux-container CI regression guards (Workstream 4.1) & `smoke-vast` canary tests (Workstream 4.2)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from nothingup import cli
from nothingup.kernel import paths
from nothingup.kernel import spec as spec_mod
from nothingup.viable import manifest_store
from nothingup.viable.s1_operations import box as box_mod
from nothingup.viable.s1_operations import smoke as vast_smoke


def test_box_put_and_get_never_pass_contimeout_to_gnu_rsync(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    src_root = tmp_path / "src"
    src_root.mkdir()
    (src_root / "a.txt").write_text("hello", encoding="utf-8")

    seen_argvs: list[list[str]] = []

    def fake_run(argv, **_kw):
        seen_argvs.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    b = box_mod.Box("10.0.0.1", 22022, run=fake_run)
    b.put(src_root, ["a.txt"], "data")
    assert b.get("data/a.txt", tmp_path / "out" / "a.txt") is True

    assert len(seen_argvs) == 2
    for argv in seen_argvs:
        assert argv[0] == "rsync"
        assert all("--contimeout" not in tok for tok in argv)
        assert "--timeout=120" in argv


def test_write_and_cleanup_box_store_env_always_invoke_ssh(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path)
    seen: list[tuple[list[str], str | None]] = []

    def fake_run(argv, **kw):
        seen.append((list(argv), kw.get("input")))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    b = box_mod.Box("10.0.0.2", 22023, run=fake_run)
    rpath = box_mod.write_box_store_env(b, "rid1234", payload="export HF_TOKEN='hf_test'\n")
    assert rpath == "/root/thorp/data/charter/rid1234.store.env"
    box_mod.cleanup_box_store_env(b, "rid1234")

    assert len(seen) == 2
    write_argv, write_stdin = seen[0]
    assert write_argv[0] == "ssh"
    assert "root@10.0.0.2" in write_argv
    assert "chmod 600 /root/thorp/data/charter/rid1234.store.env" in write_argv[-1]
    assert write_stdin == "export HF_TOKEN='hf_test'\n"

    cleanup_argv, _ = seen[1]
    assert cleanup_argv[0] == "ssh"
    assert "rm -f /root/thorp/data/charter/rid1234.store.env" in cleanup_argv[-1]


def test_manifest_store_export_sqlite_empty_and_chunked(tmp_path: Path) -> None:
    out_empty = tmp_path / "empty.sqlite"
    assert manifest_store.export_sqlite(out_empty, empty=True) == 0
    con = sqlite3.connect(out_empty)
    try:
        cnt = con.execute("select count(*) from books").fetchone()[0]
    finally:
        con.close()
    assert cnt == 0

    # Chunked streaming path (mocked session yielding Core tuples)
    fake_rows = [tuple(f"v{i}_{c}" if c != "id" else i for c in manifest_store.BOOK_COLUMNS) for i in range(1, 8)]

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute(self, _stmt):
            return iter(fake_rows)

    out_chunked = tmp_path / "chunked.sqlite"
    with patch("nothingup.viable.store.session", return_value=FakeSession()):
        written = manifest_store.export_sqlite(out_chunked, empty=False)
    assert written == len(fake_rows)
    con2 = sqlite3.connect(out_chunked)
    try:
        cnt2 = con2.execute("select count(*) from books").fetchone()[0]
    finally:
        con2.close()
    assert cnt2 == len(fake_rows)


def test_cli_smoke_subcommands_and_spec_check(tmp_path: Path) -> None:
    spec_dict = vast_smoke.default_smoke_vast_spec()
    spec_file = tmp_path / "canary.yaml"
    spec_file.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

    # Verify spec-check alias & help flags invoke cleanly in a real subprocess
    for args in (
        ["spec-check", str(spec_file)],
        ["train", "--help"],
        ["charter", "--help"],
        ["smoke-vast", "--help"],
    ):
        r = subprocess.run(
            [sys.executable, "-m", "nothingup.cli", *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert r.returncode == 0, f"CLI {args} failed: {r.stderr}"
        if args[0] == "spec-check":
            parsed = json.loads(r.stdout)
            assert parsed["ok"] is True
            assert parsed["run_id"] == spec_mod.run_id(spec_dict)


def test_smoke_vast_default_spec_and_summary_verdict() -> None:
    spec = vast_smoke.default_smoke_vast_spec()
    assert spec["model"]["layers"] == 25
    assert spec["model"]["mtp"] == 1
    assert spec["phases"][0]["until_tokens"] == 1_310_720
    assert spec["phases"][0]["fp8"] == "auto"
    assert spec["data"]["megashards"].startswith("az://")

    # Preserves run_id invariance across NOTHINGUP_MICRO_BATCH override
    rid_a = spec_mod.run_id(spec)
    parser = cli.build_parser()
    ns = parser.parse_args(["smoke-vast", "--gpu", "RTX 5090", "--micro-batch", "131072", "--dry-run"])
    assert ns.command == "smoke-vast"
    assert ns.micro_batch == 131072

    log_txt = "\n".join(
        [
            "gradient accumulation: 65536 tokens a micro-step (NOTHINGUP_MICRO_BATCH; the spec says None)",
            "step 1/10 loss 9.1234 mtp 9.4500 lr 8.00e-04 175000 tok/s mem 18.4 GB 110.2 TFLOP/s (6N)",
            "step 10/10 loss 6.4321 mtp 6.8100 lr 7.90e-04 188000 tok/s mem 19.1 GB 118.4 TFLOP/s (6N)",
        ]
    )
    verdict = vast_smoke.summarize_smoke_run(
        run_id=rid_a,
        sail_result={"status": "home", "instance": 99911, "cost": 0.031},
        box_log_text=log_txt,
        spend_events=[
            {"event": "released", "run_id": rid_a, "instance": 99911, "setup_s": 54.2, "cost": 0.031}
        ],
    )
    assert verdict["ok"] is True
    assert verdict["setup_s"] == 54.2
    assert verdict["micro_batch"] == 65536
    assert verdict["peak_gb"] == 19.1
    assert verdict["step10_loss"] == 6.4321
    assert verdict["tok_per_s"] == 188000.0
    assert "setup_s=54.2" in verdict["summary"]
    assert "micro_batch=65536" in verdict["summary"]

    # Non-zero / incomplete step count fails the canary gate
    bad = vast_smoke.summarize_smoke_run(
        run_id=rid_a,
        sail_result={"status": "failed (exit 1)", "instance": 99911, "cost": 0.02},
        box_log_text="step 2/10 loss 8.5000 lr 8.00e-04 150000 tok/s mem 18.0 GB",
    )
    assert bad["ok"] is False
