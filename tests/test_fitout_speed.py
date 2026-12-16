"""Faster fit-out (16 December audit, finding 7): the box image is named the way the workflow publishes it, the
coordinator's image holds what it needs to name it, and the two riskier speed-ups (one shared ssh connection per box, a
small cargo sent beside the checks) are opt-in and safe when they fail."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nothingup.viable.s1_operations import box_image_tag as tags
from nothingup.viable.s1_operations import charter
from nothingup.viable.s1_operations.box import Box, BoxError
from nothingup.viable.s5_policy import charter as s5

REPO = Path(__file__).resolve().parents[1]
posix_only = pytest.mark.skipif(not hasattr(os, "getuid"), reason="ssh multiplexing (ControlMaster sockets) is POSIX only")
IN_REPO = all((REPO / f).exists() for f in ("pyproject.toml", "uv.lock", "Dockerfile", "Dockerfile.cuda", ".dockerignore", ".github/workflows/cuda-image.yml"))
needs_repo = pytest.mark.skipif(not IN_REPO, reason="the repository's build files are not here (the container job mounts only tests/)")

# ------------------------------------------------------------------ the image's name


def write_repo(root: Path, *, web="0.1", torch="2.8.0", dockerfile="FROM x\n"):
    (root / "pyproject.toml").write_text(
        '[project]\nname = "app"\ndependencies = ["requests>=2"]\n'
        f'[dependency-groups]\ncuda = ["torch>={torch}"]\ncloud = ["boto3"]\nweb = ["fastapi=={web}"]\n'
    )
    (root / "uv.lock").write_text(
        "version = 1\n"
        '[[package]]\nname = "app"\nversion = "0.0.1"\n'
        '[[package]]\nname = "requests"\nversion = "2.32.0"\n'
        f'[[package]]\nname = "torch"\nversion = "{torch}"\n'
        '[[package]]\nname = "boto3"\nversion = "1.35.0"\n'
        f'[[package]]\nname = "fastapi"\nversion = "{web}"\n'
    )
    (root / "Dockerfile.cuda").write_text(dockerfile)


def cuda_tag(root: Path) -> str | None:
    return tags.cuda_lock_tag(root / "pyproject.toml", root / "uv.lock", root / "Dockerfile.cuda")


def test_the_tag_is_stable_and_named_as_the_charter_looks_for_it(tmp_path):
    write_repo(tmp_path)
    a = cuda_tag(tmp_path)
    assert a and a.startswith("cuda-") and len(a) == len("cuda-") + 12 and a == cuda_tag(tmp_path)
    assert tags.lock_tag(tmp_path / "uv.lock").startswith("lock-")


def test_a_web_dependency_never_invalidates_the_cuda_image(tmp_path):
    write_repo(tmp_path, web="0.1")
    before = cuda_tag(tmp_path)
    write_repo(tmp_path, web="0.2")
    assert cuda_tag(tmp_path) == before  # fastapi is not in the box
    assert tags.lock_tag(tmp_path / "uv.lock") != "lock-" + "0" * 12


def test_a_cuda_dependency_or_the_dockerfile_does_(tmp_path):
    write_repo(tmp_path)
    base = cuda_tag(tmp_path)
    write_repo(tmp_path, torch="2.9.0")
    assert cuda_tag(tmp_path) != base
    write_repo(tmp_path, dockerfile="FROM y\n")
    assert cuda_tag(tmp_path) != base


def test_an_unreadable_lock_is_no_tag_not_an_error(tmp_path):
    assert tags.lock_tag(tmp_path / "missing.lock") is None
    assert tags.cuda_lock_tag(tmp_path / "p.toml", tmp_path / "l.lock", tmp_path / "Dockerfile.cuda") is None


@needs_repo
def test_the_charter_and_the_workflows_script_name_the_image_alike():
    assert charter.cuda_lock_tag() == tags.cuda_lock_tag(REPO / "pyproject.toml", REPO / "uv.lock", REPO / "Dockerfile.cuda")
    assert charter.lock_tag() == tags.lock_tag(REPO / "uv.lock")


@needs_repo
def test_the_script_the_workflow_runs_prints_the_tag(capsys):
    assert tags.main(["cuda"]) == 0 and capsys.readouterr().out.strip() == charter.cuda_lock_tag()
    assert tags.main(["lock"]) == 0 and capsys.readouterr().out.strip() == charter.lock_tag()
    out = subprocess.run([os.sys.executable, str(REPO / "src/nothingup/viable/s1_operations/box_image_tag.py"), "cuda"],
                         capture_output=True, text=True, check=True).stdout.strip()  # stdlib only: no engine import needed
    assert out == charter.cuda_lock_tag()


def test_box_image_asks_for_the_cuda_tag_first_and_takes_the_first_that_exists():
    t = {"box_image": "ghcr.io/nothing-up/nothingup-cuda", "image": "stock"}
    asked: list[str] = []

    def exists(ref):
        asked.append(ref)
        return ref.endswith(":cu128")

    got, why = charter.box_image(t, exists=exists)
    assert got.endswith(":cu128") and asked[0].endswith(charter.cuda_lock_tag()) and asked[1].endswith(charter.lock_tag())


@needs_repo
def test_the_workflow_publishes_the_tag_the_charter_asks_for():
    wf = (REPO / ".github/workflows/cuda-image.yml").read_text()
    assert "box_image_tag.py" in wf and "steps.lock.outputs.cuda" in wf  # `cuda-<hash>` was never published before
    assert "setup-python" in wf  # tomllib needs 3.11 or later


@needs_repo
def test_the_coordinators_image_holds_what_it_needs_to_name_the_box_image():
    df = (REPO / "Dockerfile").read_text()
    assert "uv.lock" in df and "Dockerfile.cuda" in df  # without them both tags were None in Azure
    assert not any(line.strip() in ("uv.lock", "Dockerfile.cuda") for line in (REPO / ".dockerignore").read_text().splitlines())


@needs_repo
def test_the_box_image_base_is_an_argument_whose_default_is_unchanged():
    df = (REPO / "Dockerfile.cuda").read_text()
    assert "ARG CUDA_BASE=nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04" in df and "FROM ${CUDA_BASE}" in df


# ------------------------------------------------------------------ one ssh connection per box


class Runner:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        item = self.script.pop(0) if self.script else SimpleNamespace(returncode=0, stdout="", stderr="")
        if isinstance(item, Exception):
            raise item
        return item


def box(runner, mux=False, tmp=None):
    b = Box("h", 22, run=runner)
    if mux:
        b.enable_multiplex()
    return b


def res(code, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


@posix_only
def test_multiplexing_adds_a_short_socket_path_and_a_short_persist():
    b = box(Runner([]), mux=True)
    joined = " ".join(b.opts)
    assert "ControlMaster=auto" in joined and "ControlPersist=3m" in joined and "ServerAliveInterval=15" in joined
    path = next(o for o in b.opts if o.startswith("ControlPath=")).split("=", 1)[1]
    assert path.endswith("/%C") and len(path.replace("%C", "x" * 40)) < 104
    assert Path(path).parent.stat().st_mode & 0o777 == 0o700
    assert "ControlMaster=auto" in b._rsh()  # rsync and tar share the same connection


def test_a_box_without_it_is_as_it_was():
    r = Runner([res(255, err="Connection closed")])
    b = box(r)
    assert not b.multiplexed and "ControlMaster" not in " ".join(b.opts)
    assert b.sh("true", check=False).returncode == 255 and len(r.calls) == 1  # no reset, no second try


@posix_only
def test_a_dead_shared_connection_is_reset_and_the_command_tried_once_more():
    r = Runner([res(255, err="mux_client_request_session: read from master failed"), res(0), res(0, out="ok")])  # the middle one answers `ssh -O exit`
    b = box(r, mux=True)
    assert b.sh("echo ok").stdout == "ok"
    assert len(r.calls) == 3 and "-O" in r.calls[1] and "exit" in r.calls[1] and r.calls[2][-1] == "echo ok"


@posix_only
def test_a_hung_shared_connection_is_reset_too():
    r = Runner([subprocess.TimeoutExpired("ssh", 5), res(0), res(0, out="ok")])
    assert box(r, mux=True).sh("echo ok", timeout=5).stdout == "ok" and "-O" in r.calls[1]


@posix_only
def test_a_second_failure_is_the_boxs_and_is_raised():
    r = Runner([res(255, err="no route"), res(0), res(255, err="no route")])
    with pytest.raises(BoxError, match="exit 255"):
        box(r, mux=True).sh("true")
    assert len(r.calls) == 3  # tried, reset, tried again, and then it is the box's
    r2 = Runner([subprocess.TimeoutExpired("ssh", 5), res(0), subprocess.TimeoutExpired("ssh", 5)])
    with pytest.raises(BoxError, match="did not answer"):
        box(r2, mux=True).sh("true", timeout=5)


@posix_only
def test_a_failed_command_that_is_not_a_connection_error_is_not_retried():
    r = Runner([res(1, err="no such file")])
    b = box(r, mux=True)
    assert b.sh("cat x", check=False).returncode == 1 and len(r.calls) == 1


# ------------------------------------------------------------------ a small cargo beside the checks


def test_both_speed_ups_are_off_by_default():
    assert s5.DEFAULTS["ssh_multiplex"] is False and s5.DEFAULTS["overlap_cargo"] is False
    assert s5.DEFAULTS["overlap_cargo_max_mb"] == 400


def test_background_work_runs_beside_the_foreground_and_hands_back_its_result():
    started, release = threading.Event(), threading.Event()

    def cargo():
        started.set()
        assert release.wait(5), "the foreground never ran beside it"
        return True

    bg = charter.start_background(cargo, "t")
    assert started.wait(5)  # it is running ...
    release.set()  # ... while this thread, the checks, carries on
    assert bg.result() is True


def test_the_backgrounds_failure_is_raised_where_it_is_joined():
    def fails():
        raise BoxError("the tar stream stopped")

    bg = charter.start_background(fails, "t")
    with pytest.raises(BoxError, match="tar stream"):
        bg.result()


def test_a_background_that_returns_nothing_is_none():
    assert charter.start_background(lambda: None, "t").result() is None
