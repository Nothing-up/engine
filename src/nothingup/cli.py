"""Nothing Up CLI (`nothingup` / `nup`) — unified local & cloud training, experiments, and Factory API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nothingup import __version__
from nothingup.factory.capabilities import EXPERIMENT_AXES, get_capabilities
from nothingup.factory.client import FactoryClient
from nothingup.factory.hardware import probe_hardware
from nothingup.factory.server import build_experiment_plan, create_app
from nothingup.factory.smoke import run_local_smoke


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    app = create_app(local_mode=args.local, api_token=args.token or None)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_hardware(args: argparse.Namespace) -> int:
    hw = probe_hardware()
    if args.json:
        print(json.dumps(hw, indent=2))
        return 0
    print(f"Nothing Up Engine v{__version__}")
    print(f"OS / Arch   : {hw['os']} {hw['os_version']} ({hw['arch']})")
    print(f"Processor   : {hw['chip']} ({hw['cpus']} CPUs, {hw['memory_gb']} GB RAM)")
    print(f"Accelerator : {hw['accelerator']} (budget ~{hw['accelerator_budget_gb']} GB)")
    print(f"Local Store : {hw['db_path']}")
    print(f"Ceiling     : {hw['recommended_max_class']}")
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    res = run_local_smoke(args.steps)
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("ok"):
        print(res["log"])
        print(
            f"\nDone ({res['backend']}): {res['ms_per_step']} ms/step · "
            f"{res['tokens_per_sec']:,.0f} tok/s · loss {res['initial_loss']} → {res['final_loss']} "
            f"(job {res['job_id']})"
        )
    else:
        print(f"Error: {res.get('error', 'smoke failed')}", file=sys.stderr)
        return 1
    return 0


def _cmd_capabilities(_args: argparse.Namespace) -> int:
    print(json.dumps(get_capabilities(local_mode=True), indent=2))
    return 0


def _cmd_spec_check(args: argparse.Namespace) -> int:
    from nothingup.kernel import spec as spec_mod

    p = Path(args.spec)
    doc = spec_mod.load(p)
    rid = spec_mod.run_id(doc)
    print(json.dumps({"ok": True, "path": str(p), "run_id": rid, "name": doc.get("name")}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    """Run a local pretraining spec using MLX on macOS or PyTorch on Windows/Linux."""
    from nothingup.kernel import spec as spec_mod

    p = Path(args.spec)
    doc = spec_mod.load(p)
    if args.dry_run:
        with FactoryClient(local_mode=True) as client:
            res = client.inspect_spec(doc)
        print(json.dumps(res, indent=2))
        return 0
    if sys.platform == "darwin":
        from nothingup.kernel import train_mlx

        train_mlx.train(str(p))
    else:
        from nothingup.kernel import train_torch

        train_torch.train(str(p))
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
    plan = build_experiment_plan(
        axis=args.axis,
        ship=args.ship,
        tokens=args.tokens,
        cap_usd=args.cap_usd,
        seed=args.seed,
        arms=arms,
    )
    if args.save:
        with FactoryClient(local_mode=True) as client:
            saved = client.plan_experiment(
                axis=args.axis,
                ship=args.ship,
                tokens=args.tokens,
                cap_usd=args.cap_usd,
                seed=args.seed,
                save=True,
            )
            print(json.dumps(saved, indent=2))
            return 0
    print(json.dumps(plan, indent=2))
    return 0


def _cmd_finetune(args: argparse.Namespace) -> int:
    with FactoryClient(local_mode=True) as client:
        pf = client.preflight_hf(args.repo)
        if args.preflight_only:
            print(json.dumps(pf, indent=2))
            return 0 if pf.get("status") == "supported" else 1
        corpus_text = Path(args.corpus).read_text(encoding="utf-8") if args.corpus else "Sample fine-tune text."
        res = client.local_hf_finetune(
            repo_id=args.repo,
            license_tag=str(pf.get("license_tag") or "unknown"),
            posture=args.posture,
            method=args.method,
            corpus_text=corpus_text,
            execute=args.run,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1


def _cmd_pipeline(args: argparse.Namespace) -> int:
    with FactoryClient(local_mode=True) as client:
        if args.action == "list":
            print(json.dumps(client.list_pipelines(), indent=2))
            return 0
        if not args.file:
            print("Provide a pipeline.yaml path.", file=sys.stderr)
            return 2
        yaml_text = Path(args.file).read_text(encoding="utf-8")
        res = client.save_pipeline_yaml(yaml_text)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1


def _cmd_runs(_args: argparse.Namespace) -> int:
    with FactoryClient(local_mode=True) as client:
        print(json.dumps(client.list_runs(), indent=2))
    return 0


def _cmd_login(args: argparse.Namespace) -> int:
    from nothingup.app.dash import auth

    return int(auth.main(args.rest))


def _cmd_partner_create(args: argparse.Namespace) -> int:
    from nothingup.viable import orgs

    try:
        res = orgs.create_partner_org_with_admin(
            name=args.name,
            slug=args.slug,
            admin_email=args.admin_email,
            provider_id=(args.provider_id or "").strip() or None,
            base_url=(args.url or "").strip() or None,
        )
    except (ValueError, FileExistsError, LookupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    org = res["org"]
    print(f"Created Data Centre partner org: {org['name']} (slug={org['slug']}, id={org['id']})")
    if org.get("provider_id"):
        print(f"Linked provider_id: {org['provider_id']}")
    print(f"Admin invite sent to: {res['invite']['email']} (valid 7 days)")
    print(f"Invite link: {res['invite_url']}")
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    try:
        from nothingup_tui import launch_tui
    except ImportError:
        print(
            "The Nothing Up TUI (`nothingup-tui`) is not installed in this environment.\n"
            "Install it from https://github.com/Nothing-up/factory:\n"
            "  uv tool install 'nothingup-tui @ git+https://github.com/Nothing-up/factory.git#subdirectory=apps/tui'",
            file=sys.stderr,
        )
        return 1
    return int(launch_tui(base_url=args.remote, token=args.token, snapshot=args.snapshot))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nothingup",
        description="Nothing Up Engine — open MLX & PyTorch training, experiments, and Factory API.",
    )
    p.add_argument("--version", action="version", version=f"nothingup {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s_serve = sub.add_parser("serve", help="Start the unified Factory HTTP API (used by Web, Desktop, and TUI)")
    s_serve.add_argument("--host", default="127.0.0.1")
    s_serve.add_argument("--port", type=int, default=8787)
    s_serve.add_argument(
        "--local",
        action="store_true",
        default=None,
        help="Run in standalone local SQLite mode (default when NOTHINGUP_PG/THORP_PG is unset)",
    )
    s_serve.add_argument("--cloud", dest="local", action="store_false", help="Run in Postgres cloud mode")
    s_serve.add_argument("--token", default="", help="Optional API bearer token for local IPC")
    s_serve.add_argument("--log-level", default="info")
    s_serve.set_defaults(fn=_cmd_serve)

    s_hw = sub.add_parser("hardware", help="Inspect local Apple Silicon MLX / NVIDIA CUDA / CPU hardware ceiling")
    s_hw.add_argument("--json", action="store_true")
    s_hw.set_defaults(fn=_cmd_hardware)

    s_smoke = sub.add_parser("smoke", help="Run a local Ned Kelly 7M smoke training pass (MLX or PyTorch)")
    s_smoke.add_argument("--steps", type=int, default=20)
    s_smoke.add_argument("--json", action="store_true")
    s_smoke.set_defaults(fn=_cmd_smoke)

    s_caps = sub.add_parser("capabilities", help="Print the Factory capability contract JSON")
    s_caps.set_defaults(fn=_cmd_capabilities)

    s_spec = sub.add_parser("spec", help="Validate a RunSpec JSON/YAML and print its content-addressed run_id")
    s_spec.add_argument("spec")
    s_spec.set_defaults(fn=_cmd_spec_check)

    s_train = sub.add_parser("train", help="Pretrain a model from a RunSpec (MLX on macOS, PyTorch on PC/Linux)")
    s_train.add_argument("spec")
    s_train.add_argument("--dry-run", action="store_true", help="Inspect & quote the RunSpec without training")
    s_train.set_defaults(fn=_cmd_train)

    s_exp = sub.add_parser("experiment", help="Plan or save a controlled multi-arm experiment")
    s_exp.add_argument("--axis", choices=sorted(EXPERIMENT_AXES.keys()), default="hull")
    s_exp.add_argument("--ship", default="edith-70m")
    s_exp.add_argument("--tokens", default="2B")
    s_exp.add_argument("--cap-usd", type=float, default=5.0)
    s_exp.add_argument("--seed", type=int, default=42)
    s_exp.add_argument("--arms", default="")
    s_exp.add_argument("--save", action="store_true")
    s_exp.set_defaults(fn=_cmd_experiment)

    s_ft = sub.add_parser("finetune", help="Preflight and prepare/run an open Hugging Face fine-tune")
    s_ft.add_argument("repo", help="Public HF repo (org/model)")
    s_ft.add_argument("--posture", choices=["commercial", "research"], default="commercial")
    s_ft.add_argument("--method", choices=["lora", "full_sft"], default="lora")
    s_ft.add_argument("--corpus", default="", help="Path to local text corpus")
    s_ft.add_argument("--preflight-only", action="store_true")
    s_ft.add_argument("--run", action="store_true", help="Execute fine-tuning (default prepares dry-run plan)")
    s_ft.set_defaults(fn=_cmd_finetune)

    s_pipe = sub.add_parser("pipeline", help="Lint/save or list declarative pipeline.yaml datasets")
    s_pipe.add_argument("action", choices=["lint", "list"])
    s_pipe.add_argument("file", nargs="?")
    s_pipe.set_defaults(fn=_cmd_pipeline)

    s_runs = sub.add_parser("runs", help="List local runs and passports from factory.sqlite")
    s_runs.set_defaults(fn=_cmd_runs)

    s_tui = sub.add_parser("tui", help="Launch the Nothing Up Factory Terminal UI (requires nothingup-tui)")
    s_tui.add_argument("--remote", default=None, help="Connect to a remote Factory API URL instead of local in-process")
    s_tui.add_argument("--token", default=None, help="Optional API bearer token")
    s_tui.add_argument("--snapshot", action="store_true", help="Render a non-interactive snapshot and exit")
    s_tui.set_defaults(fn=_cmd_tui)

    s_login = sub.add_parser("login", help="Authenticate CLI via email OTP or manage passkey logins")
    s_login.add_argument("rest", nargs=argparse.REMAINDER)
    s_login.set_defaults(fn=_cmd_login)

    s_partner = sub.add_parser("partner", help="Provision and manage Data Centre partner organisations")
    s_partner_sub = s_partner.add_subparsers(dest="partner_cmd", required=True)
    s_pc = s_partner_sub.add_parser("create", help="Create a Data Centre partner org and send an admin invite")
    s_pc.add_argument("--name", required=True, help="Organisation display name, e.g. 'ResetData'")
    s_pc.add_argument("--slug", required=True, help="Unique URL slug, e.g. resetdata")
    s_pc.add_argument("--provider-id", default="", help="Linked governance provider_id, e.g. resetdata-mel")
    s_pc.add_argument("--admin-email", required=True, help="Initial org admin work email")
    s_pc.add_argument("--url", default="", help="Site base URL for invite link (defaults to SITE_URL)")
    s_pc.set_defaults(fn=_cmd_partner_create)

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "login":
        from nothingup.app.dash import auth

        return int(auth.main(raw_argv[1:]))
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.fn(args))
