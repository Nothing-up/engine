"""Nothing Up CLI (`nothingup` / `nup`) — unified local & cloud training, experiments, and Factory API."""

from __future__ import annotations

import argparse
import json
import os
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


def _cmd_smoke_vast(args: argparse.Namespace) -> int:
    """Run the 10-step end-to-end Vast.ai cloud canary (~$0.02-$0.04)."""
    _materialize_vast_ssh_keys()
    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    import nothingup.viable  # noqa: F401
    from nothingup.viable.s1_operations import smoke as vast_smoke

    res = vast_smoke.run_smoke_vast(
        spec_path=args.spec or None,
        gpu=args.gpu or None,
        micro_batch=args.micro_batch,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        print(res["summary"])
    return 0 if res.get("ok") else 1


def _cmd_capabilities(_args: argparse.Namespace) -> int:
    print(json.dumps(get_capabilities(local_mode=True), indent=2))
    return 0


def _cmd_spec_check(args: argparse.Namespace) -> int:
    from nothingup.kernel import spec as spec_mod
    from nothingup.kernel import train_common

    p = Path(args.spec)
    doc = train_common.load_spec(p)
    rid = spec_mod.run_id(doc)
    print(json.dumps({"ok": True, "path": str(p), "run_id": rid, "name": doc.get("name")}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    """Run a local or chartered pretraining spec using MLX on macOS or PyTorch on Windows/Linux."""
    import nothingup.corpus  # noqa: F401 - register corpus hooks on kernel.protocols
    import nothingup.eval  # noqa: F401 - register eval hooks on kernel.protocols
    import nothingup.viable  # noqa: F401 - register viable hooks on kernel.protocols
    from nothingup.kernel import train_common

    p = Path(args.spec)
    if args.dry_run:
        doc = train_common.load_spec(p)
        with FactoryClient(local_mode=True) as client:
            res = client.inspect_spec(doc)
        print(json.dumps(res, indent=2))
        return 0
    from nothingup.kernel import train_mlx

    out = train_mlx.run(str(p))
    return train_mlx.exit_code(out)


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


def _cmd_library(args: argparse.Namespace) -> int:
    from nothingup.corpus import library_tree
    from nothingup.viable import store

    action = args.library_cmd
    if action == "check":
        problems = library_tree.tree_problems() + library_tree.rule_problems()
        print(json.dumps({"ok": not problems, "problems": problems}, indent=2))
        return 0 if not problems else 1
    if action == "repack":
        from nothingup.corpus import topic_repack

        sources = list(topic_repack.PACKED_MULTI_SUBJECT_SOURCES) if args.all else [args.source]
        clf = topic_repack.make_classifier(args.backend, batch_size=args.batch_size)
        results = []
        for src in sources:
            r = topic_repack.repack_source(
                src,
                classifier=clf,
                limit=args.limit,
                chunk_size=args.chunk_size,
                dry_run=args.dry_run,
                prune_unreferenced=args.prune_unreferenced,
                local_dir=Path(args.local_dir) if args.local_dir else None,
                refresh_view=not args.no_refresh,
            )
            results.append(r.as_dict())
        print(json.dumps({"backend": clf.name, "results": results}, indent=2))
        return 0
    if action == "sync":
        with store.session() as s:
            seeded = library_tree.seed(s)
            placed = library_tree.place(s)
            classified = library_tree.classify_all(s)
        with store.session() as s:
            library_tree.refresh(s, concurrently=not args.blocking)
            cov = library_tree.coverage(s)
        res = {"seeded": seeded, "placed": placed, "classified": classified, "coverage": cov}
        print(json.dumps(res, indent=2))
        return 0
    with store.session() as s:
        if action == "seed":
            res = library_tree.seed(s)
        elif action == "place":
            res = library_tree.place(s)
        elif action == "classify":
            res = library_tree.classify_all(s)
        elif action == "refresh":
            library_tree.refresh(s, concurrently=not args.blocking)
            res = {"refreshed": True, "concurrently": not args.blocking}
        elif action == "coverage":
            res = library_tree.coverage(s)
        else:
            print(f"unknown library action: {action}", file=sys.stderr)
            return 2
    print(json.dumps(res, indent=2))
    return 0


def _cmd_login(args: argparse.Namespace) -> int:
    from nothingup.app.dash import auth

    return int(auth.main(args.rest))


def _cmd_hpc(args: argparse.Namespace) -> int:
    from nothingup.viable.s1_operations import hpc

    return int(hpc.main(args.rest))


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


def _cmd_slurm(args: argparse.Namespace) -> int:
    import os

    from nothingup.viable.s1_operations import slurm

    action = args.slurm_cmd
    if action == "config":
        pack = slurm.render_dc_integration_pack(
            operator=args.operator,
            cluster_id=args.cluster_id,
            facility=args.facility,
            city=args.city,
            state=args.state,
            node_range=args.nodes,
            production_partition=args.prod_partition,
            idle_partition=args.partition,
            slurm_account=args.account,
            gpu_model=args.gpu_model,
            gpu_count=args.gpu_count,
            grace_time_s=args.grace_time,
            container_runtime=args.container_runtime,
            nem_region=args.nem_region,
            api_url=args.api_url,
        )
        if args.json:
            print(json.dumps(pack, indent=2))
        else:
            print(pack["slurm_conf"])
            print(pack["sacctmgr_setup"])
            print(pack["epilog_sh"])
            print(pack["mode_b_bridge_cmd"])
            print()
            print(pack["mode_a_rest_cmd"])
        return 0

    if action == "register":
        created = slurm.register_cluster(
            cluster_id=args.cluster_id,
            operator=args.operator,
            facility=args.facility,
            gpu_model=args.gpu_model,
            gpu_count=args.gpu_count,
            mode=args.mode,
            provider_id=args.provider_id,
            org_id=args.org_id or None,
            city=args.city,
            state=args.state,
            login_host=args.login_host or None,
            ssh_port=args.ssh_port,
            ssh_user=args.ssh_user,
            ssh_key_path=args.ssh_key or None,
            rest_url=args.rest_url or None,
            rest_api_version=args.rest_api_version,
            rest_token_env=args.rest_token_env or None,
            slurm_user=args.slurm_user,
            partition=args.partition,
            account=args.account,
            qos=args.qos or None,
            container_runtime=args.container_runtime,
            container_image=args.container_image,
            vram_gb=args.vram_gb,
            grace_time_s=args.grace_time,
            max_walltime_hours=args.max_walltime,
            dph_aud=args.dph_aud,
            pue=args.pue,
            object_store_uri=args.object_store or None,
            nem_region=args.nem_region or None,
        )
        print(json.dumps(created, indent=2))
        return 0

    if action == "clusters":
        print(json.dumps(slurm.list_clusters(status=args.status or None, mode=args.mode or None), indent=2))
        return 0

    if action == "probe":
        print(json.dumps(slurm.probe_cluster(args.cluster_id), indent=2))
        return 0

    if action == "sail":
        res = slurm.sail_voyage(
            args.spec,
            cluster_id=args.cluster_id or None,
            owner=args.owner or None,
            walltime_hours=args.hours,
            work_root=args.work_root,
            object_store_uri=args.object_store or "",
            poll_s=args.poll_seconds,
        )
        print(json.dumps(res, indent=2))
        return 0

    if action == "bridge":
        api_key = (args.api_key or os.environ.get("NOTHINGUP_API_KEY", "")).strip()
        agent = slurm.SlurmBridgeAgent(
            cluster_id=args.cluster_id,
            partition=args.partition,
            api_url=args.api_url,
            api_key=api_key,
            work_root=Path(args.work_root),
            poll_seconds=args.poll_seconds,
            drain_file=Path(args.drain_file) if args.drain_file else None,
            dry_run=args.dry_run,
        )
        return int(agent.run_forever(once=args.once))

    print(f"unknown slurm action {action!r}", file=sys.stderr)
    return 2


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


def _cmd_export(args: argparse.Namespace) -> int:
    """Export an Option C checkpoint to Hugging Face (`hf-gdn`), ~60 MB Q4 WebGPU (`webgpu-q4`), or both (`all`)."""
    import yaml
    from safetensors.torch import load_file

    from nothingup.kernel import export

    spec_path = Path(args.spec)
    raw = spec_path.read_text(encoding="utf-8")
    spec = json.loads(raw) if spec_path.suffix.lower() == ".json" else yaml.safe_load(raw)
    tensors = load_file(str(Path(args.weights)))
    weights = {k: v.detach().cpu().float().numpy() for k, v in tensors.items()}

    out_root = Path(args.out)
    emitted: dict[str, str] = {}
    if args.format in ("hf-gdn", "all"):
        hf_dir = out_root / "hf" if args.format == "all" else out_root
        export.export_hf_nothingup_gdn(
            spec,
            weights,
            hf_dir,
            dtype=args.dtype,
            model_name=args.model_name,
            repo_id=args.repo_id,
            licence=args.licence,
        )
        emitted["hf_gdn"] = str(hf_dir)
    if args.format in ("webgpu-q4", "all"):
        q4_dir = out_root / "webgpu-q4" if args.format == "all" else out_root
        export.export_webgpu_q4(spec, weights, q4_dir, group_size=export.qat_group_size(spec, args.group_size))
        emitted["webgpu_q4"] = str(q4_dir)
    print(json.dumps({"ok": True, "format": args.format, "outputs": emitted}, indent=2))
    return 0


def _cmd_flagship_gate(args: argparse.Namespace) -> int:
    """Evaluate a candidate 100M checkpoint metrics JSON against the flagship release gate."""
    from nothingup.eval.flagship_100m_gate import evaluate_flagship_100m_gate

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    verdict = evaluate_flagship_100m_gate(metrics)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["passed"] else 1


def _materialize_vast_ssh_keys() -> None:
    """Materialize container-injected Vast SSH keys from env vars into ~/.ssh with strict permissions."""
    import base64

    ssh_dir = Path.home() / ".ssh"
    priv_raw = (os.environ.get("VAST_SSH_PRIVATE_KEY") or "").strip()
    pub_raw = (os.environ.get("VAST_SSH_PUBLIC_KEY") or "").strip()
    if not priv_raw and not pub_raw:
        return
    ssh_dir.mkdir(parents=True, exist_ok=True)
    ssh_dir.chmod(0o700)
    if priv_raw:
        if "BEGIN " not in priv_raw and "\\n" not in priv_raw:
            try:
                decoded = base64.b64decode(priv_raw).decode("utf-8")
                if "BEGIN " in decoded:
                    priv_raw = decoded
            except Exception:  # noqa: BLE001
                pass
        priv_text = priv_raw.replace("\\n", "\n").rstrip() + "\n"
        priv_path = ssh_dir / "id_ed25519"
        priv_path.write_text(priv_text, encoding="utf-8")
        priv_path.chmod(0o600)
    if pub_raw and pub_raw.startswith(("ssh-", "ecdsa-", "sk-")):
        pub_path = ssh_dir / "id_ed25519.pub"
        pub_path.write_text(pub_raw.strip() + "\n", encoding="utf-8")
        pub_path.chmod(0o644)


def _cmd_charter(args: argparse.Namespace) -> int:
    """Hire, quote, attach, or audit Vast.ai GPU charters."""
    _materialize_vast_ssh_keys()
    import nothingup.corpus  # noqa: F401 - register corpus hooks on kernel.protocols
    import nothingup.eval  # noqa: F401 - register eval hooks on kernel.protocols
    import nothingup.viable  # noqa: F401 - register viable hooks on kernel.protocols
    from nothingup.viable.s1_operations import charter

    action = args.charter_cmd
    if action == "sail":
        from nothingup.viable.s1_operations.charter_poll import ended_well

        res = charter.sail(args.spec, gpu=args.gpu)
        print(json.dumps(res, indent=2, default=str))
        st = res.get("status")
        return 0 if (st == "finished" or ended_well(st)) else 1
    if action == "quote":
        res = charter.quote(args.spec, gpu=args.gpu)
        out = {
            "spec_name": (res.get("spec") or {}).get("name"),
            "run_id": (res.get("plan") or {}).get("run_id"),
            "quotes": res.get("quotes") or [],
        }
        print(json.dumps(out, indent=2, default=str))
        return 0
    if action == "launch":
        from nothingup.viable.charter_stages import launch

        res = launch(
            args.size,
            args.version,
            args.stage,
            args.variant,
            args.seed,
            queue=args.queue,
            said=args.said,
            gpu=args.gpu,
            cards=args.cards,
        )
        print(json.dumps({k: res.get(k) for k in ("run_id", "launch_id", "stage", "variant", "seed", "gpu", "cards", "spec_path", "queued")},
                         indent=2, default=str))
        return 0
    if action == "claims":
        from nothingup.viable.flagship_claims import export_claims

        res = export_claims(args.launch_id, args.path)
        print(json.dumps({k: res[k] for k in ("launch_id", "charter", "state")}, indent=2))
        return 1 if res["state"] == "disagrees" else 0
    if action == "release":
        from nothingup.viable.charter_release import ReleaseBlocked, run_flagship_release

        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8")) if args.metrics else None
        out_dir = Path(args.out) if args.out else Path("releases") / args.run_id
        try:
            res = run_flagship_release(
                args.run_id,
                args.ckpt,
                out_dir,
                metrics=metrics,
                dry_run=not args.publish,
            )
        except ReleaseBlocked as exc:
            print(json.dumps({"blocked": True, "error": str(exc), "failed_checks": exc.failed_checks}, indent=2))
            return 1
        print(json.dumps({"blocked": False, "passed": res["gate"]["passed"], "out_dir": str(out_dir)}, indent=2))
        return 0 if res["gate"]["passed"] else 1
    if action == "publish-checkpoint":
        from nothingup.viable.checkpoint_publish import (
            EmbargoActiveError,
            publish_checkpoint_branch,
        )

        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8")) if args.metrics else None
        out_dir = Path(args.out) if args.out else Path("releases/checkpoints") / args.revision
        try:
            res = publish_checkpoint_branch(
                revision=args.revision,
                out_dir=out_dir,
                ckpt_path=args.ckpt,
                run_id=args.run_id,
                step=args.step,
                repo_id=args.repo_id,
                use_ema=not args.no_ema,
                include_optimizer=bool(args.include_optimizer),
                stage_label=args.stage_label,
                charter_version=args.charter_version,
                metrics=metrics,
                tokenizer_path=args.tokenizer,
                push=bool(args.push),
                embargo_until=args.embargo_until,
                override_embargo=bool(args.override_embargo),
            )
        except EmbargoActiveError as exc:
            print(json.dumps({"blocked": True, "embargo": True, "error": str(exc)}, indent=2))
            return 2
        print(json.dumps(res, indent=2, default=str))
        return 0
    if action == "publish-checkpoints":
        from nothingup.viable.checkpoint_publish import (
            EmbargoActiveError,
            publish_checkpoint_series,
        )

        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if isinstance(entries, dict) and "checkpoints" in entries:
            entries = entries["checkpoints"]
        out_root = Path(args.out) if args.out else Path("releases/checkpoints")
        try:
            res = publish_checkpoint_series(
                entries,
                out_root,
                repo_id=args.repo_id,
                push=bool(args.push),
                embargo_until=args.embargo_until,
                override_embargo=bool(args.override_embargo),
            )
        except EmbargoActiveError as exc:
            print(json.dumps({"blocked": True, "embargo": True, "error": str(exc)}, indent=2))
            return 2
        print(json.dumps(res, indent=2, default=str))
        return 0
    if action == "import-locked":
        from nothingup.viable.charter_stages import import_locked_design

        res = import_locked_design(
            args.path, size=args.size, label=args.label, note=args.note, drop_unsupported=args.drop_unsupported
        )
        print(json.dumps(res, indent=2, default=str))
        return 0
    if action == "attach":
        res = charter.attach(args.target)
        print(json.dumps(res, indent=2, default=str))
        # a re-attached voyage that failed, or whose box was lost, used to exit 0: the coordinator reset its breaker and
        # raised no alert (16 December review). Non-zero says it ended badly, as a failed `sail` does by raising.
        from nothingup.viable.s1_operations.charter_poll import ended_well

        return 0 if ended_well(res.get("status")) else 1
    if action == "audit":
        # until 16 December this called `s3_control.charter.orphans`, which does not exist, and printed an empty list
        from nothingup.viable.s1_operations.vast import Vast, api_key, http_transport
        from nothingup.viable.s3star_audit import charter as s3star

        if getattr(args, "force", False) and not args.release_orphans:
            print("thorp charter audit: --force only goes with --release-orphans", file=sys.stderr)
            return 2
        # By default `--release-orphans` honours `not_yet_orphan` (a ship inside its deadline and grace, or too young to be a stray,
        # is left alone), as the sweep's own alerts say it will. `--force` is the person's say-so to release them anyway.
        res = s3star.audit(
            Vast(http_transport(api_key())),
            release_orphans=bool(args.release_orphans),
            force=bool(getattr(args, "force", False)),
            log=print,
        )
        print(json.dumps(res, indent=2, default=str))
        if res.get("held_back"):
            print(f"thorp charter audit: {len(res['held_back'])} instance(s) held back (listed above); --force releases them anyway, "
                  "which can destroy a voyage that is sound", file=sys.stderr)  # fmt: skip
        return 1 if res.get("release_errors") else 0
    return 1


def _cmd_db(args: argparse.Namespace) -> int:
    from nothingup.viable import policy_seed

    if args.db_cmd == "seed":
        res = policy_seed.seed_policies(args.file or None, dry_run=bool(args.dry_run))
        print(json.dumps(res, indent=2))
        return 0
    print(f"unknown db action: {args.db_cmd}", file=sys.stderr)
    return 2


def _cmd_coordinator(args: argparse.Namespace) -> int:
    """Run the S2 lane coordinator loop against Postgres (container or local daemon)."""
    import signal

    _materialize_vast_ssh_keys()
    import nothingup.corpus  # noqa: F401
    import nothingup.eval  # noqa: F401
    from nothingup.viable import store
    from nothingup.viable.s2_coordination import lanes
    from nothingup.viable.s2_coordination.notifier import alert

    why = store.ping()
    if why:
        print(f"[coordinator] Postgres is not answering: {why}", flush=True)
        return 1

    def _on_term(_signum, _frame):
        print("[coordinator] received SIGTERM; releasing leader lock and exiting cleanly", flush=True)
        raise SystemExit(0)

    old_term = signal.signal(signal.SIGTERM, _on_term)
    try:
        with lanes.one_coordinator():
            try:
                alert(f"coordinator up (pid {os.getpid()}{', --keep' if args.keep else ''})", notify=False)
                lanes.run(until_empty=not bool(args.keep), poll_s=float(args.poll_seconds))
            finally:
                # Only the coordinator that holds the leader lock may lapse the leases: a second one started in the same replica
                # (`az containerapp exec`, a rollout overlap) is refused above, and used to lapse the live coordinator's leases
                # on its way out, which deferred every ship at sea into `pending_reattach`.
                _lapse_leases_in_container()
    except lanes.AlreadyRunning as exc:
        print(f"[coordinator] {exc}", flush=True)
        return 1
    except SystemExit as exc:
        return int(exc.code or 0)
    finally:
        signal.signal(signal.SIGTERM, old_term)
    return 0


def _lapse_leases_in_container() -> None:
    """In a container the charters die with the coordinator (its exit takes the whole process tree), so their berth
    leases are lapsed here, at once, and the coordinator that follows takes their ships up again without waiting out
    the lease's time-to-live (audit finding 1). On a Mac, where a charter outlives the coordinator, nothing is lapsed."""
    if os.getpid() != 1 and not os.environ.get("CONTAINER_APP_NAME"):
        return
    try:
        from nothingup.viable.s2_coordination import leases

        if leases.available():
            n = leases.expire_host()
            print(f"[coordinator] container exiting: {n} berth lease(s) lapsed for the next coordinator to take up", flush=True)
    except Exception as e:  # noqa: BLE001 - the leases lapse by themselves in a few minutes
        print(f"[coordinator] could not lapse the berth leases ({e})", flush=True)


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

    s_smoke_vast = sub.add_parser(
        "smoke-vast",
        help="Run a 10-step end-to-end Vast.ai cloud canary (~$0.02-$0.04) exercising hire, sync, pass_trial, and megashards",
    )
    s_smoke_vast.add_argument("--spec", default="", help="Optional RunSpec YAML/JSON path (defaults to 100M GDN 25L 10-step canary)")
    s_smoke_vast.add_argument("--gpu", default="RTX 5090", help="Target GPU class (default: RTX 5090)")
    s_smoke_vast.add_argument("--micro-batch", type=int, default=None, help="Optional NOTHINGUP_MICRO_BATCH override (e.g. 131072 to test step-0 OOM backoff)")
    s_smoke_vast.add_argument("--dry-run", action="store_true", help="Print resolved canary spec & run_id without hiring a GPU")
    s_smoke_vast.add_argument("--json", action="store_true")
    s_smoke_vast.set_defaults(fn=_cmd_smoke_vast)

    s_caps = sub.add_parser("capabilities", help="Print the Factory capability contract JSON")
    s_caps.set_defaults(fn=_cmd_capabilities)

    s_spec = sub.add_parser(
        "spec",
        aliases=["spec-check"],
        help="Validate a RunSpec JSON/YAML and print its content-addressed run_id",
    )
    s_spec.add_argument("spec")
    s_spec.set_defaults(fn=_cmd_spec_check)

    s_train = sub.add_parser("train", help="Pretrain a model from a RunSpec (MLX on macOS, PyTorch on PC/Linux)")
    s_train.add_argument("spec")
    s_train.add_argument("--dry-run", action="store_true", help="Inspect & quote the RunSpec without training")
    s_train.set_defaults(fn=_cmd_train)

    s_exp = sub.add_parser("experiment", help="Plan or save a controlled multi-arm experiment")
    s_exp.add_argument("--axis", choices=sorted(EXPERIMENT_AXES.keys()), default="hull")
    s_exp.add_argument("--ship", default="ned-100m")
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

    s_hpc = sub.add_parser("hpc", help="Write batch scripts and offline bundles for NCI Gadi and Pawsey Setonix")
    s_hpc.add_argument("rest", nargs=argparse.REMAINDER)
    s_hpc.set_defaults(fn=_cmd_hpc)

    s_partner = sub.add_parser("partner", help="Provision and manage Data Centre partner organisations")
    s_partner_sub = s_partner.add_subparsers(dest="partner_cmd", required=True)
    s_pc = s_partner_sub.add_parser("create", help="Create a Data Centre partner org and send an admin invite")
    s_pc.add_argument("--name", required=True, help="Organisation display name, e.g. 'ResetData'")
    s_pc.add_argument("--slug", required=True, help="Unique URL slug, e.g. resetdata")
    s_pc.add_argument("--provider-id", default="", help="Linked governance provider_id, e.g. resetdata-mel")
    s_pc.add_argument("--admin-email", required=True, help="Initial org admin work email")
    s_pc.add_argument("--url", default="", help="Site base URL for invite link (defaults to SITE_URL)")
    s_pc.set_defaults(fn=_cmd_partner_create)

    from nothingup.viable.s1_operations import slurm

    s_slurm = sub.add_parser("slurm", help="Australian DC Slurm integration (Mode A push & Mode B outbound bridge)")
    s_slurm_sub = s_slurm.add_subparsers(dest="slurm_cmd", required=True)

    s_sc = s_slurm_sub.add_parser("config", help="Print copy-pasteable slurm.conf scavenger config, epilog & bridge commands")
    s_sc.add_argument("--operator", default="Australian Compute Partner")
    s_sc.add_argument("--cluster-id", default="au-dc-slurm-01")
    s_sc.add_argument("--facility", default="Sovereign AI Hall")
    s_sc.add_argument("--city", default="Melbourne")
    s_sc.add_argument("--state", default="VIC")
    s_sc.add_argument("--nodes", default="gpu-[001-032]")
    s_sc.add_argument("--prod-partition", default="production")
    s_sc.add_argument("--partition", default="nothingup-idle")
    s_sc.add_argument("--account", default="nothingup")
    s_sc.add_argument("--gpu-model", default="H100 SXM")
    s_sc.add_argument("--gpu-count", type=int, default=8)
    s_sc.add_argument("--grace-time", type=int, default=90)
    s_sc.add_argument("--container-runtime", choices=list(slurm.CONTAINER_RUNTIMES), default="pyxis")
    s_sc.add_argument("--nem-region", default="VIC1")
    s_sc.add_argument("--api-url", default="https://nothingup.org")
    s_sc.add_argument("--json", action="store_true")
    s_sc.set_defaults(fn=_cmd_slurm)

    s_sr = s_slurm_sub.add_parser("register", help="Register a Mode A (SSH/slurmrestd) or Mode B Slurm cluster")
    s_sr.add_argument("--cluster-id", required=True)
    s_sr.add_argument("--mode", choices=list(slurm.SLURM_MODES), default="mode_b_bridge")
    s_sr.add_argument("--operator", required=True)
    s_sr.add_argument("--facility", required=True)
    s_sr.add_argument("--gpu-model", required=True)
    s_sr.add_argument("--gpu-count", type=int, default=8)
    s_sr.add_argument("--vram-gb", type=int, default=80)
    s_sr.add_argument("--provider-id", default="au-dc")
    s_sr.add_argument("--org-id", default="")
    s_sr.add_argument("--city", default="Melbourne")
    s_sr.add_argument("--state", default="VIC")
    s_sr.add_argument("--login-host", default="")
    s_sr.add_argument("--ssh-port", type=int, default=22)
    s_sr.add_argument("--ssh-user", default="nothingup")
    s_sr.add_argument("--ssh-key", default="")
    s_sr.add_argument("--rest-url", default="")
    s_sr.add_argument("--rest-api-version", default=slurm.DEFAULT_REST_API_VERSION)
    s_sr.add_argument("--rest-token-env", default="")
    s_sr.add_argument("--slurm-user", default="nothingup")
    s_sr.add_argument("--partition", default="nothingup-idle")
    s_sr.add_argument("--account", default="nothingup")
    s_sr.add_argument("--qos", default="")
    s_sr.add_argument("--container-runtime", choices=list(slurm.CONTAINER_RUNTIMES), default="pyxis")
    s_sr.add_argument("--container-image", default=slurm.DEFAULT_CONTAINER_IMAGE)
    s_sr.add_argument("--grace-time", type=int, default=90)
    s_sr.add_argument("--max-walltime", type=float, default=12.0)
    s_sr.add_argument("--dph-aud", type=float, default=0.0)
    s_sr.add_argument("--pue", type=float, default=None)
    s_sr.add_argument("--object-store", default="")
    s_sr.add_argument("--nem-region", default="")
    s_sr.set_defaults(fn=_cmd_slurm)

    s_sl = s_slurm_sub.add_parser("clusters", help="List registered Australian DC Slurm clusters")
    s_sl.add_argument("--status", default="")
    s_sl.add_argument("--mode", default="")
    s_sl.set_defaults(fn=_cmd_slurm)

    s_sp = s_slurm_sub.add_parser("probe", help="Probe live idle GPU count on a Mode A Slurm cluster")
    s_sp.add_argument("cluster_id")
    s_sp.set_defaults(fn=_cmd_slurm)

    s_ss = s_slurm_sub.add_parser("sail", help="Submit and watch an au-only RunSpec on a Mode A Slurm cluster (or enqueue Mode B)")
    s_ss.add_argument("spec")
    s_ss.add_argument("--cluster-id", default="")
    s_ss.add_argument("--owner", default="")
    s_ss.add_argument("--hours", type=float, default=None)
    s_ss.add_argument("--work-root", default="/scratch/nothingup")
    s_ss.add_argument("--object-store", default="")
    s_ss.add_argument("--poll-seconds", type=float, default=30.0)
    s_ss.set_defaults(fn=_cmd_slurm)

    s_sb = s_slurm_sub.add_parser("bridge", help="Run the Mode B outbound-only DC Slurm bridge daemon (zero inbound ports)")
    s_sb.add_argument("--cluster-id", required=True)
    s_sb.add_argument("--partition", default="nothingup-idle")
    s_sb.add_argument("--api-url", default="https://nothingup.org")
    s_sb.add_argument("--api-key", default="", help="Partner nu_live_ API key (defaults to NOTHINGUP_API_KEY env var)")
    s_sb.add_argument("--work-root", default="/scratch/nothingup")
    s_sb.add_argument("--poll-seconds", type=float, default=30.0)
    s_sb.add_argument("--drain-file", default="", help="Optional path; when file exists, bridge pauses leasing and reports draining")
    s_sb.add_argument("--once", action="store_true", help="Run a single poll/heartbeat/lease cycle and exit")
    s_sb.add_argument("--dry-run", action="store_true", help="Stage scripts locally without calling sbatch")
    s_sb.set_defaults(fn=_cmd_slurm)

    s_lib = sub.add_parser("library", help="Manage the Library wing/room/bookcase tree and document placement")
    s_lib_sub = s_lib.add_subparsers(dest="library_cmd", required=True)
    for name, help_text in (
        ("check", "Validate tree structure and placement/classifier rules (no DB required)"),
        ("seed", "Upsert the 5 wings, 25 rooms, and bookcases into Postgres"),
        ("place", "Apply source, Dolma topic, Common Corpus title, and collection placement rules"),
        ("classify", "Run literature, history, and multi-subject awaiting title classifiers"),
        ("coverage", "Report placed vs. unplaced documents and characters by source"),
    ):
        sp_lib = s_lib_sub.add_parser(name, help=help_text)
        sp_lib.set_defaults(fn=_cmd_library)
    s_lib_ref = s_lib_sub.add_parser("refresh", help="Refresh the library.bookcase_books materialized view")
    s_lib_ref.add_argument("--blocking", action="store_true", help="Refresh without CONCURRENTLY (needed on first populate)")
    s_lib_ref.set_defaults(fn=_cmd_library)
    s_lib_sync = s_lib_sub.add_parser("sync", help="Seed, place, classify, refresh bookcase_books, and print coverage")
    s_lib_sync.add_argument("--blocking", action="store_true", help="Refresh without CONCURRENTLY")
    s_lib_sync.set_defaults(fn=_cmd_library)

    s_lib_repack = s_lib_sub.add_parser(
        "repack",
        help="Topic-shard and re-pack packed multi-subject volumes into room-aligned ~4M-char volumes",
    )
    s_lib_repack.add_argument("--source", default="", help="Single packed source key (e.g. wikipedia-en-2026)")
    s_lib_repack.add_argument("--all", action="store_true", help="Re-pack all packed multi-subject sources (smallest first)")
    s_lib_repack.add_argument("--backend", choices=["auto", "weborganizer", "lexical"], default="auto")
    s_lib_repack.add_argument("--batch-size", type=int, default=32)
    s_lib_repack.add_argument("--limit", type=int, default=None, help="Max input volumes per source")
    s_lib_repack.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Commit Parquet + Postgres + pruning every N input volumes (checkpointed & resumable)",
    )
    s_lib_repack.add_argument("--local-dir", default="", help="Optional local texts dir instead of cloud Parquet")
    s_lib_repack.add_argument("--dry-run", action="store_true", help="Classify and report topic counts without writing")
    s_lib_repack.add_argument(
        "--prune-unreferenced",
        action="store_true",
        help="Delete legacy mixed volumes not referenced by any run, tokeniser, or eval deck",
    )
    s_lib_repack.add_argument("--no-refresh", action="store_true", help="Skip refreshing library.bookcase_books after each source")
    s_lib_repack.set_defaults(fn=_cmd_library)

    s_exp_out = sub.add_parser("export", help="Export an Option C checkpoint to HF Transformers and/or ~60 MB Q4 WebGPU bundle")
    s_exp_out.add_argument("--spec", required=True, help="Path to RunSpec JSON or YAML")
    s_exp_out.add_argument("--weights", required=True, help="Path to model.safetensors checkpoint")
    s_exp_out.add_argument("--out", required=True, help="Output directory")
    s_exp_out.add_argument("--format", choices=["hf-gdn", "webgpu-q4", "all"], default="all")
    s_exp_out.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    s_exp_out.add_argument("--group-size", type=int, default=None, help="default: the spec's QAT group size, else 32")
    s_exp_out.add_argument("--model-name", default="Nothing Up 100M (Option C)")
    s_exp_out.add_argument("--repo-id", default="NothingUp/NothingUp-100M")
    s_exp_out.add_argument("--licence", default="apache-2.0")
    s_exp_out.set_defaults(fn=_cmd_export)

    s_gate = sub.add_parser("flagship-gate", help="Evaluate a candidate 100M metrics JSON against the flagship release gate")
    s_gate.add_argument("--metrics", required=True, help="Path to benchmark metrics JSON")
    s_gate.set_defaults(fn=_cmd_flagship_gate)

    s_charter = sub.add_parser("charter", help="Hire, quote, attach, or audit Vast.ai GPU charters")
    s_charter_sub = s_charter.add_subparsers(dest="charter_cmd", required=True)
    s_cs = s_charter_sub.add_parser("sail", help="Hire a Vast.ai GPU, run a RunSpec, bring checkpoints home, and release")
    s_cs.add_argument("spec", help="Spec path or fleet.run_specs payload name")
    s_cs.add_argument("--gpu", default=None, help="Optional GPU class override (e.g. 'RTX 5090')")
    s_cs.set_defaults(fn=_cmd_charter)
    s_cq = s_charter_sub.add_parser("quote", help="Quote Vast.ai GPU offers for a RunSpec without hiring")
    s_cq.add_argument("spec", help="Spec path or fleet.run_specs payload name")
    s_cq.add_argument("--gpu", default=None)
    s_cq.set_defaults(fn=_cmd_charter)
    s_ca = s_charter_sub.add_parser("attach", help="Attach to an already-hired Vast.ai instance")
    s_ca.add_argument("target", help="Run ID, instance ID, or name")
    s_ca.set_defaults(fn=_cmd_charter)
    s_cau = s_charter_sub.add_parser("audit", help="Audit active Vast.ai hires for orphans")
    s_cau.add_argument("--release-orphans", action="store_true",
                       help="release the instances no charter is sailing, once they are past their deadline and grace")  # fmt: skip
    s_cau.add_argument("--force", action="store_true",
                       help="with --release-orphans: release them even inside their deadline or when too young to be sure they are strays")  # fmt: skip
    s_cau.set_defaults(fn=_cmd_charter)
    s_cl = s_charter_sub.add_parser(
        "launch", help="Create an immutable launch row from a charter version and stage"
    )
    s_cl.add_argument("size", help="Charter size key, e.g. 100m")
    s_cl.add_argument("version", type=int)
    s_cl.add_argument("stage", type=int)
    s_cl.add_argument("--variant", default="base")
    s_cl.add_argument("--seed", type=int, default=None)
    s_cl.add_argument("--gpu", default=None, help='the card class to hire, e.g. "RTX 5090" (default: stage hardware profile)')
    s_cl.add_argument("--cards", type=int, default=None, help="how many cards (default: stage hardware profile)")
    s_cl.add_argument("--queue", action="store_true", help="Queue the generated spec")
    s_cl.add_argument("--said", default=None, help="Justin's words authorising the queue edit")
    s_cl.set_defaults(fn=_cmd_charter)
    s_ci = s_charter_sub.add_parser(
        "import-locked", help="Import a LOCKED flagship JSON as a new draft charter version"
    )
    s_ci.add_argument("path")
    s_ci.add_argument("--size", default="100m")
    s_ci.add_argument("--label", default=None)
    s_ci.add_argument("--note", default="")
    s_ci.add_argument(
        "--keep-unsupported",
        dest="drop_unsupported",
        action="store_false",
        help="keep phase settings the data path would discard (they then block the launch) instead of removing them",
    )
    s_ci.set_defaults(fn=_cmd_charter)

    s_cm = s_charter_sub.add_parser("claims", help="Write the page's claims for a launch row, read from Postgres")
    s_cm.add_argument("launch_id")
    s_cm.add_argument("path", help="e.g. nothingup-site/src/data/flagship-claims.json")
    s_cm.set_defaults(fn=_cmd_charter)

    s_cr = s_charter_sub.add_parser(
        "release", help="Export HF + Q4 WebGPU bundles, run the 10-lantern release gate, and write MODEL_CARD.md"
    )
    s_cr.add_argument("run_id")
    s_cr.add_argument("--ckpt", required=True, help="Checkpoint directory or model.safetensors path")
    s_cr.add_argument("--out", default=None, help="Output directory (defaults to releases/<run_id>)")
    s_cr.add_argument("--metrics", default=None, help="Optional JSON file of evaluated gate metrics")
    s_cr.add_argument("--publish", action="store_true", help="Disable dry-run and hard-gate publishing on all 10 lanterns")
    s_cr.set_defaults(fn=_cmd_charter)

    s_cpc = s_charter_sub.add_parser(
        "publish-checkpoint",
        help="Export (and post-embargo push) one intermediate checkpoint as a Hugging Face Git revision",
    )
    s_cpc.add_argument("--revision", required=True, help="Target Hugging Face Git branch/revision (e.g. stage1-40b-ema)")
    s_cpc.add_argument("--ckpt", default=None, help="Local checkpoint directory or safetensors path")
    s_cpc.add_argument("--run-id", default=None, help="Object-store run_id when pulling instead of using --ckpt")
    s_cpc.add_argument("--step", type=int, default=None, help="Checkpoint step number when pulling by --run-id")
    s_cpc.add_argument("--repo-id", default="nothing-up/ned-kelly-100m", help="Target Hugging Face model repo ID")
    s_cpc.add_argument("--out", default=None, help="Output export directory (default: releases/checkpoints/<revision>)")
    s_cpc.add_argument("--tokenizer", default=None, help="Optional tokenizer directory containing tokenizer.json")
    s_cpc.add_argument("--metrics", default=None, help="Optional JSON file of verified metrics to embed in README.md")
    s_cpc.add_argument("--stage-label", default=None, help="Human-readable stage label for the revision card")
    s_cpc.add_argument("--charter-version", type=int, default=10, help="Charter version (default: 10)")
    s_cpc.add_argument("--no-ema", action="store_true", help="Export raw model.safetensors instead of ema.safetensors")
    s_cpc.add_argument("--include-optimizer", action="store_true", help="Also copy optimizer.safetensors into nothingup/")
    s_cpc.add_argument("--push", action="store_true", help="Push branch to Hugging Face (default: local dry-run export)")
    s_cpc.add_argument("--embargo-until", default="2027-01-06", help="Press embargo cutoff ISO date (default: 2027-01-06)")
    s_cpc.add_argument("--override-embargo", action="store_true", help="Override active press embargo check")
    s_cpc.set_defaults(fn=_cmd_charter)

    s_cpcs = s_charter_sub.add_parser(
        "publish-checkpoints",
        help="Batch-export (and post-embargo push) a manifest of intermediate checkpoints to HF revisions",
    )
    s_cpcs.add_argument("manifest", help="JSON manifest file listing checkpoints with revision + ckpt_path or run_id/step")
    s_cpcs.add_argument("--repo-id", default="nothing-up/ned-kelly-100m", help="Target Hugging Face model repo ID")
    s_cpcs.add_argument("--out", default=None, help="Output root directory (default: releases/checkpoints)")
    s_cpcs.add_argument("--push", action="store_true", help="Push all branches to Hugging Face (default: local dry-run)")
    s_cpcs.add_argument("--embargo-until", default="2027-01-06", help="Press embargo cutoff ISO date (default: 2027-01-06)")
    s_cpcs.add_argument("--override-embargo", action="store_true", help="Override active press embargo check")
    s_cpcs.set_defaults(fn=_cmd_charter)

    s_db = sub.add_parser("db", help="Declarative database seed operations")
    s_db_sub = s_db.add_subparsers(dest="db_cmd", required=True)
    s_db_seed = s_db_sub.add_parser("seed", help="Idempotently upsert policy statements from YAML/JSON")
    s_db_seed.add_argument("--file", default="", help="Path to YAML/JSON policy seed file (defaults to policies.yaml)")
    s_db_seed.add_argument("--dry-run", action="store_true", help="Validate and report planned upserts without writing")
    s_db_seed.set_defaults(fn=_cmd_db)

    s_coord = sub.add_parser("coordinator", help="Run the S2 queue coordinator daemon against Postgres")
    s_coord.add_argument("--keep", action="store_true", help="Stay running when the queue drains (daemon mode)")
    s_coord.add_argument("--poll-seconds", type=float, default=30.0, help="Queue poll interval in seconds")
    s_coord.set_defaults(fn=_cmd_coordinator)

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "login":
        from nothingup.app.dash import auth

        return int(auth.main(raw_argv[1:]))
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
