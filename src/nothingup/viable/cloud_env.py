"""Shared cloud environment bootstrap and logging helpers for CLI gather/export scripts.

Centralizes the Azure Container App secret lookup (`NOTHINGUP_PG`), Azure Storage account bootstrap
(`NOTHINGUP_LIBRARY_PRIVATE` / `AZURE_STORAGE_CONNECTION_STRING`), optional runs SAS lookup,
external data-volume default (`NOTHINGUP_DATA`), and thread-safe script logging.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

DEFAULT_DATA_DIR = Path("/Volumes/Thorp/thorp-data")
DEFAULT_AZURE_APP = "thorp-dash"
DEFAULT_AZURE_RG = "rg-nothingup-aue"
DEFAULT_PG_SECRET_NAME = "thorp-pg"
DEFAULT_LIBRARY_ACCOUNT = "stnothinguplibrary"
DEFAULT_LIBRARY_PRIVATE_URI = "az://library-private"
DEFAULT_RUNS_SAS_SECRET = "azure-runs-sas"

_LOG_LOCK = threading.Lock()


def default_data_dir() -> Path:
    """Resolve `NOTHINGUP_DATA`, falling back to `/Volumes/Thorp/thorp-data` when mounted."""
    configured = os.environ.get("NOTHINGUP_DATA", "").strip()
    if configured:
        return Path(configured)
    if DEFAULT_DATA_DIR.is_dir():
        os.environ["NOTHINGUP_DATA"] = str(DEFAULT_DATA_DIR)
        return DEFAULT_DATA_DIR
    return Path.cwd()


def make_script_logger(name: str, log_path: Path | str) -> Callable[[str], None]:
    """Create a thread-safe timestamped logger writing to stdout and appending to `log_path`."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"[{name}] " if name else ""

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {prefix}{msg}"
        with _LOG_LOCK:
            print(line, flush=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    return log


def _az_containerapp_secret(
    *,
    app_name: str,
    resource_group: str,
    secret_name: str,
    timeout: int,
) -> str:
    az = shutil.which("az")
    if not az:
        raise RuntimeError(f"Azure CLI (`az`) is not available to load secret {app_name}/{secret_name}.")
    raw = subprocess.check_output(
        [
            az,
            "containerapp",
            "secret",
            "show",
            "-n",
            app_name,
            "-g",
            resource_group,
            "--secret-name",
            secret_name,
            "-o",
            "json",
        ],
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )
    value = str(json.loads(raw).get("value") or "")
    if not value:
        raise RuntimeError(f"Azure secret {app_name}/{secret_name} was empty.")
    return value


def ensure_pg_env(
    app_name: str | None = None,
    resource_group: str | None = None,
    secret_name: str | None = None,
    *,
    log: Callable[[str], None] | None = None,
    required: bool = False,
    timeout: int = 30,
) -> str:
    """Resolve `NOTHINGUP_PG` from the environment or an Azure Container App secret.

    Precedence:
      1. `NOTHINGUP_PG` / `THORP_PG` already set in `os.environ`.
      2. Azure secret resolved from explicit args, or `NOTHINGUP_AZURE_APP` / `NOTHINGUP_AZURE_RG` /
         `NOTHINGUP_PG_SECRET_NAME` (defaulting to `thorp-dash` / `rg-nothingup-aue` / `thorp-pg`).
    """
    existing = os.environ.get("NOTHINGUP_PG") or os.environ.get("THORP_PG") or ""
    if existing:
        return existing

    app = app_name or os.environ.get("NOTHINGUP_AZURE_APP") or DEFAULT_AZURE_APP
    rg = resource_group or os.environ.get("NOTHINGUP_AZURE_RG") or DEFAULT_AZURE_RG
    sec = secret_name or os.environ.get("NOTHINGUP_PG_SECRET_NAME") or DEFAULT_PG_SECRET_NAME
    try:
        pg = _az_containerapp_secret(app_name=app, resource_group=rg, secret_name=sec, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        if required:
            raise RuntimeError(f"NOTHINGUP_PG is unset and could not load {app}/{sec}: {exc}") from exc
        if log is not None:
            log(f"Note: could not load NOTHINGUP_PG via az CLI ({exc}); falling back to configured store.")
        return ""
    os.environ["NOTHINGUP_PG"] = pg
    if log is not None:
        log(f"Loaded NOTHINGUP_PG from Azure Container App secret ({app}/{sec}).")
    return pg


def ensure_library_private_env(
    account_name: str | None = None,
    resource_group: str | None = None,
    *,
    store_uri: str | None = None,
    log: Callable[[str], None] | None = None,
    required: bool = True,
    timeout: int = 30,
) -> str:
    """Ensure `NOTHINGUP_LIBRARY_PRIVATE` and Azure Blob storage credentials are populated."""
    if store_uri:
        os.environ["NOTHINGUP_LIBRARY_PRIVATE"] = store_uri
    else:
        os.environ.setdefault("NOTHINGUP_LIBRARY_PRIVATE", DEFAULT_LIBRARY_PRIVATE_URI)

    existing = os.environ.get("AZURE_STORAGE_CONNECTION_STRING") or os.environ.get("AZURE_STORAGE_ACCOUNT_URL") or ""
    if existing:
        return existing

    account = account_name or os.environ.get("NOTHINGUP_LIBRARY_ACCOUNT") or DEFAULT_LIBRARY_ACCOUNT
    rg = resource_group or os.environ.get("NOTHINGUP_AZURE_RG") or DEFAULT_AZURE_RG
    az = shutil.which("az")
    if not az:
        msg = "AZURE_STORAGE_CONNECTION_STRING is unset and `az` CLI is not available."
        if required:
            raise RuntimeError(msg)
        if log is not None:
            log(f"Note: {msg}")
        return ""
    try:
        raw = subprocess.check_output(
            [
                az,
                "storage",
                "account",
                "show-connection-string",
                "-n",
                account,
                "-g",
                rg,
                "-o",
                "json",
            ],
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        conn = str(json.loads(raw).get("connectionString") or "")
        if not conn:
            raise RuntimeError(f"Azure storage connection string for {account} was empty.")
    except Exception as exc:  # noqa: BLE001
        if required:
            raise RuntimeError(f"Could not load Azure connection string for {account}: {exc}") from exc
        if log is not None:
            log(f"Note: could not load AZURE_STORAGE_CONNECTION_STRING via az CLI ({exc}).")
        return ""
    os.environ["AZURE_STORAGE_CONNECTION_STRING"] = conn
    if log is not None:
        log(f"Loaded AZURE_STORAGE_CONNECTION_STRING for {account}.")
    return conn


def ensure_azure_runs_sas(
    app_name: str | None = None,
    resource_group: str | None = None,
    secret_name: str | None = None,
    *,
    env_var: str = "NOTHINGUP_AZURE_RUNS_SAS",
    log: Callable[[str], None] | None = None,
    required: bool = False,
    timeout: int = 30,
) -> str:
    """Resolve the Azure runs SAS URL/token from env or Azure Container App secrets."""
    existing = os.environ.get(env_var, "")
    if existing:
        return existing

    app = app_name or os.environ.get("NOTHINGUP_AZURE_APP") or DEFAULT_AZURE_APP
    rg = resource_group or os.environ.get("NOTHINGUP_AZURE_RG") or DEFAULT_AZURE_RG
    sec = secret_name or os.environ.get("NOTHINGUP_RUNS_SAS_SECRET") or DEFAULT_RUNS_SAS_SECRET
    try:
        sas = _az_containerapp_secret(app_name=app, resource_group=rg, secret_name=sec, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        if required:
            raise RuntimeError(f"{env_var} is unset and could not load {app}/{sec}: {exc}") from exc
        if log is not None:
            log(f"Note: could not load {env_var} via az CLI ({exc}).")
        return ""
    os.environ[env_var] = sas
    if log is not None:
        log(f"Loaded {env_var} from Azure Container App secret ({app}/{sec}).")
    return sas
