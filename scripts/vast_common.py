#!/usr/bin/env python3
"""Shared, dependency-free helpers for Vast.ai GPU experiments."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_PATH = ROOT / "build" / "vast" / "instance.json"
DEFAULT_REMOTE_ROOT = "/puffertank/puffer"
DEFAULT_IMAGE = "pufferai/puffertank:4.0"


def state_path(value: str | None = None) -> Path:
    configured = value or os.environ.get("VAST_STATE")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_STATE_PATH


def shell_join(args: Iterable[object]) -> str:
    return shlex.join([str(arg) for arg in args])


def run(
    args: list[str],
    *,
    capture: bool = False,
    check: bool = True,
    cwd: Path = ROOT,
    announce: bool = True,
) -> subprocess.CompletedProcess[str]:
    if announce:
        print(f"+ {shell_join(args)}", file=sys.stderr, flush=True)
    result = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        check=False,
    )
    if check and result.returncode != 0:
        if capture:
            if result.stdout:
                print(result.stdout, file=sys.stderr, end="")
            if result.stderr:
                print(result.stderr, file=sys.stderr, end="")
        raise subprocess.CalledProcessError(
            result.returncode, args, result.stdout, result.stderr
        )
    return result


def vast_command(*args: str) -> list[str]:
    return ["vastai", *args]


def vast_json(*args: str, check: bool = True) -> Any:
    result = run(vast_command(*args, "--raw"), capture=True, check=check)
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Vast returned non-JSON output: {text[:500]}") from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_state(
    path: Path,
    *,
    require_active: bool = True,
    require_ssh: bool = True,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Vast state not found at {path}. Run scripts/rent_vast.py first."
        )
    payload = json.loads(path.read_text())
    required = {"instance_id"}
    if require_ssh:
        required.update({"ssh_host", "ssh_port", "ssh_key", "remote_root"})
    missing = sorted(required.difference(payload))
    if missing:
        raise RuntimeError(f"Malformed Vast state {path}: missing {', '.join(missing)}")
    if require_active and payload.get("status") == "destroyed":
        raise RuntimeError(f"Vast instance {payload['instance_id']} is already destroyed")
    return payload


def normalize_instance(payload: Any) -> dict[str, Any]:
    if isinstance(payload, list):
        if not payload:
            return {}
        payload = payload[0]
    if not isinstance(payload, dict):
        return {}
    return payload


def instance_endpoint(payload: dict[str, Any]) -> tuple[str | None, int | None]:
    host = payload.get("ssh_host") or payload.get("public_ipaddr")
    raw_port = payload.get("ssh_port")
    if raw_port is None and isinstance(payload.get("ports"), dict):
        candidates = payload["ports"].get("22/tcp") or []
        if candidates:
            raw_port = candidates[0].get("HostPort")
    try:
        port = int(raw_port) if raw_port is not None else None
    except (TypeError, ValueError):
        port = None
    return (str(host) if host else None, port)


def ssh_base(state: dict[str, Any], *, connect_timeout: int = 15) -> list[str]:
    key = str(Path(state["ssh_key"]).expanduser())
    return [
        "ssh",
        "-i",
        key,
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ServerAliveInterval=15",
        "-p",
        str(state["ssh_port"]),
    ]


def ssh_target(state: dict[str, Any]) -> str:
    return f"{state.get('ssh_user', 'root')}@{state['ssh_host']}"


def ssh_run(
    state: dict[str, Any],
    remote_command: str,
    *,
    capture: bool = False,
    check: bool = True,
    announce: bool = True,
) -> subprocess.CompletedProcess[str]:
    return run(
        [*ssh_base(state), ssh_target(state), remote_command],
        capture=capture,
        check=check,
        announce=announce,
    )


def wait_for_ssh(state: dict[str, Any], timeout: int = 600) -> None:
    deadline = None if timeout == 0 else time.monotonic() + timeout
    last_error = ""
    while deadline is None or time.monotonic() < deadline:
        result = ssh_run(state, "true", capture=True, check=False, announce=False)
        if result.returncode == 0:
            return
        last_error = (result.stderr or result.stdout or "SSH unavailable").strip()
        time.sleep(5)
    raise TimeoutError(
        f"SSH did not become ready within {timeout}s for instance "
        f"{state['instance_id']}: {last_error[-300:]}"
    )


def infer_arch(offer: dict[str, Any]) -> str:
    compute_cap = int(offer.get("compute_cap") or 0)
    if compute_cap >= 100:
        return f"sm_{compute_cap // 10}"
    gpu_name = str(offer.get("gpu_name", ""))
    known = {"RTX 5090": "sm_120", "RTX 4090": "sm_89", "RTX 3090": "sm_86"}
    if gpu_name in known:
        return known[gpu_name]
    raise RuntimeError(
        f"Cannot infer NVCC architecture for {gpu_name!r}; pass --arch explicitly"
    )
