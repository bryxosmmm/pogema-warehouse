#!/usr/bin/env python3
"""Capture PufferLib's flushed non-TTY dashboard for a native Tern block."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STATS = ("Env", "Params", "Steps", "SPS", "Epoch", "Uptime", "To go")
PERF = ("Evaluate", "  Model", "  Env", "  Copy", "Train", "  Model", "  Misc")
LOSSES = ("Losses", "policy", "value", "entropy", "old_kl", "kl", "clipfrac")
HEADER = re.compile(r"PufferLib\s+(\S+).*GPU:\s*(\S+)\s+VRAM:\s*(\S+)\s+RAM:\s*(\S+)")


def parse_frame(lines: list[str]) -> dict:
    """Read exactly the displayed values, including blank (unavailable) losses."""
    header = HEADER.search(lines[1]) if len(lines) >= 12 else None
    if not header or len(lines) > 27:
        raise ValueError("Unsupported PufferLib dashboard header or frame size")
    stats, perf, losses, env = [], [], [], []
    for i, row in enumerate(lines[3:10]):
        if (len(row) != 80 or row[0] != "│" or row[-1] != "│"
                or row[2:11].strip() != STATS[i]
                or row[29:41].strip() != PERF[i].strip()
                or row[57:67].strip() != LOSSES[i]):
            raise ValueError("Unsupported PufferLib dashboard column layout")
        stats.append([STATS[i], row[12:25].strip()])
        perf.append([PERF[i], row[42:48].strip(), row[49:53].strip()])
        losses.append([LOSSES[i], row[68:75].strip()])
    for row in lines[11:-1]:
        if len(row) != 80 or row[0] != "│" or row[-1] != "│":
            raise ValueError("Unsupported PufferLib environment metric layout")
        for start in (2, 40):
            key, value = row[start:start + 25].strip(), row[start + 26:start + 35].strip()
            if key:
                env.append([key, value])
    return {
        "version": header[1],
        "util": [["GPU", header[2]], ["VRAM", header[3]], ["RAM", header[4]]],
        "stats": stats, "perf": perf, "losses": losses, "env": env,
    }


class Capture:
    def __init__(self, output: Path):
        self.output = output
        self.frame: list[str] | None = None
        self.payload = {"kind": "puffer-dashboard", "schema": 1, "status": "starting",
                        "updated_at": time.time(), "dashboard": None, "error": None}

    def publish(self) -> None:
        # Readers see either complete snapshot; never half-written JSON.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.output.parent,
                                         prefix=self.output.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(self.payload, stream, ensure_ascii=False)
                stream.write("\n")
                stream.close()
                temporary.replace(self.output)
            finally:
                temporary.unlink(missing_ok=True)

    def line(self, line: str) -> bool:
        text = line.rstrip("\r\n")
        if text.startswith("╭"):
            self.frame = [text]
            return True
        if self.frame is None:
            return False
        self.frame.append(text)
        if text.startswith("╰"):
            try:
                self.payload["dashboard"] = parse_frame(self.frame)
                self.payload["error"] = None
            except ValueError as error:
                self.payload["error"] = str(error)
            self.payload.update(status="running", updated_at=time.time())
            self.publish()
            self.frame = None
        elif len(self.frame) > 27 or not text.startswith("│"):
            self.frame = None
            self.payload["error"] = "Incomplete or interrupted dashboard; see the raw log"
            self.publish()
            return False
        return True


def new_capture(path: Path) -> Capture:
    if path.suffix != ".pufferdash":
        raise ValueError("Dashboard output must end in .pufferdash")
    output = path.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    capture = Capture(output)
    capture.publish()
    return capture


def run_trainer(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("run requires -- ./puffer train [options]")
    capture = new_capture(args.output)
    output = capture.output
    child = None
    old_handlers = {}
    try:
        with output.with_suffix(output.suffix + ".log").open("x", encoding="utf-8") as log:
            print(f"Dashboard: {output}", flush=True)
            child = subprocess.Popen(command, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", errors="replace", start_new_session=True)

            def forward(signum, _frame):
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    pass

            for signum in (signal.SIGINT, signal.SIGTERM):
                old_handlers[signum] = signal.signal(signum, forward)
            for line in child.stdout:
                log.write(line)
                log.flush()
                if not capture.line(line):
                    print(line, end="", flush=True)
            code = child.wait()
            capture.payload["status"] = "finished" if code == 0 else "failed"
            capture.payload["exit_code"] = code if code >= 0 else 128 - code
            if capture.frame is not None:
                capture.payload["error"] = "Trainer exited during an incomplete dashboard; see the raw log"
            elif capture.payload["dashboard"] is None and not capture.payload["error"]:
                capture.payload["error"] = "Trainer exited before emitting a full PufferLib dashboard"
            capture.publish()
            return capture.payload["exit_code"]
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        capture.payload.update(status="failed", error=str(error))
        capture.publish()
        raise
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


# This runs beside the snapshot, not beside the GPU trainer process. Closing the
# SSH viewer terminates only this reader, never training. No remote Tern required.
REMOTE_STREAM = """
import json, sys, time
last = None
while True:
    with open(sys.argv[1], encoding="utf-8") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise SystemExit("Dashboard snapshot exceeds 64 KiB")
    snapshot = json.loads(raw)
    if raw != last:
        print(json.dumps(snapshot), flush=True)
        last = raw
    if snapshot.get("status") in ("finished", "failed"):
        break
    time.sleep(0.2)
"""


def stream_remote(args: argparse.Namespace, capture: Capture) -> int:
    import shlex

    argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "-p", str(args.port)]
    if args.identity:
        argv.extend(["-i", str(args.identity.expanduser()), "-o", "IdentitiesOnly=yes"])
    argv.extend(["--", args.host, shlex.join(["python3", "-u", "-c", REMOTE_STREAM, args.remote])])
    child = None
    handlers = {}

    def interrupt(signum, _frame):
        raise InterruptedError(signum)

    try:
        print(f"Dashboard: {capture.output}", flush=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, interrupt)
        child = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True,
                                 encoding="utf-8", start_new_session=True)
        for line in child.stdout:
            payload = json.loads(line)
            if (not isinstance(payload, dict) or payload.get("kind") != "puffer-dashboard"
                    or payload.get("schema") != 1):
                raise ValueError("Remote file is not a PufferLib dashboard snapshot")
            capture.payload = payload
            capture.publish()
        code = child.wait()
        if code != 0 or capture.payload["status"] not in ("finished", "failed"):
            raise RuntimeError(f"SSH reader exited {code}; training may still be running remotely")
        return capture.payload.get("exit_code", 0)
    except (OSError, ValueError, KeyError, RuntimeError, KeyboardInterrupt) as error:
        capture.payload.update(status="disconnected",
                               error=f"SSH viewer disconnected: {error}. This viewer does not stop remote training.")
        capture.publish()
        if isinstance(error, InterruptedError):
            return 128 + error.args[0]
        if isinstance(error, KeyboardInterrupt):
            return 130
        print(capture.payload["error"], file=sys.stderr)
        return 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def follow(args: argparse.Namespace) -> int:
    return stream_remote(args, new_capture(args.output))


def watch(args: argparse.Namespace) -> int:
    """Own one SSH observer for a job-scoped, reusable local dashboard cache."""
    import fcntl

    if args.output.suffix != ".pufferdash":
        raise ValueError("Dashboard output must end in .pufferdash")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0  # Another pane or window already owns this job's observer.
        capture = Capture(output)
        if output.exists():
            with output.open(encoding="utf-8") as stream:
                capture.payload = json.load(stream)
            if (capture.payload.get("kind") != "puffer-dashboard"
                    or capture.payload.get("schema") != 1):
                raise ValueError("Managed cache is not a PufferLib dashboard snapshot")
            if capture.payload.get("status") in ("finished", "failed"):
                return capture.payload.get("exit_code", 0)
        capture.payload.update(status="starting", error=None)
        capture.publish()
        return stream_remote(args, capture)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    run = commands.add_parser("run", help="Run the unmodified trainer and capture its dashboard")
    run.add_argument("output", type=Path, help="New .pufferdash snapshot")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- ./puffer train [options]")
    for name, help_text in (
        ("follow", "Watch a remote snapshot into a new local file over SSH"),
        ("watch", "Attach an idempotent observer to a managed local dashboard cache"),
    ):
        attach = commands.add_parser(name, help=help_text)
        attach.add_argument("host", help="SSH destination or ~/.ssh/config alias")
        attach.add_argument("remote", help="Absolute snapshot path on the training host")
        attach.add_argument("output", type=Path, help="Local .pufferdash snapshot")
        attach.add_argument("--port", type=int, default=22)
        attach.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        return run_trainer(args, parser)
    return watch(args) if args.mode == "watch" else follow(args)


if __name__ == "__main__":
    sys.exit(main())
