#!/usr/bin/env python3
"""Destroy the saved Vast.ai instance and retain an auditable destroyed state."""

from __future__ import annotations

import argparse
import time

from vast_common import load_state, run, state_path, vast_command, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state")
    parser.add_argument("--instance-id", type=int, help="Override the ID stored in state")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    path = state_path(args.state)
    if path.is_file():
        state = load_state(path, require_active=False, require_ssh=False)
    elif args.instance_id is not None:
        state = {"instance_id": args.instance_id}
    else:
        raise FileNotFoundError(
            f"Vast state not found at {path}; pass --instance-id to destroy an untracked instance"
        )
    instance_id = args.instance_id or int(state["instance_id"])
    if state.get("status") == "destroyed" and args.instance_id is None:
        print(f"Instance {instance_id} is already recorded as destroyed")
        return
    if args.dry_run:
        print(f"Would destroy Vast instance {instance_id}")
        return

    run(vast_command("destroy", "instance", str(instance_id), "-y"))

    state["status"] = "destroyed"
    state["destroyed_at"] = int(time.time())
    write_json(path, state)
    print(f"Destroyed Vast instance {instance_id}")


if __name__ == "__main__":
    main()
