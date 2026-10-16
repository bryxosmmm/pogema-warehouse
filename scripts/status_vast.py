#!/usr/bin/env python3
"""Show the live Vast.ai instance corresponding to the saved project state."""

from __future__ import annotations

import argparse
import json

from vast_common import load_state, normalize_instance, state_path, vast_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state")
    args = parser.parse_args()
    path = state_path(args.state)
    state = load_state(path, require_active=False, require_ssh=False)
    live = normalize_instance(vast_json("show", "instance", str(state["instance_id"]), check=False))
    summary = {
        "state_file": str(path),
        "instance_id": state["instance_id"],
        "saved_status": state.get("status"),
        "live_status": live.get("actual_status") or live.get("status") or "not_found",
        "gpu_name": live.get("gpu_name") or state.get("gpu_name"),
        "gpu_util_percent": live.get("gpu_util"),
        "price_per_hour": live.get("dph_total") or state.get("price_per_hour"),
        "ssh_host": live.get("ssh_host") or state.get("ssh_host"),
        "ssh_port": live.get("ssh_port") or state.get("ssh_port"),
        "nvcc_arch": state.get("nvcc_arch"),
        "label": live.get("label") or state.get("label"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
