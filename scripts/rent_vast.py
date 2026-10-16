#!/usr/bin/env python3
"""Rent one verified full Vast.ai GPU and persist its SSH connection state."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vast_common import (
    DEFAULT_IMAGE,
    DEFAULT_REMOTE_ROOT,
    infer_arch,
    instance_endpoint,
    normalize_instance,
    run,
    state_path,
    vast_command,
    vast_json,
    wait_for_ssh,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rent a full verified Vast.ai GPU for a CUDA workload."
    )
    parser.add_argument("--gpu", default="RTX 5090", help="Exact Vast GPU name")
    parser.add_argument("--max-price", type=float, default=0.65, help="Maximum total $/hour")
    parser.add_argument("--disk", type=int, default=100, help="Container disk in GiB")
    parser.add_argument("--min-download", type=float, default=500.0, help="Minimum download Mbps")
    parser.add_argument("--min-upload", type=float, default=100.0, help="Minimum upload Mbps")
    parser.add_argument("--min-pcie", type=float, default=20.0, help="Minimum measured PCIe GB/s")
    parser.add_argument("--min-cpu-cores", type=float, default=16.0, help="Minimum effective CPU cores")
    parser.add_argument(
        "--min-vram",
        type=float,
        default=0.0,
        help="Minimum nominal GPU memory in GB",
    )
    parser.add_argument("--min-reliability", type=float, default=0.98)
    parser.add_argument("--min-driver", type=int, default=580, help="Minimum NVIDIA driver major version")
    parser.add_argument(
        "--exclude-country",
        action="append",
        default=["CN"],
        help="Two-letter country code to skip; repeatable (default: CN)",
    )
    parser.add_argument(
        "--exclude-offer",
        action="append",
        type=int,
        default=[],
        help="Vast offer ID to skip; repeatable",
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--label", default="puffer-rl")
    parser.add_argument("--arch", help="NVCC architecture override, e.g. sm_120")
    parser.add_argument(
        "--ssh-key",
        default="~/.ssh/id_ed25519",
        help="Private SSH key to install on the instance (default: ~/.ssh/id_ed25519)",
    )
    parser.add_argument("--state", help="State JSON path; defaults to build/vast/instance.json")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--timeout", type=int, default=600, help="Startup timeout in seconds; 0 waits indefinitely")
    parser.add_argument("--keep-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Select and print an offer without renting")
    return parser.parse_args()


def offer_price(offer: dict) -> float:
    return float(offer.get("dph_total") or offer.get("discounted_dph_total") or float("inf"))

def driver_major(offer: dict) -> int:
    version = offer.get("driver_version")
    if version:
        return int(str(version).split(".", 1)[0])
    encoded = int(offer.get("driver_vers") or 0)
    return encoded // 1_000_000

def estimated_price(offer: dict, disk_gib: int) -> tuple[float, float, float]:
    # Vast reports storage_cost in USD/GiB/month while dph_base is GPU USD/hour.
    gpu_hour = float(offer.get("dph_base") or offer_price(offer))
    storage_hour = float(offer.get("storage_cost") or 0.0) * disk_gib / (30.0 * 24.0)
    return gpu_hour + storage_hour, gpu_hour, storage_hour


def validated_ssh_keypair(value: str) -> tuple[Path, Path]:
    private_key = Path(value).expanduser().resolve()
    public_key = Path(f"{private_key}.pub")
    if not private_key.is_file() or not public_key.is_file():
        raise FileNotFoundError(
            f"Expected SSH keypair at {private_key} and {public_key}"
        )

    derived = run(
        ["ssh-keygen", "-y", "-P", "", "-f", str(private_key)],
        capture=True,
        announce=False,
    ).stdout.split()
    configured = public_key.read_text().split()
    if len(derived) < 2 or len(configured) < 2 or derived[1] != configured[1]:
        raise ValueError(
            f"SSH public key {public_key} does not match private key {private_key}"
        )
    return private_key, public_key

def ensure_vast_ssh_key(public_key: Path) -> tuple[str, int]:
    public_key_text = public_key.read_text().strip()
    identity = public_key_text.split()[:2]
    if len(identity) != 2:
        raise ValueError(f"Malformed OpenSSH public key at {public_key}")

    keys = vast_json("show", "ssh-keys")
    if not isinstance(keys, list):
        raise RuntimeError("Vast SSH key listing returned no list")
    for key in keys:
        if str(key.get("public_key") or "").split()[:2] == identity:
            return public_key_text, int(key["id"])

    created = vast_json("create", "ssh-key", public_key_text, "-y")
    key = created.get("key") if isinstance(created, dict) else None
    if not isinstance(key, dict) or key.get("id") is None:
        raise RuntimeError(f"Vast SSH key registration failed: {created}")
    return public_key_text, int(key["id"])




def reconcile_state(output: Path) -> None:
    if not output.exists():
        return
    existing = json.loads(output.read_text())
    if existing.get("status") in {"destroyed", "absent"}:
        return
    instance_id = existing.get("instance_id")
    if instance_id is None:
        raise RuntimeError(
            f"Malformed active-looking state at {output}: no instance_id"
        )
    instance = normalize_instance(
        vast_json("show", "instance", str(instance_id), check=False)
    )
    if instance:
        status = instance.get("actual_status") or instance.get("status") or "unknown"
        raise RuntimeError(
            f"Active Vast instance {instance_id} ({status}) is already tracked at "
            f"{output}. Destroy it or choose --state."
        )
    existing["status"] = "absent"
    existing["absent_at"] = int(time.time())
    write_json(output, existing)


def refresh_endpoint(
    state: dict[str, object],
    instance_id: int,
) -> bool:
    instance = normalize_instance(
        vast_json("show", "instance", str(instance_id), check=False)
    )
    if not instance:
        return False
    host, port = instance_endpoint(instance)
    state["status"] = (
        instance.get("actual_status") or instance.get("status") or "starting"
    )
    if host and port:
        state["ssh_host"] = host
        state["ssh_port"] = port
    return bool(host and port)


def main() -> None:
    args = parse_args()
    output = state_path(args.state)
    reconcile_state(output)

    private_key, public_key = validated_ssh_keypair(args.ssh_key)

    gpu_query = args.gpu.replace(" ", "_")
    query_terms = [
        f"gpu_name={gpu_query}",
        "num_gpus=1",
        "rentable=true",
        "rented=false",
        "verified=true",
        f"dph<{args.max_price}",
        f"disk_space>{args.disk}",
        f"inet_down>{args.min_download}",
        f"inet_up>{args.min_upload}",
    ]
    if args.min_vram > 0:
        query_terms.append(f"gpu_ram>{args.min_vram - 0.001}")
    query = " ".join(query_terms)
    raw_offers = vast_json("search", "offers", query, "--order", "dph", "--limit", "50")
    if not isinstance(raw_offers, list):
        raise RuntimeError("Vast offer search returned no list")

    # A one-device offer on a multi-GPU host can have gpu_frac < 1.
    # Require one GPU and its VRAM, not allocation of the entire host.
    offers = [
        offer
        for offer in raw_offers
        if int(offer.get("id") or 0) not in args.exclude_offer
        and str(offer.get("gpu_name")) == args.gpu
        and int(offer.get("num_gpus") or 0) == 1
        and float(offer.get("gpu_ram") or 0.0) >= args.min_vram * 1000
        and float(offer.get("pcie_bw") or 0.0) >= args.min_pcie
        and float(offer.get("cpu_cores_effective") or 0.0) >= args.min_cpu_cores
        and float(offer.get("reliability2") or offer.get("reliability") or 0.0)
        >= args.min_reliability
        and str(offer.get("geolocation") or "").rsplit(",", 1)[-1].strip().upper()
        not in {country.upper() for country in args.exclude_country}
        and driver_major(offer) >= args.min_driver
        and estimated_price(offer, args.disk)[0] <= args.max_price
    ]
    if not offers:
        raise RuntimeError(
            "No full-GPU offer passed the price, PCIe, CPU, network, and reliability gates"
        )

    # Prefer measured deep-learning throughput per dollar, then reliability and PCIe.
    offers.sort(
        key=lambda offer: (
            -float(offer.get("dlperf") or 0.0) / max(estimated_price(offer, args.disk)[0], 1e-9),
            -float(offer.get("reliability2") or offer.get("reliability") or 0.0),
            -float(offer.get("pcie_bw") or 0.0),
            estimated_price(offer, args.disk)[0],
        )
    )
    offer = offers[0]
    total_hour, gpu_hour, storage_hour = estimated_price(offer, args.disk)
    selected = {
        "offer_id": int(offer["id"]),
        "gpu_name": offer["gpu_name"],
        "vram_gb": float(offer.get("gpu_ram") or 0.0) / 1000.0,
        "price_per_hour": total_hour,
        "gpu_price_per_hour": gpu_hour,
        "storage_price_per_hour": storage_hour,
        "reliability": float(offer.get("reliability2") or offer.get("reliability") or 0.0),
        "pcie_gbps": float(offer.get("pcie_bw") or 0.0),
        "cpu_cores_effective": float(offer.get("cpu_cores_effective") or 0.0),
        "cpu_name": offer.get("cpu_name"),
        "inet_down_mbps": float(offer.get("inet_down") or 0.0),
        "inet_up_mbps": float(offer.get("inet_up") or 0.0),
        "geolocation": offer.get("geolocation"),
        "driver_version": offer.get("driver_version"),
        "nvcc_arch": args.arch or infer_arch(offer),
    }
    print(json.dumps(selected, indent=2))
    if args.dry_run:
        return
    public_key_text, public_key_id = ensure_vast_ssh_key(public_key)


    create = vast_json(
        "create",
        "instance",
        str(selected["offer_id"]),
        "--image",
        args.image,
        "--disk",
        str(args.disk),
        "--label",
        args.label,
        "--ssh",
        "--direct",
        "--cancel-unavail",
    )
    if not isinstance(create, dict) or create.get("success") is False:
        raise RuntimeError(f"Vast instance creation failed: {create}")
    instance_id = create.get("new_contract") or create.get("id") or create.get("instance_id")
    if instance_id is None:
        raise RuntimeError(f"Cannot find instance ID in Vast response: {create}")
    instance_id = int(instance_id)

    state = {
        **selected,
        "instance_id": instance_id,
        "image": args.image,
        "label": args.label,
        "ssh_user": "root",
        "ssh_key": str(private_key),
        "ssh_public_key_id": public_key_id,
        "remote_root": args.remote_root,
        "status": "starting",
        "created_at": int(time.time()),
    }
    write_json(output, state)

    try:
        run(vast_command("attach", "ssh", str(instance_id), public_key_text))
        deadline = None if args.timeout == 0 else time.monotonic() + args.timeout
        next_attach = time.monotonic() + 60
        last_error = "SSH endpoint not published"
        while deadline is None or time.monotonic() < deadline:
            if not refresh_endpoint(state, instance_id):
                state["last_ssh_error"] = last_error
                write_json(output, state)
                time.sleep(5)
                continue
            write_json(output, state)
            remaining = (
                15
                if deadline is None
                else max(1, min(15, int(deadline - time.monotonic())))
            )
            try:
                wait_for_ssh(state, timeout=remaining)
                break
            except TimeoutError as error:
                last_error = str(error)
                state["status"] = "ssh_unavailable"
                state["last_ssh_error"] = last_error
                write_json(output, state)
                if time.monotonic() >= next_attach:
                    run(
                        vast_command(
                            "attach", "ssh", str(instance_id), public_key_text
                        ),
                        check=False,
                    )
                    next_attach = time.monotonic() + 60
                print(
                    f"{last_error}; refreshing endpoint and waiting without reboot",
                    flush=True,
                )
        else:
            raise TimeoutError(
                f"SSH did not become ready for instance {instance_id}: "
                f"{last_error[-300:]}"
            )
        state.pop("last_ssh_error", None)
        state["status"] = "running"
        state["ready_at"] = int(time.time())
        write_json(output, state)
        print(f"Ready: instance {instance_id} at {state['ssh_host']}:{state['ssh_port']}")
        print(f"State: {output}")
    except Exception:
        if not args.keep_on_failure:
            run(vast_command("destroy", "instance", str(instance_id), "-y"), check=False)
            state["status"] = "destroyed"
            state["destroyed_at"] = int(time.time())
            write_json(output, state)
        raise


if __name__ == "__main__":
    main()
