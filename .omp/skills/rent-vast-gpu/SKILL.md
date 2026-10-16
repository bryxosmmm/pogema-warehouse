---
name: rent-vast-gpu
description: Select and rent one verified Vast.ai GPU for a requested workload, budget, and CUDA requirement.
---

# Rent a Vast GPU

Use the existing `vastai` command and run the project scripts from the project root.
Authenticate the Vast CLI locally and have a matching SSH keypair before renting.

1. Derive GPU, VRAM, driver, disk, CPU, network, and hourly budget requirements from
   the requested workload. Do not impose a game, competition, training recipe, or GPU model.
2. Inspect the available flags:

   ```bash
   python3 scripts/rent_vast.py --help
   ```

3. Pass the chosen requirements explicitly to `python3 scripts/rent_vast.py`.
   Use `--dry-run` to inspect the selected offer without allocating an instance.
4. Rent only when allocation is requested. Keep the full-GPU, reliability, PCIe,
   network, driver, and all-in hourly-price gates enabled.
5. Use the resulting `build/vast/instance.json` for subsequent access and teardown.
   Specify `--state`, `--label`, `--remote-root`, or `--ssh-key` when the workload needs them.

A one-GPU offer on a multi-GPU host is valid; do not require the entire machine.
After SSH is ready, verify the allocated GPU count and per-device VRAM with
`nvidia-smi` before launching the workload.

The tools call `vastai` directly; do not install dependencies or create an environment.
`--timeout 0` waits indefinitely for SSH readiness; a finite timeout tears down on
startup failure unless `--keep-on-failure` was explicitly requested.
Never bypass an active state file or allocate a second instance for the same job.
After required artifacts are local, follow `skill://destroy-vast-gpu`.
