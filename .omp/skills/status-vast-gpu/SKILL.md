---
name: status-vast-gpu
description: Inspect the tracked Vast.ai instance, cost, GPU, and SSH endpoint without modifying the rental.
---

# Inspect Vast status

Run from the project root:

```bash
python3 scripts/status_vast.py
```

Use `--state PATH` for a deliberately separate rental state. Report saved and live
status, hourly price, GPU, and SSH endpoint. Do not infer a workload or training
configuration from the instance. This command is read-only; use
`skill://destroy-vast-gpu` for teardown.
