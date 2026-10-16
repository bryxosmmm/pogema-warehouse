---
name: destroy-vast-gpu
description: Destroy a tracked Vast.ai rental once, after its required artifacts are local, and retain teardown state.
---

# Destroy the Vast instance

Run exactly once after required artifacts and validation results are local:

```bash
python3 scripts/destroy_vast.py
```

Use `--state PATH` for a deliberately separate rental state. Use `--instance-id ID`
only to clean up an untracked instance, and `--dry-run` for command inspection.
Do not assume any game, competition, or training setup. Do not poll after the
destroy request or issue repeated destroy commands.
