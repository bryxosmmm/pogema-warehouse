# Vast GPU workflow

- Every Vast rental workflow MUST end with exactly one `python3 scripts/destroy_vast.py` command after required artifacts are local, and MUST NOT poll after the destroy request.
