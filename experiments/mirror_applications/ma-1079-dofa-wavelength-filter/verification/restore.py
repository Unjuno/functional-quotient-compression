"""Recreate local parent artifacts used for follow-ups from pinned sources."""
from common import RUNS, WORK, get, setup, allow_audit
from replay import rebuild
import torch

if __name__ == "__main__":
    setup()
    allow_audit()
    with torch.inference_mode():
        rebuild(WORK, get(RUNS / "AUDIT.json"), get(RUNS / "DEVELOPMENT.json"))
