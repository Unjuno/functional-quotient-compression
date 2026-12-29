"""Post-fresh audit. The initial report helper used .001 for the ablation
gain. Recheck the preregistered .01 threshold against the frozen rows."""

import json
import statistics
from pathlib import Path

rows = json.loads(Path("runs/fresh.json").read_text())


def mean(mode, field="nll"):
    return statistics.mean(
        r[field] for r in rows if r["kind"] == "aligned" and r["mode"] == mode
    )


gain = min(mean("latent"), mean("rule")) - mean("mirror")
assert gain >= 0.01 and mean("mirror") - mean("ptp") <= 0.001
assert mean("mirror", "model") < mean("ptp", "model")
assert json.loads(Path("VERIFICATION.json").read_text())["decision"] == "PROMISING"
print("Protocol gate confirmed", gain)
