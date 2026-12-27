"""Post-hoc paired site deletion on fixed predictions."""

import json
from pathlib import Path

import numpy as np
from report89 import report
from score import summarize


def audit():
    _, d = report()
    log = json.loads(Path("runs/fresh.json").read_text())
    values = {}
    for row in log["rows"]:
        if row["ratio"] == 1:
            continue
        cells = np.array([a["counts"] for a in row["records"]])
        drop = cells.sum(1, keepdims=True) - cells
        values.setdefault(row["method"], []).append(summarize(drop)[0].mean(0))
    avg = {k: np.mean(v, 0) for k, v in values.items()}
    return {
        k: [float(min(avg["view"] - v)), float(max(avg["view"] - v))]
        for k, v in avg.items()
    }


if __name__ == "__main__":
    Path("runs/sensitivity.json").write_text(json.dumps(audit(), indent=2))
