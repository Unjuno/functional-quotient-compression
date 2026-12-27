"""Descriptive checks only. No selection, gates or training."""

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from factors import methods
from native import mods


def audit():
    groups = json.loads(Path("runs/fresh.json").read_text())["sites"]

    def date(x):
        return datetime.strptime(re.search(r"\d{8}T", x["file"]).group(), "%Y%m%dT")

    gaps = [
        abs((date(a) - date(b)).days) for pairs in groups.values() for a, b in pairs
    ]
    measurements = list(csv.DictReader(Path("runs/fresh.csv").read_text().splitlines()))
    out = {
        "date_gap_days": {
            "min": min(gaps),
            "max": max(gaps),
            "median": float(np.median(gaps)),
            "same_day": gaps.count(0),
        }
    }
    for m in mods:
        rows = {
            k: [r for r in measurements if r["method"] == k and r["target"] == m]
            for k in methods
        }
        out[m] = {}
        for k in methods:
            diffs = np.array(
                [
                    float(x["mae"]) - float(y["mae"])
                    for x, y in zip(rows["view"], rows[k])
                ]
            )
            pooled = np.concatenate([json.loads(r["pred"]) for r in rows[k]])
            truth = np.concatenate([json.loads(r["truth"]) for r in rows[k]])
            out[m][k] = {
                "view_wins": int(sum(diffs < 0)),
                "view_minus_method": diffs.tolist(),
                "loo_mean_range": [
                    float(f(diffs.sum() - diffs) / (len(diffs) - 1)) for f in (min, max)
                ],
                "between_site_spread_ratio": float(
                    np.linalg.norm(pooled.std(0)) / np.linalg.norm(truth.std(0))
                ),
            }
    return out


if __name__ == "__main__":
    Path("runs/audit.json").write_text(json.dumps(audit(), indent=2))
