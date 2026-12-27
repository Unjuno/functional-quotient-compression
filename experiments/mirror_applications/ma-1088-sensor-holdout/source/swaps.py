import csv
import json
from pathlib import Path

import numpy as np
from score import miou


def compare():
    a, b = [
        json.loads(Path("runs/" + k + ".json").read_text()) for k in ("fresh", "swaps")
    ]
    out = []
    for s in "LS":
        x = a[s]["methods"]
        y = b[s]["methods"]
        for k in x:
            for i, j in zip(x[k], y[k], strict=True):
                assert i["seed"] == j["seed"] and i["cm"] == j["cm"]
        for k in ["native", "source_weight", "source_bias", "substitute"]:
            z = y[k]
            f = [miou(np.array(r["cm"]).sum(0)) for r in z]
            out.append(
                {
                    "source": s,
                    "method": k,
                    "miou": np.mean(f),
                    "bytes": b["common"] + z[0]["bytes"],
                    "encoder_s": z[0]["wall"],
                    "head_s": np.mean([r["head_s"] for r in z]),
                    "seed_miou": json.dumps(f),
                }
            )
    return out


if __name__ == "__main__":
    rows = compare()
    with open("runs/swaps.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
