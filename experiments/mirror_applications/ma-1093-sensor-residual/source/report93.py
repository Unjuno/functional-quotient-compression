import csv
import json
from pathlib import Path

import numpy as np
from readout import miou


def score():
    d = json.loads(Path("runs/fresh.json").read_text())
    rows = []
    front = {}
    wins = []
    for a in d["rows"]:
        rec = a["records"]
        fs = np.array([miou(np.sum(r["cm"], 0)) for r in rec])
        time = a["wall"] + np.mean([r["head_s"] for r in rec])
        n = len(d["eval"]["tiles"])
        rows.append(
            {
                "condition": a["condition"],
                "method": a["method"],
                "rows": a["n"],
                "miou": fs.mean(),
                "left": np.mean([miou(np.sum(r["left"], 0)) for r in rec]),
                "cos": a["cos"],
                "error": a["error"],
                "extra": rec[0]["extra"],
                "bytes": d["trunk"] + rec[0]["extra"],
                "private": a["n"] * 3074,
                "wall_s": time,
                "fps": n / time,
                "images": n,
                "tokens": n * 65,
                "updates": 0,
                "build_s": a["map_s"],
                "reload_s": a["rebuild"],
                "fit_s": np.mean([r["fit_s"] for r in rec]),
                "seed_miou": json.dumps(fs.tolist()),
            }
        )
    for c in ("real", "1", "0.5", "0"):
        group = [r for r in rows if r["condition"] == c]
        exact = group[0]
        sel = {
            k: min(
                [
                    r
                    for r in group
                    if r["method"] == k and r["miou"] >= exact["miou"] - 0.005
                ],
                key=lambda r: r["extra"],
            )
            for k in ["tie", "gain", "free", "view"]
        }
        cost = {k: v["extra"] for k, v in sel.items()}
        front[c] = {
            "exact": exact["miou"],
            "minimum_rows": {k: v["rows"] for k, v in sel.items()},
            "cost": cost,
        }
        wins.append(
            exact["miou"] >= 0.15
            and cost["view"] <= 0.95 * min(cost[k] for k in ["tie", "gain", "free"])
        )
    r = front["real"]["cost"]
    decision = "FAIL"
    if r["view"] <= 0.95 * min(r["tie"], r["gain"]) and r["view"] < rows[0]["extra"]:
        decision = "PROMISING"
    if wins[0] and sum(wins) >= 3:
        decision = "PASS"
    if min(rows[0]["miou"], rows[0]["left"]) < 0.20 or len(d["eval"]["groups"]) < 8:
        decision = "NOT ESTABLISHED"
    return rows, {"decision": decision, "front": front}


if __name__ == "__main__":
    rows, d = score()
    print(d)
    Path("runs/decision.json").write_text(json.dumps(d, indent=2))
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
