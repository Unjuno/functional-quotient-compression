"""Post-outcome sensitivity to site-level changes in true positives. No fitting."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(k):
    return json.loads((ROOT / "runs" / (k + ".json")).read_text())


def counts(rows, index):
    a, b, c, d = [sum(rows[i][j][k] for i in index) for j in range(2) for k in range(2)]
    water = d / max(1, d + b + c)
    return dict(
        tn=a, fp=b, fn=c, tp=d, water=water, miou=(water + a / max(1, a + b + c)) / 2
    )


def build():
    sites = get("INPUTS")["confirm"]
    cm = get("CONFUSIONS")
    out = []
    all_ids = list(range(len(sites)))
    for event in ["all", *sorted({s["event"] for s in sites})]:
        idx = [i for i in all_ids if event == "all" or sites[i]["event"] == event]
        positives = [sum(cm["clean"]["native"][0][i][1]) for i in idx]
        largest = idx[positives.index(max(positives))]
        for method in cm["clean"]:
            for cond in cm:
                rows = cm[cond][method][0]
                v = counts(rows, idx)
                assert sum(positives) == v["tp"] + v["fn"]
                omitted = counts(rows, [i for i in idx if i != largest])
                out.append(
                    dict(
                        event=event,
                        method=method,
                        condition=cond,
                        sites=len(idx),
                        water_sites=sum(p > 0 for p in positives),
                        water_positions=sum(positives),
                        largest_id=sites[largest]["id"],
                        largest_share=max(positives) / sum(positives),
                        **v,
                        omit_largest_miou=omitted["miou"],
                        omit_largest_water=omitted["water"],
                    )
                )
    with (ROOT / "CONCENTRATION.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    return out


if __name__ == "__main__":
    for row in build():
        if row["method"] == "native" and row["condition"] in ["clean", "mismatch"]:
            print(
                *[
                    row[k]
                    for k in (
                        "event",
                        "condition",
                        "water_sites",
                        "largest_share",
                        "miou",
                        "omit_largest_miou",
                    )
                ]
            )
