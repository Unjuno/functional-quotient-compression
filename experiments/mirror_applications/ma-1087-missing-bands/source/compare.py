import csv

import numpy as np
from score import get, macro

y = np.array(get("fresh")["fresh"]["labels"])
a = get("fresh-aware") + [r for r in get("fresh-heads") if r["method"] == "cal"]
with open("runs/aware.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "method",
            "head_bytes",
            "f1",
            "head_s",
            "fit_s",
            *get("fresh")["fresh"]["masks"],
        ]
    )
    for k in dict.fromkeys(r["method"] for r in a):
        rows = [r for r in a if r["method"] == k]
        assert len(rows) == 3
        v = np.array([[macro(y, np.array(p)) for p in r["pred"]] for r in rows])
        w.writerow(
            [
                k,
                rows[0]["head"],
                v.mean(),
                np.mean([r["seconds"] for r in rows]),
                np.mean([r["fit"] for r in rows]),
                *v.mean(0),
            ]
        )
