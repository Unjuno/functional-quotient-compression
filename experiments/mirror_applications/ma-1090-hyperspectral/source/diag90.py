import csv

import numpy as np
from score90 import f1, get


def compare():
    d = get("diagnostic")
    original = get("fresh")
    y = np.array([r["y"] for r in get("fresh-sites")["rows"]])
    lookup = {(r["method"], r["offset"]): r for r in d["rows"]}
    for r in original["rows"]:
        t = lookup[r["method"], r["offset"]]
        assert t["pred"] == r["pred"] and t["sha"] == r["sha"]
    rows = []
    for k in [
        "native",
        "linear",
        "view",
        "central",
        "linear_native_bias",
        "native_central_bias",
    ]:
        for i in [-1, 1]:
            r = lookup[k, i]
            rows.append(
                {
                    "method": k,
                    "offset": i,
                    "f1": f1(y, np.array(r["pred"])).mean(),
                    "rmse": r["rmse"],
                    "bytes": r["stem"] + d["head"] + d["common"] + d["calibration"],
                    "seconds": r["wall"] + r["gen_s"] + r["head_s"],
                }
            )
    return rows


if __name__ == "__main__":
    a = compare()
    with open("runs/diagnostic.csv", "w") as f:
        w = csv.DictWriter(f, a[0], lineterminator="\n")
        w.writeheader()
        w.writerows(a)
