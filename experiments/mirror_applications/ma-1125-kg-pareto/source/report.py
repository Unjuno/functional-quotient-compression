from pathlib import Path
import csv, json
from statistics import mean

rows = sum(
    [json.loads(p.read_text()) for p in sorted(Path("runs").glob("fresh*.json"))], []
)
assert (
    len(rows) == 75
    and len(set((x["graph"], x["method"], x["seed"]) for x in rows)) == 75
)
with open("RESULTS_CORE.csv", "w") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
losses = {}
for graph in sorted({x["graph"] for x in rows}):
    d = {}
    for m in sorted({x["method"] for x in rows if x["graph"] == graph}):
        g = [x for x in rows if x["graph"] == graph and x["method"] == m]
        assert len(g) == 3
        d[m] = [
            mean(x[k] for x in g)
            for k in ["mrr", "bytes", "hop_mrr", "hits10", "p95_s"]
        ]
        print(graph, m, *[round(v, 6) for v in d[m]])
    for m, (v, b, *_) in d.items():
        if b <= d["view"][1] and v >= d["view"][0] + 0.01:
            losses.setdefault(m, []).append(graph)
print(losses)
print(
    "FAIL"
    if any(len(v) >= 2 for v in losses.values()) and min(x["hop"] for x in rows) >= 10
    else "NOT ESTABLISHED"
)
