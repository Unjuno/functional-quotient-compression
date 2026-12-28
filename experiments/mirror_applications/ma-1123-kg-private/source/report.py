from kg import *

a = json.loads(Path("runs/fresh.json").read_text())
print(decision(a))
for r in a[:28]:
    group = [v for v in a if all(r[k] == v[k] for k in ["method", "k", "private"])]
    print(
        r["method"],
        r["k"],
        r["private"],
        r["bytes"],
        *[
            round(mean(x[k] for x in group), 5)
            for k in ["mrr", "target", "hits1", "hits10", "error", "scores_s"]
        ],
    )
print(max(r["drift"] for r in a))
