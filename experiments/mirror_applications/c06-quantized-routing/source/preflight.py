from run import *

alpha = list(range(65))
cost = {}
for m in ["tie", "rotate", "gain", "rank1", "untied", "single"]:
    f = make(m, 65)
    for q in [False, True]:
        raw = serialize(f, m, alpha, q)
        restore(raw)
        cost[m + ("8" if q else "32")] = len(raw)
print(cost)
Path("runs/preflight.json").write_text(json.dumps(cost, indent=2))
