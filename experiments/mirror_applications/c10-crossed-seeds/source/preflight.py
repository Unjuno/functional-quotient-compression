from run import *

alpha = sorted(set(corpus()))
cost = {}
for m in json.load(open("PROTOCOL.json"))["controls"]:
    f = make(m, len(alpha))
    for q in [False, True]:
        raw = serialize(f, m, alpha, q)
        restore(raw)
        cost[m + ("8" if q else "32")] = len(raw)
print(cost)
Path("runs/preflight.json").write_text(json.dumps(cost, indent=2))
