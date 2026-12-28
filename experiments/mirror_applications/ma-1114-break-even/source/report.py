from front import *

a = json.loads(Path("runs/fresh.json").read_text())
grid = frontier(a)
with open("runs/frontier.csv", "w") as f:
    w = csv.DictWriter(f, grid[0], lineterminator="\n")
    w.writeheader()
    w.writerows(grid)
for fam in ("single", "union"):
    for n in counts:
        b = [r for r in grid if r["family"] == fam and r["count"] == n]

        def best(methods):
            x = [r for r in b if r["eligible"] and r["method"] in methods]
            return (
                ",".join(
                    f"{r['method']}{r['k']}={r['bytes']}"
                    for r in x
                    if r["bytes"] == min(v["bytes"] for v in x)
                )
                or "none"
            )

        print(
            fam,
            n,
            b[0]["bytes"],
            best(["svd", "native", "tt", "dense"]),
            best(["view"]),
            best(["private"]),
        )
        if n == 10:
            for r in b:
                if r["method"] in ("native", "svd") or r["k"] == 2:
                    print(
                        r["method"],
                        r["k"],
                        round(r["accuracy"], 4),
                        round(r["nll"], 4),
                        r["bytes"],
                    )
print(decision(a))
