import csv, json, statistics
from pathlib import Path

dev = {r["mode"]: r for r in json.load(open("runs/development.json"))}
c, v = ["mirror" if dev["mirror"][k] > dev["int4"][k] else "int4" for k in ("h", "jf")]
print(c, v)
if not Path("runs/fresh.json").exists():
    Path("FREEZE.md").write_text(
        f"Class {c}, video {v}. Strict dev wins only. Compare both fixed rotation and selected placement to direct. Charge selector via individual mode headers.\n"
    )
else:
    rows = json.load(open("runs/fresh.json"))
    assert len(rows) == 12
    for name in ["cows", "parkour", "soapbox"]:
        d = {r["mode"]: r for r in rows if r["video"] == name}
        a, b = d[c], d[v]
        r = b.copy()
        for k in ("cls", "h", "base", "novel", "class_s"):
            r[k] = a[k]
        r.update(
            mode="selector",
            total=b["total"] - b["cls"] + a["cls"],
            wall_s=b["wall_s"] - b["class_s"] + a["class_s"],
        )
        rows.append(r)
    for r in rows:
        assert r["total"] == r["fixed"] + r["cls"] + r["archive"]
        assert all(0 <= r[k] <= 1 for k in ["h", "jf", "last"])
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in dict.fromkeys(r["mode"] for r in rows):
        print(
            m,
            [
                round(statistics.mean(r[k] for r in rows if r["mode"] == m), 6)
                for k in ["h", "jf", "last", "cls", "archive", "total", "wall_s"]
            ],
        )
