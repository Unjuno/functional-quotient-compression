import csv, hashlib, json, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = []
for item in csv.DictReader((root / "COMBINATION_LEDGER.csv").open()):
    d = (root / item["evidence"]).parent
    v = json.loads((d / "VERIFICATION.json").read_text())
    for f, h in v["sha256"].items():
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == h, (d, f)
    assert v["decision"] == item["decision"]
    rows = json.loads((d / "runs/fresh.json").read_text())
    if item["id"] in ("C08", "C09"):
        rows = [r for r in rows if r["step"] == 600]
    if item["id"] in ("C21", "C22", "C23"):
        rows = [
            r for r in rows if r["mode"] not in ("full", "widepair@4", "wideprex@4")
        ]
    if item["id"] in ("C29", "C30"):
        rows = [
            r
            for r in rows
            if r["mode"] in ("joint", "widepair@4-group", "widepair@4-batch")
        ]
    key = "mae" if "mae" in rows[0] else "nll"
    summary = []
    for m in sorted({r["mode"] for r in rows}):
        s = [r for r in rows if r["mode"] == m]
        if int(item["id"][1:]) >= 25:
            s.sort(key=lambda r: r["seed"])
            assert [r["seed"] for r in s] == json.loads(
                (d / "PROTOCOL.json").read_text()
            )["fresh"]
        elif item["id"] == "C10":
            s.sort(key=lambda r: r["seed"])
            assert [r["seed"] for r in s] == [11, 12, 13, 21, 22, 23, 31, 32, 33]
        else:
            assert len(s) == 3
        summary.append(
            dict(
                m=m,
                b=s[0]["model"],
                e=statistics.mean(r[key] for r in s),
                t=1000 * statistics.mean(r["eval_s"] for r in s),
                per=[r[key] for r in s],
                books=[statistics.mean(r["book" + str(i)] for r in s) for i in range(6)]
                if "book5" in s[0]
                else [],
            )
        )
    for a in summary:
        a["front"] = not any(
            all(b[k] <= a[k] for k in "bet") and any(b[k] < a[k] for k in "bet")
            for b in summary
            if not a["m"].startswith(("A-", "B-")) or a["m"][0] == b["m"][0]
        )
    data.append(dict(**item, key=key.upper(), rows=summary))
html = (
    (root / "combination_map/template.html")
    .read_text()
    .replace("DATA_HERE", json.dumps(data))
)
(root / "combination_map/index.html").write_text(html)
