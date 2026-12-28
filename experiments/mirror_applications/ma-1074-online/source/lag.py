import json
from pathlib import Path

rows = json.load(open("runs/fresh.json"))
assert len(rows) == 90
lags = {}
for m in dict.fromkeys(r["mode"] for r in rows):
    lags[m] = []
    for s in range(107401, 107404):
        x = [r for r in rows if r["mode"] == m and r["seed"] == s]
        assert len(x) == 5 and x[0]["delta"] == 0
        lags[m].append(next((r["window"] for r in x if r["delta"] > 0), None))
print(lags)
Path("runs/lag.json").write_text(json.dumps(lags, indent=2))
