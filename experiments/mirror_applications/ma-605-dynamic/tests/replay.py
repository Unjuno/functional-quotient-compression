"""Exploratory optimization check on identical worlds, no gate change."""

import bench, inspect, json
from pathlib import Path

src = inspect.getsource(bench.run).replace("(500, 128)", "(2000, 128)")
assert "2000" in src
exec(src, vars(bench))
bench.cost = {"mirror": (16, 128)}
rows = []
for offset in (10, 20, 30):
    exec(src.replace("seed + 10", f"seed + {offset}"), vars(bench))
    for seed in (605011, 605012, 605013):
        rows.append([seed, offset, next(bench.run(seed, "aligned"))["error"]])
print(rows)
Path("REPLAY.json").write_text(json.dumps(rows, indent=2))
