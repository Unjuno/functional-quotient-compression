"""Post hoc optimization diagnostic. Same seeds, no new gate."""

import inspect, json, bench
from pathlib import Path

source = inspect.getsource(bench.run)
assert source.count("range(350)") == 1
exec(source.replace("range(350)", "range(1400)"), vars(bench))
bench.width = {
    k: v for k, v in bench.width.items() if k in ("mirror", "wide", "direct", "full")
}
rows = [
    r
    for seed in [552011, 552012, 552013]
    for kind in ("aligned", "stress")
    for r in bench.run(seed, kind)
]
Path("EXTENDED.json").write_text(json.dumps(rows, indent=2))
