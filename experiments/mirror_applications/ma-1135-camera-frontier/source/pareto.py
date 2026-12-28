from statistics import mean
from pathlib import Path
import json

rows = json.loads(Path("runs/fresh.json").read_text())
for fields in [("bytes", "deltaE", "psnr"), ("bytes", "deltaE", "psnr", "image_s")]:

    def vector(m):
        return [
            mean(r[k] for r in rows if r["method"] == m) * (-1 if k == "psnr" else 1)
            for k in fields
        ]

    v = {m: vector(m) for m in sorted({r["method"] for r in rows})}

    def dominates(a, b):
        return all(x <= y for x, y in zip(a, b)) and a != b

    print(fields, [m for m in v if not any(dominates(a, v[m]) for a in v.values())])
