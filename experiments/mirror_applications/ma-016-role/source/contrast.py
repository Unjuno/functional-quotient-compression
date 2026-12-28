import json
from pathlib import Path

rows = json.load(open("runs/fresh.json"))
out = []
for seed in (16011, 16012, 16013):

    def group(k):
        return {r["mode"]: r for r in rows if r["seed"] == seed and r["kind"] == k}

    a = group("aligned")
    b = group("private")
    assert len(a) == len(b) == 7
    out.append(
        dict(
            seed=seed,
            relative_to_linear=a["mirror"]["held"] / a["linear"]["held"],
            relative_to_angle=a["mirror"]["held"] / a["angle"]["held"],
            private_seen_ratio=b["mirror"]["seen"] / b["full"]["seen"],
        )
    )
print(out)
Path("runs/contrasts.json").write_text(json.dumps(out, indent=2))
