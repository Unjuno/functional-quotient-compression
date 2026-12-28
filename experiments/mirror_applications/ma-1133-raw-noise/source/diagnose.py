"""Post hoc reference detail check with no changes to model or split."""

from raw import *

rows = json.loads(Path("runs/fresh.json").read_text())
for j, n in enumerate(list(json.loads(Path("paths.json").read_text()).values())[-4:]):
    y = read(n).clip(0, 1)
    detail = (
        (features(y)[:, :9].mean(1) - y[2:-2, 2:-2].flatten()).square().mean().sqrt()
    )

    def score(m):
        return mean(
            float(r["per_capture"].split()[j]) for r in rows if r["method"] == m
        )

    print(n.split("/")[3], float(detail), score("mean") - score("view"))
