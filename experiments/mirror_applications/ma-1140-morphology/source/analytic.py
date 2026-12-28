"""Additional pre-fresh mechanism control. Freeze alongside primary gate."""

import graph as g
import numpy as np

orig = g.fit


def physical(m, src, w):
    if m != "pca2":
        return orig(m, src, w)
    a = np.array([[-2, -0.3, 4, 0.2, 0], [0, 0, 0, 0, 1.0]])
    return [np.zeros(5), a, w @ np.linalg.pinv(a)]


g.fit = physical
if __name__ == "__main__":
    seeds = g.json.loads(g.Path("PROTOCOL.json").read_text())["fresh"][
        "worlds_or_seeds"
    ]
    rows = [next(r for r in g.run(s, True) if r["method"] == "pca2") for s in seeds]
    for r in rows:
        r["method"] = "physical"
    g.Path("runs/analytic.json").write_text(g.json.dumps(rows, indent=2))
    print(g.mean(r["mse"] for r in rows), g.mean(r["energy"] for r in rows))
