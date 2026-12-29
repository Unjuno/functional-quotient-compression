"""Post-hoc paired order check. Does not replace the frozen screen."""

from packet import *
import statistics

rows = []
for seed in [135011, 135012, 135013]:
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    w = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    i = g.permutation(64)[:32]
    j = w[i].argmax(1)
    w[i] *= (0.005 / (1 - w[i, j]))[:, None]
    w[i, j] = 0.995
    original = json.loads(Path("runs/fresh.json").read_text())
    modes = ["ptp", "mirror"]
    args = {}
    for m in modes:
        b = export(m, p, w)
        assert hashlib.sha256(b).hexdigest() == next(
            r["sha"]
            for r in original
            if r["kind"] == "aligned" and r["seed"] == seed and r["mode"] == m
        )
        args[m] = load(b)
        draw(*args[m], g)
    for k in range(10):
        row = dict(seed=seed, round=k)
        for m in modes[:: (-1) ** k]:
            start = time.perf_counter()
            for _ in range(30):
                draw(*args[m], g)
            row[m] = time.perf_counter() - start
        row["ratio"] = row["ptp"] / row["mirror"]
        rows.append(row)
Path("TIMING_AUDIT.json").write_text(json.dumps(rows, indent=2))
print(
    statistics.median(r["ratio"] for r in rows), sum(r["ratio"] >= 1.05 for r in rows)
)
