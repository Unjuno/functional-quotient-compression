from packet import *
import statistics

rows = []
for seed in [137011, 137012, 137013]:
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 4, 16)), -1).astype("<f4")
    i = g.permutation(64)[:32]
    for k in (2, 3):
        j = p[i, k].argmax(1)
        p[i, k] *= (0.005 / (1 - p[i, k, j]))[:, None]
        p[i, k, j] = 0.995
    args = {}
    for m in ["ptp", "mirror"]:
        b = export(m, p)
        assert hashlib.sha256(b).hexdigest() == next(
            v["sha"]
            for v in json.loads(Path("runs/fresh.json").read_text())
            if v["kind"] == "aligned" and v["mode"] == m and v["seed"] == seed
        )
        args[m] = load(b)
    for k in range(12):
        row = dict(seed=seed, round=k)
        for m in list(args)[:: (-1) ** k]:
            start = time.perf_counter()
            for _ in range(20):
                draw(*args[m], g)
            row[m] = time.perf_counter() - start
        rows.append(row)
Path("AUDIT.json").write_text(json.dumps(rows, indent=2))
print(statistics.median(r["ptp"] / r["mirror"] for r in rows))
