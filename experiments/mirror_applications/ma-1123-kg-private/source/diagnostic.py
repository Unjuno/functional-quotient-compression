from kg import *

a = json.loads(Path("runs/fresh.json").read_text())
entities, relations, y, test, known = dataset(True)
rows = []
for seed in [112301, 112302, 112303]:
    e, r, core = fit(seed, "full", y)
    for k, p in [(0, 0), (4, 0), (4, 2), (4, 4)]:
        params = compress(r, k, p)
        ref = next(
            x
            for x in a
            if (x["method"], x["seed"], x["k"], x["private"]) == ("full", seed, k, p)
        )
        _, _, h, _ = codec(
            dict(method="full", entities=entities, relations=relations, k=k, p=p),
            [e] + params,
        )
        assert ref["sha256"] == h
        s = score("full", e, decode(params), [])
        rows.append(
            dict(
                seed=seed,
                k=k,
                private=p,
                train=float((1 / ranks(s, y, y)[1]).mean()),
                test=ref["mrr"],
            )
        )
print(rows)
Path("runs/diagnostic.json").write_text(json.dumps(rows, indent=2))
