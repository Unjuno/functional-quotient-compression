"""Measure whether most queries have many valid destinations."""

from paths import *

_, names, y, _, _ = dataset(False)
rows = []
for seed in [111901, 111902, 111903]:
    for n, sets in enumerate(json.loads(Path(f"runs/{seed}.json").read_text()), 2):
        a = t.stack([paths(y, s) for s in sets[128:]])
        count = a.sum(2)
        candidates = 15 - count
        uniform = (
            sum(
                (count * (candidates >= k) / candidates / k).sum() for k in range(1, 15)
            )
            / count.sum()
        )
        rows.append(
            dict(
                seed=seed,
                hops=n,
                queries=int(count.sum()),
                active_heads=int((count > 0).sum()),
                random_mrr=float(uniform),
                mean_filtered_candidates=float(
                    (count * candidates).sum() / count.sum()
                ),
            )
        )
Path("runs/support.json").write_text(json.dumps(rows, indent=2))
print(rows)
for r in rows:
    seq = json.loads(Path(f"runs/{r['seed']}.json").read_text())[r["hops"] - 2][128:]
    a = t.stack([paths(y, s) for s in seq])
    popularity = y[t.tensor(seq)[:, -1]].sum(1).float()[:, None].expand_as(a)
    rank = ranks(popularity, a, a)[1, : int(a.sum())]
    r["tail_popularity"] = float(rank.reciprocal().mean())
print([r["tail_popularity"] for r in rows])
Path("runs/support.json").write_text(json.dumps(rows, indent=2))
