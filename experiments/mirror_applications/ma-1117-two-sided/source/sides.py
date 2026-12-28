from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean, score
from domain import split

methods = ["pair", "scalar", "vector", "basis", "gate", "view", "rotate"]


def hold(e, y, seed):
    g = split(e, y, seed)[0]
    code = 4 * t.minimum(g[:, None], g) + t.maximum(g[:, None], g)
    mask = t.zeros_like(y)
    rng = t.Generator().manual_seed(seed)
    for i, a in enumerate(y):
        choices = code[a].unique()
        if len(choices) > 1:
            mask[i] = code == choices[t.randint(len(choices), (1,), generator=rng)]
    return g, mask


def scores(m, p):
    e, r, *rest = p
    if m == "rotate":
        return score(m, e, r, [])
    if m in ("basis", "gate", "view"):
        r = r @ rest.pop(0)
    h, v = r.chunk(2, 1)
    a = b = F.normalize(e)
    if rest:
        w, g = rest
        a = a * (1 + w[0, g.long()])
        b = b * (1 + w[1, g.long()])
    return 3 - ((a * h[:, None])[:, :, None] - b * v[:, None, None]).abs().sum(-1)


def run(seed, fresh):
    e, r, y, v, known = dataset(fresh)
    g, mask = hold(e, y, seed)
    test = (y if fresh else v) & mask
    train = y & ~mask
    count = train.sum((1, 2))
    types = (
        2 * (count > 1.5 * train.any(2).sum(1)).int()
        + (count > 1.5 * train.any(1).sum(1)).int()
    )
    truth = y[~mask].float()
    weight = (1 - truth).sum() / truth.sum()
    rows = []
    for m in methods:
        t.manual_seed(seed)
        shared = m in ("basis", "gate", "view")
        p = [
            t.randn(len(e), 16) * 0.2,
            t.randn(len(r), 8 if shared or m == "rotate" else 32) * 0.2,
        ]
        if shared:
            p.append(t.randn(8, 32) * 0.2)
        extras = []
        if m in ("scalar", "vector", "gate", "view"):
            p.append(t.zeros(2, 4, 1 if m in ("scalar", "gate") else 16))
            extras = [g.byte()]
        opt = t.optim.Adam([x.requires_grad_() for x in p], lr=0.03)
        start = clock()
        for _ in range(200):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                scores(m, p + extras)[~mask], truth, pos_weight=weight
            ).backward()
            opt.step()
        elapsed = clock() - start
        p = [x.detach() for x in p] + extras
        xs, size, h, cold = codec(dict(method=m, entities=e, relations=r), p)
        start = clock()
        for _ in range(10):
            s = scores(m, xs)
        wall = (clock() - start) / 10
        assert t.equal(s, scores(m, p))
        idx, rank = ranks(s, test, known)
        metrics = {}
        for j, k in enumerate(["one", "many_one", "one_many", "many"]):
            a = rank[types[idx.long()] == j]
            metrics[k] = float(a.reciprocal().mean()) if len(a) else None
            metrics[k + "_n"] = len(a)
        rows.append(
            dict(
                seed=seed,
                method=m,
                mrr=float(rank.reciprocal().mean()),
                hits1=float((rank == 1).float().mean()),
                hits10=float((rank <= 10).float().mean()),
                **metrics,
                bytes=size,
                relation_bytes=size - 2944,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                scores_s=y.numel() / wall,
                scores=y.numel(),
                updates=200,
                train=int(train.sum()),
                test=int(test.sum()),
                sha256=h,
            )
        )
    return rows


def decision(rows):
    def avg(m, k="mrr"):
        return mean(r[k] for r in rows if r["method"] == m)

    if not all(r["many_n"] for r in rows) or avg("pair") < 0.25:
        return "NOT ESTABLISHED"
    good = (
        avg("view") >= max(avg("pair") - 0.01, avg("gate") + 0.01, avg("scalar") + 0.01)
        and avg("view", "many") >= avg("pair", "many") - 0.02
        and avg("view", "bytes") < avg("pair", "bytes")
    )
    return "PROMISING" if good else "FAIL"


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed, mode == "fresh"))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
