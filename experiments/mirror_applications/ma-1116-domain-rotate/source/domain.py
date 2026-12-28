from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean, rotate

methods = ["native", "complex", "offset", "phase", "view", "full"]


def split(names, y, seed):
    groups = [
        "brazil cuba usa",
        "netherlands poland uk ussr",
        "egypt israel jordan",
        "burma china india indonesia",
    ]
    region = t.tensor(
        [next(i for i, g in enumerate(groups) if n in g.split()) for n in names]
    )
    seen = t.stack([y[:, region == i].any((1, 2)) for i in range(4)], 1)
    held = t.zeros_like(seen)
    gen = t.Generator().manual_seed(seed)
    for i, a in enumerate(seen):
        ids = t.where(a)[0]
        if len(ids) > 1:
            held[i, ids[t.randint(len(ids), (1,), generator=gen)]] = True
    return region, held, seen & ~held


def scores(m, p, region=None, cells=None):
    e, r, *rest = p
    if m == "complex":
        a, b = e.chunk(2, -1)
        u, v = r.chunk(2, -1)
        return (a * u[:, None] - b * v[:, None]) @ a.T + (
            a * v[:, None] + b * u[:, None]
        ) @ b.T
    head = e
    phase = r[:, None]
    if m == "offset":
        head = e + rest[0][region]
    if m in ("phase", "view", "full"):
        ph = r[:, None] + rest[0]
        if m != "phase":
            i, j = cells.T
            corr = rest[1]
            if m == "view":
                ids = (i[:, None] + t.tensor([0, 4])) % 8
                corr = t.zeros(len(i), 8).scatter(1, ids, corr)
            ph = ph.index_put((i, j), corr, accumulate=True)
        phase = ph[:, region]
    z = rotate(head, phase)
    return 6 - (z[:, :, None] - e).reshape(len(r), len(e), len(e), 2, 8).norm(
        dim=-2
    ).sum(-1)


def run(seed, fresh):
    entities, relations, y, v, known = dataset(fresh)
    region, held, seen = split(entities, y, seed)
    mask = held[:, region, None].expand_as(y)
    target = (y if fresh else v) & mask
    cells = seen.nonzero()
    rows = []
    for m in methods:
        t.manual_seed(seed)
        p = [
            t.randn(len(entities), 16) * 0.2,
            t.randn(len(y), 16 if m == "complex" else 8) * 0.2,
        ]
        if m not in ("native", "complex"):
            p.append(t.zeros(4, 16 if m == "offset" else 8))
        if m in ("view", "full"):
            p.append(t.zeros(len(cells), 2 if m == "view" else 8))
        opt = t.optim.Adam([a.requires_grad_() for a in p], lr=0.03)
        truth = y[~mask].float()
        weight = (1 - truth).sum() / truth.sum()
        start = clock()
        for _ in range(200):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                scores(m, p, region, cells)[~mask], truth, pos_weight=weight
            ).backward()
            opt.step()
        elapsed = clock() - start
        p = [a.detach() for a in p]
        extras = [region.byte()] if len(p) > 2 else []
        if len(p) > 3:
            extras.append(cells.byte())
        xs, size, h, cold = codec(
            dict(method=m, entities=entities, relations=relations), p + extras
        )
        args = xs[: len(p)]
        ids = [x.long() for x in xs[len(p) :]]
        start = clock()
        for _ in range(10):
            s = scores(m, args, *ids)
        wall = (clock() - start) / 10
        assert t.equal(s, scores(m, p, region, cells))
        _, rank = ranks(s, target, known)
        tail, head = rank.reciprocal().chunk(2)
        rows.append(
            dict(
                seed=seed,
                method=m,
                mrr=float(rank.reciprocal().mean()),
                head=float(head.mean()),
                tail=float(tail.mean()),
                hits1=float((rank == 1).float().mean()),
                hits10=float((rank <= 10).float().mean()),
                bytes=size,
                relation_bytes=size - 2944,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                scores_s=y.numel() / wall,
                scores=y.numel(),
                updates=200,
                train=int(truth.sum()),
                test=int(target.sum()),
                held=int(held.sum()),
                seen=int(seen.sum()),
                sha256=h,
            )
        )
    return rows


def decision(rows):
    def avg(m, k="mrr"):
        return mean(r[k] for r in rows if r["method"] == m)

    if min(r["held"] for r in rows) < 20 or avg("native") < 0.25:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view") >= max(avg("native"), avg("offset")) + 0.01
        and avg("view") > avg("phase")
        and avg("view", "bytes") < avg("full", "bytes")
        else "FAIL"
    )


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
