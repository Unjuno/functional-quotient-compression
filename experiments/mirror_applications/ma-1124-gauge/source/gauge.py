from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, score, rotate


def table(m, e, r):
    if m == "rotate":
        return score(m, e, r, [])
    a, b = e.chunk(2, -1)
    u, v = r.chunk(2, -1)
    return (a * u[:, None] - b * v[:, None]) @ a.T + (
        a * v[:, None] + b * u[:, None]
    ) @ b.T


def fit(seed, m, y):
    t.manual_seed(seed)
    e, r = [
        (0.2 * t.randn(*s)).requires_grad_()
        for s in [(len(y[0]), 16), (len(y), 8 if m == "rotate" else 16)]
    ]
    opt = t.optim.Adam([e, r], lr=0.03)
    groups = [a.flatten().nonzero().flatten() for a in (y, ~y)]
    for _ in range(150):
        i = t.cat([g[t.randint(len(g), (256,))] for g in groups])
        loss = F.binary_cross_entropy_with_logits(
            table(m, e, r).flatten()[i], y.flatten()[i].float()
        )
        opt.zero_grad()
        (loss + 0.001 * (e.square().mean() + r.square().mean())).backward()
        opt.step()
    return e.detach(), r.detach()


def run(seed, fresh):
    entities, relations, y, test, known = dataset(fresh)
    rows = []
    for m in ["rotate", "complex"]:
        start = clock()
        e, r = fit(seed, m, y)
        elapsed = clock() - start
        base = table(m, e, r)
        ref = ranks(base, test, known)[1]
        phases = t.rand(len(e), 8) * 2 * t.pi
        for op, codes in [
            ("identity", []),
            ("joint", [phases[0]]),
            ("local", [phases]),
            ("shuffle", [t.randperm(len(r)).byte()]),
        ]:
            xs, size, h, cold = codec(
                dict(method=m, op=op, entities=entities, relations=relations),
                [e, r] + codes,
            )
            start = clock()
            a, b, *c = xs
            if op == "shuffle":
                b = b[c[0].long()]
            elif c:
                a = rotate(a, c[0])
            cold += clock() - start
            start = clock()
            for _ in range(30):
                s = table(m, a, b)
            wall = (clock() - start) / 30
            rank = ranks(s, test, known)[1]
            diff = (s - base).abs()
            rows.append(
                dict(
                    seed=seed,
                    method=m,
                    op=op,
                    mrr=float(rank.reciprocal().mean()),
                    rank_changes=int((rank != ref).sum()),
                    shift=float((a - e).norm() / e.norm()),
                    drift=float(diff.max()),
                    changed=float((diff > 0.001).float().mean()),
                    bytes=size,
                    fit_s=elapsed,
                    cold_s=cold,
                    warm_s=wall,
                    scores=s.numel(),
                    queries=len(rank),
                    updates=150,
                    train_examples=150 * 512,
                    sha256=h,
                )
            )
    return rows


def decision(rows):
    if any(x["changed"] < 0.1 for x in rows if x["op"] in ["local", "shuffle"]):
        return "NOT ESTABLISHED"
    return (
        "PASS"
        if all(
            x["shift"] > 0.1 and x["drift"] < 1e-4 and not x["rank_changes"]
            for x in rows
            if x["op"] == "joint"
        )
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
