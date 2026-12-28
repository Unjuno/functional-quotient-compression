from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean

methods = ["none", "product", "full", "basis", "gain", "view"]


def split(y, seed):
    hold = t.randperm(y.size(1), generator=t.Generator().manual_seed(seed))[:6]
    mask = t.zeros_like(y)
    mask[:, hold[:, None], hold] = True
    edges = (y & ~mask).nonzero().byte()
    assert not mask[tuple(edges.long().T)].any()
    return mask, edges


def init(m, n, q):
    p = [t.randn(n, 16) * 0.2, t.randn(q, 16) * 0.2, t.randn(16, 16) * 0.2]
    if m == "full":
        p.append(t.randn(q, 16, 16) * 0.2)
    elif m == "basis":
        p.extend([t.randn(4, 16, 16) * 0.2, t.randn(q, 4) * 0.2])
    elif m != "none":
        p.append(t.randn(16, 16) * 0.2)
        if m != "product":
            p.append(t.zeros(q, 4))
    return p


def transform(m, x, w):
    a = w.repeat_interleave(2, -1)
    if m == "gain":
        return x * (1 + a.repeat_interleave(2, -1))
    u, v = x[:, ::2], x[:, 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(1)


def scores(m, p):
    e, r, self_w, *rest = p
    z = e @ self_w
    if m != "none":
        idx, h, tail = rest[-1].long().T
        x = e[h]
        w = rest[0]
        if m in ("full", "basis"):
            if m == "basis":
                w = (rest[1] @ w.flatten(1)).view(-1, 16, 16)
            msg = t.bmm(x[:, None], w[idx]).squeeze(1)
        else:
            msg = (x * r[idx] if m == "product" else transform(m, x, rest[1][idx])) @ w
        z = z + t.zeros_like(z).index_add(0, tail, msg) / tail.bincount(
            minlength=len(e)
        )[:, None].clamp_min(1)
    z = z.tanh()
    return (z * r[:, None]) @ z.T


def run(seed, fresh):
    e, r, y, v, known = dataset(fresh)
    mask, edges = split(y, seed)
    test = (y if fresh else v) & mask
    truth = y[~mask].float()
    weight = (1 - truth).sum() / truth.sum()
    rows = []
    for m in methods:
        t.manual_seed(seed)
        p = init(m, len(e), len(r))
        extra = [] if m == "none" else [edges]
        opt = t.optim.Adam([x.requires_grad_() for x in p], lr=0.03)
        start = clock()
        for _ in range(200):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                scores(m, p + extra)[~mask], truth, pos_weight=weight
            ).backward()
            opt.step()
        elapsed = clock() - start
        p = [x.detach() for x in p] + extra
        a, size, h, cold = codec(dict(method=m, entities=e, relations=r), p)
        start = clock()
        for _ in range(15):
            s = scores(m, a)
        wall = (clock() - start) / 15
        assert t.equal(s, scores(m, p))
        _, rank = ranks(s, test, known)
        tail, head = rank.reciprocal().chunk(2)
        n = len(edges) if extra else 0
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
                graph_bytes=n * 3,
                relation_bytes=size - 2048 - 896 - 1024 - 3 * n,
                edges=n,
                message_mac=256 * n,
                basis_mac=55 * 4 * 256 if m == "basis" else 0,
                extra_ops=n * dict(view=48, gain=32, product=16).get(m, 0),
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                scores_s=y.numel() / wall,
                scores=y.numel(),
                updates=200,
                train=int(truth.sum()),
                test=int(test.sum()),
                sha256=h,
            )
        )
    return rows


def decision(rows):
    def avg(m, k="mrr"):
        return mean(r[k] for r in rows if r["method"] == m)

    if avg("full") < 0.25:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view")
        >= max(
            max(avg(m) for m in ("product", "none", "gain")) + 0.01,
            max(avg(m) for m in ("full", "basis")) - 0.01,
        )
        and avg("view", "bytes") < min(avg(m, "bytes") for m in ("full", "basis"))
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
