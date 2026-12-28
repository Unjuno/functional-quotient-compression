from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean, score
import random, re, itertools


def paths(y, seq):
    out = t.zeros_like(y[0])

    def visit(nodes):
        if len(nodes) > len(seq):
            out[nodes[0], nodes[-1]] = True
            return
        for v in edges[seq[len(nodes) - 1]][nodes[-1]]:
            if v not in nodes:
                visit(nodes + [v])

    edges = {r: [t.where(a)[0].tolist() for a in y[r]] for r in seq}
    for i in range(len(out)):
        visit([i])
    return out


def sample(names, y, n, seed):
    ids = [re.sub("^rel|[0-9]+$", "", r) for r in names]
    counts = y.sum((1, 2))
    bad = 2 * (y.flatten(1).float() @ y.mT.flatten(1).float().T) >= t.minimum(
        counts[:, None], counts
    )
    rng = random.Random(seed + n)
    groups = list(itertools.combinations(range(len(names)), n))
    rng.shuffle(groups)
    selected = []
    for g in groups:
        if len({ids[i] for i in g}) < n or any(
            bad[i, j] for i, j in itertools.combinations(g, 2)
        ):
            continue
        orders = list(itertools.permutations(g))
        rng.shuffle(orders)
        for seq in orders:
            a = paths(y, seq)
            if a.any():
                selected.append((seq, a))
                break
        if len(selected) == 192:
            break
    assert len(selected) == 192
    return t.tensor([s for s, a in selected]), t.stack([a for s, a in selected])


def mul(a, b):
    l, x, y, z = a.unbind(-1)
    r, u, v, w = b.unbind(-1)
    return t.stack(
        [
            l * r - x * u - y * v - z * w,
            l * u + x * r + y * w - z * v,
            l * v - x * w + y * r + z * u,
            l * w + x * v - y * u + z * r,
        ],
        -1,
    )


def predict(m, p, seq):
    e, r, *c = p
    if m == "rotate":
        return score(m, e, r[seq].sum(1), [])
    if m == "reverse":
        seq = seq.flip(1)
    if m == "last":
        seq = seq[:, -1:]
    h = r[seq[:, 0]]
    for i in range(1, seq.size(1)):
        if c:
            a = c[0][seq[:, i - 1], None]
            if m == "view":
                h = mul(h, t.stack([a.cos(), a.sin(), 0 * a, 0 * a], -1))
            else:
                h = h * (1 + a[..., None])
        h = mul(h, r[seq[:, i]])
    return mul(e.view(1, -1, 4, 4), h[:, None]).flatten(2) @ e.T


def run(seed):
    entities, names, y, _, _ = dataset(False)
    sets = [sample(names, y, n, seed) for n in [2, 3]]
    Path(f"runs/{seed}.json").write_text(json.dumps([s.tolist() for s, _ in sets]))
    train = [(t.arange(len(y))[:, None], y)] + [(s[:128], a[:128]) for s, a in sets]
    rows = []
    for m in ["native", "gain", "view", "rotate"]:
        t.manual_seed(seed)
        params = [
            t.randn(len(entities), 16) * 0.2,
            t.randn((len(y), 8) if m == "rotate" else (len(y), 4, 4)) * 0.2,
        ]
        if m in ("view", "gain"):
            params.append(t.zeros(len(y)))
        opt = t.optim.Adam([a.requires_grad_() for a in params], lr=0.03)

        def norm():
            return (
                params
                if m == "rotate"
                else [params[0], F.normalize(params[1], dim=-1)] + params[2:]
            )

        start = clock()
        for _ in range(200):
            opt.zero_grad()
            p = norm()
            loss = (
                sum(
                    F.binary_cross_entropy_with_logits(
                        predict(m, p, s), a.float(), pos_weight=(~a).sum() / a.sum()
                    )
                    for s, a in train
                )
                / 3
            )
            loss.backward()
            opt.step()
        elapsed = clock() - start
        p = [x.detach() for x in norm()]
        for method in ["native", "reverse", "last"] if m == "native" else [m]:
            xs, size, h, cold = codec(
                dict(method=method, entities=entities, relations=names), p
            )
            for n, (s, a) in enumerate(sets, 2):
                seq = s[128:]
                truth = a[128:]
                start = clock()
                for _ in range(10):
                    logits = predict(method, xs, seq)
                wall = (clock() - start) / 10
                assert t.equal(logits, predict(method, p, seq))
                rank = ranks(logits, truth, truth)[1, : int(truth.sum())]
                rows.append(
                    dict(
                        seed=seed,
                        method=method,
                        hops=n,
                        mrr=float(rank.reciprocal().mean()),
                        hits1=float((rank == 1).float().mean()),
                        hits10=float((rank <= 10).float().mean()),
                        rmse=float(
                            ((logits.sigmoid() - truth.float()) ** 2).mean().sqrt()
                        ),
                        bytes=size,
                        fit_s=elapsed,
                        cold_s=cold,
                        warm_s=wall,
                        scores_s=truth.numel() / wall,
                        scores=truth.numel(),
                        updates=200,
                        train=sum(a.numel() for _, a in train),
                        test=int(truth.sum()),
                        sha256=h,
                    )
                )
    return rows


def decision(rows):
    for n in (2, 3):
        if (
            mean(r["mrr"] for r in rows if r["hops"] == n and r["method"] == "native")
            < 0.2
        ):
            return "NOT ESTABLISHED"
    for n in (2, 3):

        def avg(m):
            return mean(r["mrr"] for r in rows if r["hops"] == n and r["method"] == m)

        if avg("view") < max(
            avg(m) for m in ["native", "gain", "rotate", "last"]
        ) + 0.01 or avg("view") <= avg("reverse"):
            return "FAIL"
    return "PROMISING"


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
