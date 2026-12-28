from kg import (
    t,
    F,
    fit,
    score,
    dataset,
    ranks,
    codec,
    clock,
    Path,
    sys,
    json,
    csv,
    mean,
)

configs = [
    ("native", 1),
    ("native", 2),
    ("native", 4),
    ("uniform", 4),
    ("shared", 2),
    ("shared", 4),
    ("shared", 8),
    ("rotate", 0),
]


def matrices(m, k, a, z):
    if m == "native":
        return [t.linalg.qr(a.reshape(len(a), 8 * k, 8)).Q.reshape(-1, k, 8, 8)]
    q = t.linalg.qr(a).Q
    return [q, z.softmax(-1)] if m == "shared" else [q]


def evaluate(m, xs, n):
    e, w, *p = xs
    if m == "rotate":
        return score(m, e, w, [])
    if m == "native":
        s = (e @ w.mT @ e.T).square().sum(1)
    else:
        a = (e @ w.mT @ e.T).square()
        s = (
            (p[0] @ a.flatten(1)).view(n, len(e), len(e))
            if p
            else a.mean(0).expand(n, -1, -1)
        )
    return 10 * s - 2


def check(m, xs):
    if m == "rotate":
        return None
    _, w, *p = xs
    if m == "native":
        c = (w.mT @ w).sum(1)
    else:
        weights = p[0] if p else t.full((1, len(w)), 1 / len(w))
        c = t.einsum("rk,kij->rij", weights, w.mT @ w)
    return float((c - t.eye(8)).abs().max())


def train(seed, m, k, y):
    if m == "rotate":
        return list(fit(seed, m, y)[:2])
    t.manual_seed(seed)
    e = t.randn(y.size(1), 8, requires_grad=True)
    a = t.randn(
        *((len(y), k, 8, 8) if m == "native" else (k, 8, 8)), requires_grad=True
    )
    z = t.zeros(len(y), k, requires_grad=True)
    opt = t.optim.Adam([e, a, z], lr=0.03)
    for _ in range(200):
        opt.zero_grad()
        s = evaluate(m, [F.normalize(e)] + matrices(m, k, a, z), len(y))
        F.binary_cross_entropy_with_logits(
            s, y.float(), pos_weight=(~y).sum() / y.sum()
        ).backward()
        opt.step()
    return [v.detach() for v in [F.normalize(e)] + matrices(m, k, a, z)]


def run(seed, fresh):
    entities, relations, y, test, known = dataset(fresh)
    fan = y.sum(2).amax(1)
    cut = t.quantile(fan.float(), 0.75)
    rows = []
    for m, k in configs:
        start = clock()
        xs = train(seed, m, k, y)
        elapsed = clock() - start
        a, size, h, cold = codec(
            dict(method=m, entities=entities, relations=relations, k=k), xs
        )
        start = clock()
        for _ in range(30):
            s = evaluate(m, a, len(y))
        wall = (clock() - start) / 30
        assert t.equal(s, evaluate(m, xs, len(y)))
        r, rank = ranks(s, test, known)
        high = fan[r.long()] >= cut
        rows.append(
            dict(
                seed=seed,
                method=m,
                k=k,
                mrr=float(rank.reciprocal().mean()),
                high=float(rank[high].reciprocal().mean()),
                low=float(rank[~high].reciprocal().mean()),
                hits1=float((rank == 1).float().mean()),
                hits10=float((rank <= 10).float().mean()),
                cut=float(cut),
                high_queries=int(high.sum()),
                complete=check(m, a),
                bytes=size,
                operators=size - 2048 - a[0].numel() * 4,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                scores_s=y.numel() / wall,
                scores=y.numel(),
                updates=200,
                train=int(y.sum()),
                test=int(test.sum()),
                sha256=h,
            )
        )
    return rows


def decision(rows):
    def avg(m, k, key="mrr"):
        return mean(r[key] for r in rows if (r["method"], r["k"]) == (m, k))

    if max(r["complete"] or 0 for r in rows) > 1e-5 or avg("native", 4) < 0.25:
        return "NOT ESTABLISHED"
    size = avg("shared", 4, "bytes")
    good = (
        size < avg("native", 4, "bytes")
        and avg("shared", 4) >= avg("uniform", 4) + 0.01
        and all(
            avg("shared", 4, key) >= avg("native", 4, key) - 0.01
            for key in ["mrr", "high"]
        )
        and all(
            avg("shared", 4) > avg(m, k)
            for m, k in configs
            if m in ["native", "rotate"] and avg(m, k, "bytes") < size
        )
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
