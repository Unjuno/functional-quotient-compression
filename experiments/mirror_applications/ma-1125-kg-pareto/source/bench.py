from kg import t, F, rotate, clock, Path, sys, json, csv, mean, np, hashlib
import io, random
from collections import defaultdict


def dataset(name, fresh):
    def read(split):
        for l in open("data/" + name + "/" + split + ".txt"):
            h, r, z, *d = l.split()
            yield h, r, z, int(d[0]) if d else 0

    temporal = name == "ICEWS14"
    train = list(read("train"))
    if temporal and not fresh:
        test = [x for x in train if x[-1] >= 3840]
        train = [x for x in train if x[-1] < 3840]
    else:
        test = list(read("test" if fresh else "valid"))
    e = sorted({a for h, r, z, d in train for a in (h, z)})
    rel = sorted({r for h, r, z, d in train})
    E = dict(zip(e, range(len(e))))
    R = dict(zip(rel, range(len(rel))))
    adj = defaultdict(set)
    edges = []
    for h, r, z, d in train:
        adj[h].add(z)
        edges.append([E[h], R[r], E[z], d])
    pools = [[], []]
    for h, r, z, d in test:
        if h in E and r in R and z in E and z not in adj[h] and h not in adj[z]:
            hop = any(z in adj[k] for k in adj[h])
            pools[int(hop)].append((h, r, z, d))
    keys = {(h, r, d) for p in pools for h, r, z, d in p}
    known = defaultdict(set)
    for rows in [train, test] + ([read("valid")] if fresh and not temporal else []):
        for h, r, z, d in rows:
            if (h, r, d) in keys and z in E:
                known[h, r, d].add(E[z])
    return (
        e,
        rel,
        t.tensor(edges),
        [
            [(E[h], R[r], E[z], d, list(known[h, r, d])) for h, r, z, d in p]
            for p in pools
        ],
    )


def params(m, n, k, time):
    w = dict(view=4, basis=4, rotate=8, pair=32, kraus=32, tucker=4).get(m, 16)
    shapes = [(n, 16), (k, w)]
    if m in ["view", "basis", "tucker"]:
        shapes.append((4, dict(view=8, basis=16, tucker=256)[m]))
    if time and m in ["view", "basis", "temporal"]:
        shapes.append((w,))
    return [(0.2 * t.randn(*s)).requires_grad_() for s in shapes]


def predict(m, p, x, ids=None):
    e, r, *a = p
    h = e[x[:, 0]]
    q = r[x[:, 1]]
    z = e[ids] if ids is not None else e[None]
    if m in ["view", "basis", "temporal"] and len(a) > int(m != "temporal"):
        q = q + (x[:, 3:4] * t.pi / 84).sin() * a[-1]
    if m in ["view", "basis", "tucker"]:
        q = q @ a[0]
    if m in ["rotate", "view"]:
        if ids is None:
            a, b = (rotate(h, q)[:, None] - z).chunk(2, -1)
            return -(a.square() + b.square()).sqrt().sum(-1)
        return -(rotate(h, q)[:, None] - z).unflatten(-1, (2, 8)).norm(dim=-2).sum(-1)
    if m == "pair":
        u, v = q.chunk(2, -1)
        return (
            -(
                F.normalize(h)[:, None] * u[:, None]
                - F.normalize(z, dim=-1) * v[:, None]
            )
            .abs()
            .sum(-1)
        )
    if m == "kraus":
        # Diagonal Kraus operators normalized across channels per coordinate
        a = F.normalize(q.reshape(-1, 2, 16), dim=1) * F.normalize(h)[:, None]
        return (a @ F.normalize(z, dim=-1).mT).square().sum(1) * 8
    if m == "tucker":
        y = (h[:, None] @ q.reshape(-1, 16, 16)).squeeze(1)
    elif m == "quat":
        a, b, c, d = h.chunk(4, -1)
        u, v, w, j = F.normalize(q.reshape(-1, 4, 4), dim=1).unbind(1)
        y = t.cat(
            [
                a * u - b * v - c * w - d * j,
                a * v + b * u + c * j - d * w,
                a * w - b * j + c * u + d * v,
                a * j + b * w - c * v + d * u,
            ],
            1,
        )
    else:
        a, b = h.chunk(2, -1)
        u, v = q.chunk(2, -1)
        y = t.cat([a * u - b * v, a * v + b * u], 1)
    return (y[:, None] @ z.mT).squeeze(1)


def trial(name, data, seed, m):
    e, r, train, pools = data
    t.manual_seed(seed)
    p = params(m, len(e), len(r), name == "ICEWS14")
    opt = t.optim.Adam(p, lr=0.01)
    t.manual_seed(seed + 1)
    start = clock()
    for _ in range(400):
        x = train[t.randint(len(train), (256,))]
        ids = t.cat([x[:, 2:3], t.randint(len(e), (256, 8))], 1)
        opt.zero_grad()
        F.cross_entropy(predict(m, p, x, ids), t.zeros(256, dtype=t.long)).backward()
        opt.step()
    fit = clock() - start
    buf = io.BytesIO()
    t.save((m, e, r, name, [a.detach() for a in p]), buf)
    blob = buf.getvalue()
    start = clock()
    buf.seek(0)
    method, ee, rr, graph, out = t.load(buf, weights_only=True)
    cold = clock() - start
    assert (method, ee, rr, graph) == (m, e, r, name) and all(
        t.equal(a, b) for a, b in zip(p, out)
    )
    rng = random.Random(seed)
    ranks = [[], []]
    times = []
    predict(m, out, train[:1])
    for i, pool in enumerate(pools):
        for h, k, z, d, f in rng.sample(pool, min(64, len(pool))):
            x = t.tensor([[h, k, z, d]])
            start = clock()
            s = predict(m, out, x)[0]
            times.append(clock() - start)
            assert t.isfinite(s).all()
            v = s[z].clone()
            s[f] = -t.inf
            ranks[i].append(1 + int((s > v).sum()) + 0.5 * int((s == v).sum()))
    a = sum(ranks, [])
    return dict(
        graph=name,
        seed=seed,
        method=m,
        mrr=mean(1 / v for v in a),
        hop_mrr=mean(1 / v for v in ranks[1]) if ranks[1] else None,
        hits10=mean(v <= 10 for v in a),
        queries=len(a),
        hop=len(ranks[1]),
        bytes=len(blob),
        fit_s=fit,
        cold_s=cold,
        p95_s=float(np.percentile(times, 95)),
        entities=len(e),
        relations=len(r),
        train=len(train),
        updates=400,
        train_scores=400 * 256 * 9,
        eval_scores=len(e) * len(a),
        sha256=hashlib.sha256(blob).hexdigest(),
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    name = sys.argv[2]
    data = dataset(name, mode == "fresh")
    print(name, list(map(len, data[-1])), flush=True)
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        for m in [
            "view",
            "basis",
            "rotate",
            "complex",
            "tucker",
            "pair",
            "quat",
            "kraus",
        ] + (["temporal"] if name == "ICEWS14" else []):
            row = trial(name, data, seed, m)
            print(seed, m, row["fit_s"], flush=True)
            rows.append(row)
            Path("runs/" + mode + name + ".json").write_text(json.dumps(rows, indent=2))
