from spectrum import (
    t,
    fit,
    pred,
    canon,
    load_digits,
    loss,
    now,
    Path,
    json,
    csv,
    sys,
    hashlib,
)


def split(y, seed):
    g = t.Generator().manual_seed(seed)
    train = []
    test = []
    for c in range(6, 10):
        i = t.where(y == c)[0]
        i = i[t.randperm(len(i), generator=g)]
        train.append(i[:16])
        test.append(i[16:])
    return t.cat(train), t.cat(test)


def random_pair(seed):
    q = t.linalg.qr(t.randn(2, 64, 6, generator=t.Generator().manual_seed(seed))).Q
    return [q[0], q[1].T]


def decode(m, basis, p):
    if m == "base":
        return t.zeros(64, 64)
    if m.startswith("rank"):
        return p[0] @ p[1]
    if m == "span":
        return (p[0] @ basis[0]).reshape(-1, 64, 64)
    u, v = basis
    return u @ (p[0] if m == "dense" else t.diag_embed(p[0])) @ v


def pack(m, seed, b, basis, p, n):
    xs = b + ([] if m == "random" else basis) + [x[:n] for x in p]
    h = json.dumps(
        dict(
            method=m,
            seed=seed,
            ids=list(range(6, 6 + n)),
            scale=16,
            dtype="float64",
            activation="relu",
            shapes=[list(x.shape) for x in xs],
            codes=len(p),
        )
    ).encode()
    assert len(h) <= 384
    return h.ljust(384) + b"".join(x.numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:384])
    s = h["shapes"]
    k = len(s) - h["codes"]
    x = t.frombuffer(bytearray(blob[384:]), dtype=t.float64)
    a = [
        v.reshape(shape)
        for v, shape in zip(x.split([int(t.tensor(z).prod()) for z in s]), s)
    ]
    return a[:6], decode(
        h["method"],
        random_pair(h["seed"]) if h["method"] == "random" else a[6:k],
        a[k:],
    )


def run(seed):
    t.manual_seed(seed)
    x, y = load_digits(return_X_y=True)
    x = t.tensor(x) / 16
    y = t.tensor(y)
    src = y < 6
    xs = x[src]
    ys = y[src]
    start = now()
    net = t.nn.Sequential(
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 1),
    )
    b = fit(list(net.parameters()), lambda: net(xs).flatten(), (ys % 2).double())
    base_time = now() - start

    def factors(n, r):
        return [t.zeros(n, 64, r), t.randn(n, r, 64) / 8]

    start = now()
    pair = [p.requires_grad_() for p in factors(6, 2)]
    l, r = fit(
        pair,
        lambda: pred(b, xs, pair[0] @ pair[1]),
        (t.arange(6)[:, None] == ys).double(),
    )
    d = l @ r
    source_time = now() - start
    start = now()
    u, _, v = canon(d.mean(0), 6)
    joint = now() - start
    start = now()
    span = canon(d.flatten(1), 6)[2]
    principal = now() - start
    i, j = split(y, seed)
    labels = (t.arange(6, 10)[:, None] == y[i]).double()
    z = t.arange(6, 10)[:, None] == y[j]
    rows = []
    for m in ["base", "rank1", "rank2", "span", "random", "view", "dense"]:
        basis = {
            "span": [span],
            "random": random_pair(seed),
            "view": [u, v],
            "dense": [u, v],
        }.get(m, [])
        p = (
            []
            if m == "base"
            else factors(4, int(m[-1]))
            if m.startswith("rank")
            else [t.zeros((4, 6, 6) if m == "dense" else (4, 6))]
        )
        start = now()
        if p:
            p = fit(
                [a.requires_grad_() for a in p],
                lambda: pred(b, x[i], decode(m, basis, p)),
                labels,
            )
        elapsed = now() - start
        blob = pack(m, seed, b, basis, p, 4)
        marginal = len(blob) - len(pack(m, seed, b, basis, p, 3))
        start = now()
        bb, delta = read(blob)
        cold = now() - start
        assert all(t.equal(a, c) for a, c in zip(b, bb)) and t.equal(
            delta, decode(m, basis, p)
        )
        start = now()
        for _ in range(30):
            logits = pred(bb, x[j], delta).expand_as(z)
        wall = (now() - start) / 30

        def score(q):
            return sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

        nll = score(loss(logits, z.double(), reduction="none"))
        acc = score((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=nll.mean().item(),
                accuracy=acc.mean().item(),
                bytes=len(blob),
                increment=marginal,
                reusable=len(pack(m, seed, b, basis, p, 0)),
                mac=8256,
                source_n=len(xs),
                shots=len(i),
                test=len(j),
                updates=100 if p else 0,
                base_s=base_time,
                source_s=source_time if m in ("span", "dense", "view") else 0,
                build_s={"span": principal, "view": joint, "dense": joint}.get(m, 0),
                fit_s=elapsed,
                cold_s=cold,
                warm_s=wall,
                task_nll=json.dumps(nll.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("rank2", "accuracy") < 0.70:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view")
        <= min(avg("span") - 0.01, avg("random") - 0.01, avg("rank1") + 0.02)
        and avg("view", "increment") < avg("rank1", "increment")
        and avg("view", "bytes") < avg("span", "bytes")
        else "FAIL"
    )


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
