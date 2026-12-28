from spectrum import (
    t,
    fit,
    pred,
    canon,
    load_digits,
    train_test_split,
    loss,
    now,
    Path,
    json,
    csv,
    sys,
    hashlib,
)


def gauge(p):
    g = t.linalg.qr(t.randn(10, 2, 2)).Q * t.exp(t.rand(10, 1, 2) * 2 - 1)
    return [p[0] @ g, t.linalg.solve(g, p[1])]


def features(m, p):
    if m == "raw":
        return t.cat([x.flatten(1) for x in p], 1)
    u, s, v = canon(p[0] @ p[1], 2)
    return ((u * s[:, None]) @ v).flatten(1)


def route(m, p, q):
    a, b = [t.nn.functional.normalize(features(m, x)) for x in (p, q)]
    return (b @ a.T).argmax(1)


def decode(m, p):
    if m == "native":
        return p[0] @ p[1]
    if m == "principal":
        return (p[1] @ p[0]).reshape(10, 64, 64)
    return (p[0] @ p[1])[p[2].long()] * p[3][:, None, None]


def pack(m, b, p):
    xs = b + p
    h = json.dumps(
        dict(
            method=m,
            tasks=list(range(10)),
            activation="relu",
            scale=16,
            shapes=[list(x.shape) for x in xs],
            bytes=[x.element_size() for x in xs],
        )
    ).encode()
    assert len(h) <= 384
    return h.ljust(384) + b"".join(x.numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:384])
    a = []
    i = 384
    for s, k in zip(h["shapes"], h["bytes"]):
        j = i + int(t.tensor(s).prod()) * k
        a.append(
            t.frombuffer(
                bytearray(blob[i:j]), dtype=t.float64 if k == 8 else t.uint8
            ).reshape(s)
        )
        i = j
    assert i == len(blob)
    return a[:6], decode(h["method"], a[6:])


def run(seed):
    t.manual_seed(seed)
    x, y = load_digits(return_X_y=True)
    i, j = train_test_split(range(len(x)), test_size=0.3, stratify=y, random_state=seed)
    x = t.tensor(x) / 16
    y = t.tensor(y)
    train = x[i]
    test = x[j]
    labels = (t.arange(10)[:, None] == y[i]).double()
    z = t.arange(10)[:, None] == y[j]
    start = now()
    net = t.nn.Sequential(
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 1),
    )
    b = fit(list(net.parameters()), lambda: net(train).flatten(), (y[i] % 2).double())
    base_time = now() - start
    si, qi = train_test_split(i, test_size=0.5, random_state=seed, stratify=y[i])
    assert not set(si) & set(qi) and not set(i) & set(j)

    def adapters(idx):
        a = [
            t.zeros(10, 64, 2, requires_grad=True),
            (t.randn(10, 2, 64) / 8).requires_grad_(),
        ]
        return fit(
            a,
            lambda: pred(b, x[idx], a[0] @ a[1]),
            (t.arange(10)[:, None] == y[idx]).double(),
        )

    start = now()
    order = t.randperm(10)
    source = [v[order] for v in adapters(si)]
    source_s = now() - start
    start = now()
    sd = source[0] @ source[1]
    basis = canon(sd.flatten(1), 10)[2]
    svd = now() - start
    start = now()
    q = adapters(qi)
    fit_s = now() - start
    qd = q[0] @ q[1]
    trials = [(gauge(source), gauge(q)) for _ in range(5)]
    rows = []
    for m in ["native", "principal", "canonical", "raw", "random"]:
        precision = entropy = switch = None
        start = now()
        if m == "native":
            p = q
        elif m == "principal":
            p = [basis, qd.flatten(1) @ basis.T]
        else:
            idx = t.randint(10, (10,)) if m == "random" else route(m, source, q)
            atom = sd[idx]
            coeff = (atom * qd).sum((1, 2)) / atom.square().sum((1, 2))
            p = source + [idx.byte(), coeff]
        build = now() - start
        if len(p) == 4:
            precision = (order[idx] == t.arange(10)).double().mean().item()
            probs = t.bincount(idx) / 10
            entropy = -(probs[probs > 0] * probs[probs > 0].log2()).sum().item()
            if m != "random":
                switch = sum(int((route(m, l, r) != idx).sum()) for l, r in trials)
        blob = pack(m, b, p)
        start = now()
        bb, d = read(blob)
        cold = now() - start
        assert t.equal(d, decode(m, p)) and all(t.equal(v, w) for v, w in zip(bb, b))
        start = now()
        for _ in range(20):
            logits = pred(bb, test, d)
        warm = (now() - start) / 20

        def score(a):
            return sum((a * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

        nll = score(loss(logits, z.double(), reduction="none"))
        acc = score((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                accuracy=acc.mean().item(),
                nll=nll.mean().item(),
                bytes=len(blob),
                precision=precision,
                entropy=entropy,
                switch=switch,
                base_s=base_time,
                source_s=source_s if m != "native" else 0,
                fit_s=fit_s,
                build_s=build + (svd if m == "principal" else 0),
                cold_s=cold,
                warm_s=warm,
                mac=8256,
                updates=100,
                source_n=len(si),
                query_n=len(qi),
                test=len(j),
                task_nll=json.dumps(nll.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("native", "accuracy") < 0.75:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("canonical") <= min(avg("raw"), avg("principal")) - 0.01
        and avg("canonical", "precision") >= 0.6
        and avg("canonical", "switch") == 0
        and avg("canonical", "bytes") < avg("principal", "bytes")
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
