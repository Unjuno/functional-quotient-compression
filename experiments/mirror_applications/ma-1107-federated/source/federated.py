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

ranks = [1, 2, 4] * 2


def low(x, k):
    u, s, v = canon(x, k)
    return [u * s, v]


def aggregate(pairs):
    d = t.stack([l @ r for l, r in pairs])
    z = [canon(x, k) for x, k in zip(d, ranks)]
    u = t.linalg.eigh(t.stack([a @ a.T for a, _, _ in z]).mean(0))[1][:, -4:]
    v = t.linalg.eigh(t.stack([a.T @ a for _, _, a in z]).mean(0))[1][:, -4:]
    a, _, c = canon(u.T @ d.mean(0) @ v, 4)
    u = u @ a
    v = c @ v.T
    dense = u.T @ d @ v.T
    diag = dense.diagonal(dim1=1, dim2=2)
    res = d - u @ t.diag_embed(diag) @ v
    return dict(
        local=([], pairs),
        mean=([], [low(d.mean(0), k) for k in ranks]),
        dense=([u, v], [[x] for x in dense]),
        diag=([u, v], [[x] for x in diag]),
        private=([], [low(x, 1) for x in d]),
        view=([u, v], [[x] + low(y, 1) for x, y in zip(diag, res)]),
    )


def decode(basis, p):
    if not basis:
        return p[0] @ p[1]
    u, v = basis
    d = u @ (p[0] if p[0].ndim == 2 else p[0].diag()) @ v
    return d + p[1] @ p[2] if len(p) == 3 else d


def pack(m, ids, b, basis, clients):
    xs = b + basis + sum(clients, [])
    h = json.dumps(
        dict(
            method=m,
            ids=ids,
            ranks=[ranks[i] for i in ids],
            scale=16,
            activation="relu",
            dtype="float64",
            base=len(b),
            basis=len(basis),
            shapes=[list(x.shape) for x in xs],
        )
    ).encode()
    assert len(h) <= 512
    return h.ljust(512) + b"".join(x.numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:512])
    sh = h["shapes"]
    i = h["base"]
    j = i + h["basis"]
    v = t.frombuffer(bytearray(blob[512:]), dtype=t.float64)
    xs = [
        x.reshape(s) for x, s in zip(v.split([int(t.tensor(s).prod()) for s in sh]), sh)
    ]
    k = (len(xs) - j) // len(h["ids"])
    return xs[:i], [decode(xs[i:j], xs[l : l + k]) for l in range(j, len(xs), k)]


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
    ti = t.tensor(i)[t.randperm(len(i))].tensor_split(6)
    tj = t.tensor(j)[t.randperm(len(j))].tensor_split(6)
    pairs = []
    up = 0
    start = now()
    for idx, k in zip(ti, ranks):
        p = [t.zeros(64, k, requires_grad=True), (t.randn(k, 64) / 8).requires_grad_()]
        pairs.append(
            fit(p, lambda: pred(b, x[idx], p[0] @ p[1]), (y[idx] < 5).double())
        )
    elapsed = now() - start
    for l, p in enumerate(pairs):
        packet = pack("local", [l], [], [], [p])
        up += len(packet)
        assert t.equal(read(packet)[1][0], decode([], p))
    start = now()
    bank = aggregate(pairs)
    build = now() - start
    trials = []
    for _ in range(5):
        changed = []
        for (left, right), k in zip(pairs, ranks):
            g = t.linalg.qr(t.randn(k, k)).Q * t.exp(t.rand(k) * 2 - 1)
            changed.append([left @ g, t.linalg.solve(g, right)])
        trials.append(aggregate(changed))
    rows = []
    for m, (basis, clients) in bank.items():
        blob = pack(m, list(range(6)), b, basis, clients)
        start = now()
        bb, updates = read(blob)
        cold = now() - start
        assert all(t.equal(a, c) for a, c in zip(b, bb))
        down = 0
        standalone = []
        nll = []
        acc = []
        drift = 0
        flips = 0
        wall = 0
        for l, (idx, p, d) in enumerate(zip(tj, clients, updates)):
            packet = pack(m, [l], [], basis, [p])
            down += len(packet)
            client = pack(m, [l], b, basis, [p])
            standalone.append(len(client))
            assert (
                t.equal(d, decode(basis, p))
                and t.equal(d, read(packet)[1][0])
                and t.equal(d, read(client)[1][0])
            )
            test = x[idx]
            target = y[idx] < 5
            start = now()
            for _ in range(30):
                logits = pred(bb, test, d)
            wall += (now() - start) / 30

            def bal(q):
                return sum(q[target == c].mean().item() for c in [0, 1]) / 2

            nll.append(bal(loss(logits, target.double(), reduction="none")))
            acc.append(bal(((logits > 0) == target).double()))
            for trial in trials:
                a, c = trial[m]
                dd = decode(a, c[l])
                drift = max(drift, (dd - d).abs().max().item())
                flips += int(((pred(bb, test, dd) > 0) != (logits > 0)).sum())
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=sum(nll) / 6,
                accuracy=sum(acc) / 6,
                bytes=len(blob),
                client_bytes=json.dumps(standalone),
                uplink=up,
                downlink=down,
                drift=drift,
                flips=flips,
                fit_s=elapsed,
                base_s=base_time,
                all_methods_s=build,
                cold_s=cold,
                warm_s=wall,
                updates=100,
                train=len(i),
                test=len(j),
                mac=8256,
                client_nll=json.dumps(nll),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("local", "accuracy") < 0.7 or any(
        r["drift"] > 1e-7 or r["flips"] for r in rows
    ):
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view")
        <= min(avg("dense") - 0.01, avg("private") - 0.01, avg("local") + 0.02)
        and avg("view", "bytes") < avg("local", "bytes")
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
