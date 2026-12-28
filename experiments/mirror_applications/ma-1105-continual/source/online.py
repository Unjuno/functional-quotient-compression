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

methods = [
    "native",
    "rank1",
    "rank2",
    "fixed",
    "drift",
    "shared",
    "private1",
    "private2",
]


def low(d, k):
    u, s, v = canon(d, k)
    return [u * s[..., None, :], v]


def delta(p):
    if len(p) == 2:
        return p[0] @ p[1]
    return p[0] @ p[1] + p[2] @ p[3]


def step(m, p, pair, u):
    if m in methods[:3]:
        new = pair if m == "native" else low(delta(pair), int(m[-1]))
        return [t.cat([x, y]) for x, y in zip(p, new)] if p else new
    d = delta(pair)
    if m == "fixed" and p:
        u = p[0]
    if m == "drift" and p:
        return [u, t.cat([p[1], u.T @ d])]
    if p:
        d = t.cat([delta(p), d])
    c = u.T @ d
    return [u, c] + (low(d - u @ c, int(m[-1])) if m.startswith("private") else [])


def pack(m, order, b, p):
    xs = b + p
    h = json.dumps(
        dict(
            method=m,
            tasks=order,
            scale=16,
            activation="relu",
            dtype="float64",
            shapes=[list(x.shape) for x in xs],
        )
    ).encode()
    assert len(h) <= 384
    return h.ljust(384) + b"".join(x.numpy().tobytes() for x in xs)


def read(blob):
    shapes = json.loads(blob[:384])["shapes"]
    v = t.frombuffer(bytearray(blob[384:]), dtype=t.float64)
    a = [
        x.reshape(s)
        for x, s in zip(v.split([int(t.tensor(s).prod()) for s in shapes]), shapes)
    ]
    return a[:6], delta(a[6:])


def metrics(logits, z):
    def bal(q):
        return sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

    return bal(loss(logits, z.double(), reduction="none")), bal((logits > 0) == z)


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
    order = t.randperm(10).tolist()
    future = metrics(pred(b, test, t.zeros(64, 64)).expand_as(z), z)[0]
    states = {m: [] for m in methods}
    first = {m: [] for m in methods}
    cov = t.zeros(64, 64)
    rows = []
    for n, digit in enumerate(order, 1):
        start = now()
        p = [
            t.zeros(1, 64, 4, requires_grad=True),
            (t.randn(1, 4, 64) / 8).requires_grad_(),
        ]
        pair = fit(p, lambda: pred(b, train, delta(p)), labels[digit : digit + 1])
        elapsed = now() - start
        start = now()
        d = delta(pair)[0]
        cov += d @ d.T
        u = t.linalg.eigh(cov)[1][:, -4:].flip(1)
        u = u * u.gather(0, u.abs().argmax(0, keepdim=True)).sign()
        build = now() - start
        for m in methods:
            start = now()
            states[m] = step(m, states[m], pair, u)
            blob = pack(m, order[:n], b, states[m])
            update = now() - start
            start = now()
            bb, dd = read(blob)
            cold = now() - start
            assert t.equal(dd, delta(states[m])) and all(
                t.equal(a, c) for a, c in zip(b, bb)
            )
            start = now()
            for _ in range(5):
                logits = pred(bb, test, dd)
            warm = (now() - start) / 5
            scores, acc = metrics(logits, z[order[:n]])
            flips = (
                float(((logits[:-1] > 0) != t.stack(first[m])).double().mean())
                if n > 1
                else 0
            )
            first[m].append(logits[-1] > 0)
            moving = m in methods[4:]
            rows.append(
                dict(
                    seed=seed,
                    step=n,
                    digit=digit,
                    method=m,
                    nll=scores.mean().item(),
                    accuracy=acc.mean().item(),
                    new_nll=scores[-1].item(),
                    future_nll=future[digit].item(),
                    flips=flips,
                    bytes=len(blob),
                    cov_bytes=len(cov.numpy().tobytes()) if moving else 0,
                    base_s=base_time,
                    fit_s=elapsed,
                    build_s=build if moving or (m == "fixed" and n == 1) else 0,
                    rewrite_s=update,
                    cold_s=cold,
                    warm_s=warm,
                    train=len(i),
                    test=len(j),
                    mac=8256,
                    updates=100,
                    sha256=hashlib.sha256(blob).hexdigest(),
                )
            )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["step"] == 10 and r["method"] == m]
        return sum(a) / len(a)

    if avg("native", "accuracy") < 0.75:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("private1") <= min(avg("native") + 0.02, avg("rank2") - 0.01)
        and avg("private1", "flips") <= 0.01
        and avg("private1", "bytes") < avg("native", "bytes")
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
