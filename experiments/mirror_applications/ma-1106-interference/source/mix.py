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


def pack(m, seed, b, p, mode):
    header = json.dumps(
        dict(
            method=m,
            mode=mode,
            positive="even",
            negative="odd",
            seed=seed,
            tasks=list(range(10)),
            scale=16,
            activation="relu",
            shapes=[list(x.shape) for x in b + p],
            dtype=["f8" if x.dtype == t.float64 else "f4" for x in b + p],
        )
    ).encode()
    assert len(header) <= 384
    return header.ljust(384) + b"".join(x.numpy().tobytes() for x in b + p)


def read(blob):
    h = json.loads(blob[:384])
    a = t.frombuffer(bytearray(blob[384:]), dtype=t.float64)
    sizes = [int(t.tensor(s).prod()) for s in h["shapes"]]
    x = [v.view(s) for v, s in zip(a.split(sizes), h["shapes"])]
    return x[:6], h["method"], x[6:]


A, B = t.cartesian_prod(t.arange(0, 10, 2), t.arange(1, 10, 2)).T


def project(d):
    u = canon(d, 2)[0]
    return u @ u.mT


def ties(x):
    flat = x.flatten(-2)
    idx = flat.abs().topk(round(0.2 * flat.shape[-1])).indices
    a = t.zeros_like(flat).scatter(-1, idx, flat.gather(-1, idx))
    agree = (a * a.sum(0)) > 0
    return ((a * agree).sum(0) / agree.sum(0).clamp(min=1)).reshape(x.shape[1:])


def mix(m, p):
    u, c = p
    d = u @ c
    if m == "view":
        a, b = c[A], -c[B]
        return u @ ((a + b) * 0.5 * ((a * b).sum(-1, keepdim=True) >= 0))
    if m == "ties":
        return ties(t.stack([d[A], -d[B]]))
    return (d[A] - d[B]) / 2


def score(logits, pos, neg):
    def avg(q):
        return sum((q * w).sum(1) / w.sum(1) for w in [pos, neg]) / 2

    return avg(loss(logits, pos.double(), reduction="none")), avg((logits > 0) == pos)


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
    start = now()
    a = [
        t.zeros(10, 64, 2, requires_grad=True),
        (t.randn(10, 2, 64) / 8).requires_grad_(),
    ]
    pair = fit(a, lambda: pred(b, train, a[0] @ a[1]), labels)
    elapsed = now() - start
    d = pair[0] @ pair[1]
    rows = []
    start = now()
    proj = project(d)
    eig, u = t.linalg.eigh(proj.mean(0))
    u = u[:, -2:]
    c = u.T @ d
    calibrated = c / (1 + eig[-2:, None])
    build = now() - start
    g = t.linalg.qr(t.randn(10, 2, 2)).Q * t.tensor([0.5, 2.0])
    drift = (
        (proj - project((pair[0] @ g) @ t.linalg.solve(g, pair[1]))).abs().max().item()
    )
    native = pred(b, test, d)
    ref = native[A] - native[B]
    pos = z[A]
    neg = z[B]
    mask = pos | neg
    for m in ["direct", "logits", "shared", "calibrated", "ties", "view"]:
        p = (
            pair
            if m in ("direct", "logits")
            else [u, c if m == "shared" else calibrated]
        )
        blob = pack(m, seed, b, p, "contrast")
        start = now()
        bb, method, q = read(blob)
        assert method == m and all(t.equal(a, k) for a, k in zip(bb + q, b + p))
        ind = pred(bb, test, q[0] @ q[1])
        update = None if m == "logits" else mix(m, q)
        cold = now() - start
        individual = score(ind, z, ~z)[0]
        start = now()
        for _ in range(10):
            if m == "logits":
                values = pred(bb, test, q[0] @ q[1])
                out = values[A] - values[B]
            else:
                out = pred(bb, test, update)
        wall = (now() - start) / 10
        nll, acc = score(out, pos, neg)
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=nll.mean().item(),
                accuracy=acc.mean().item(),
                single=individual.mean().item(),
                flips=((out > 0) != (ref > 0))[mask].double().mean().item(),
                drift=drift,
                bytes=len(blob),
                base_s=base_time,
                fit_s=elapsed,
                build_s=build if p is not pair else 0,
                cold_s=cold,
                warm_s=wall,
                train=len(i),
                test=len(j),
                updates=100,
                mac_per_image=4096 + (10 if m == "logits" else 25) * 4160,
                pairs=json.dumps(nll.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("direct", "accuracy") < 0.60 or max(r["drift"] for r in rows) > 1e-7:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view") <= min(avg(m) for m in ("direct", "calibrated", "ties")) - 0.01
        and avg("view", "bytes") < avg("direct", "bytes")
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
