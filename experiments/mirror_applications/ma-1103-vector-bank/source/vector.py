from spectrum import (
    t,
    fit,
    pred,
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


def sparse(p):
    vals, ids = p[1].topk(2, -1)
    return [p[0], ids.byte(), vals.softmax(-1)] + p[2:]


def decode(m, p, seed):
    if m.startswith("rank"):
        return p[0] @ p[1]
    if m == "vera":
        g = t.Generator().manual_seed(seed)
        u, v = t.randn(64, 8, generator=g) / 8, t.randn(8, 64, generator=g) / 8
        return (p[0][:, :64, None] * u * p[0][:, None, 64:]) @ v
    bank, ids, w = p[:3]
    h = (bank[ids.long()] * w[..., None]).sum(-2)
    if m == "gain":
        h = h * (1 + p[3][..., None])
    if m == "view":
        c, s = p[3].cos()[..., None], p[3].sin()[..., None]
        l, r = h[..., ::2], h[..., 1::2]
        h = t.stack([c * l - s * r, s * l + c * r], -1).flatten(-2)
    a, b = h.reshape(10, 2, 2, 64).unbind(1)
    return a.mT @ b


def pack(m, b, p, seed):
    xs = b + p
    header = json.dumps(
        dict(
            method=m,
            seed=seed,
            tasks=list(range(10)),
            activation="relu",
            scale=16,
            shapes=[list(x.shape) for x in xs],
            bytes=[x.element_size() for x in xs],
        )
    ).encode()
    assert len(header) <= 384
    return header.ljust(384) + b"".join(x.numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:384])
    i = 384
    a = []
    for s, k in zip(h["shapes"], h["bytes"]):
        j = i + int(t.tensor(s).prod()) * k
        a.append(
            t.frombuffer(
                bytearray(blob[i:j]), dtype=t.float64 if k == 8 else t.uint8
            ).reshape(s)
        )
        i = j
    assert i == len(blob)
    return a[:6], decode(h["method"], a[6:], h["seed"])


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
    init = [t.randn(32, 16) / 8, t.randn(10, 16, 32) * 0.01]
    rows = []
    for m in ["vb", "gain", "view", "vera", "rank1", "rank2"]:
        bank = m in ("vb", "gain", "view")
        if bank:
            p = [x.clone() for x in init] + ([] if m == "vb" else [t.zeros(10, 16)])
        elif m == "vera":
            p = [t.cat([t.zeros(10, 64), t.ones(10, 8)], 1)]
        else:
            k = int(m[-1])
            p = [t.zeros(10, 64, k), t.randn(10, k, 64) / 8]
        start = now()
        p = fit(
            [x.requires_grad_() for x in p],
            lambda: pred(b, train, decode(m, sparse(p) if bank else p, seed)),
            labels,
        )
        elapsed = now() - start
        if bank:
            p = sparse(p)
        blob = pack(m, b, p, seed)
        start = now()
        bb, d = read(blob)
        cold = now() - start
        assert all(t.equal(c, a) for c, a in zip(b, bb)) and t.equal(
            d, decode(m, p, seed)
        )
        start = now()
        for _ in range(30):
            logits = pred(bb, test, d)
        warm = (now() - start) / 30

        def score(q):
            return sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

        nll = score(loss(logits, z.double(), reduction="none"))
        acc = score((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                accuracy=acc.mean().item(),
                nll=nll.mean().item(),
                bytes=len(blob),
                vectors=4096 if bank else 0,
                indices=320 if bank else 0,
                weights=2560 if bank else 0,
                extra=1280 if m in ("gain", "view") else 0,
                used=int(p[1].unique().numel()) if bank else 0,
                base_s=base_time,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=warm,
                mac=8256,
                updates=100,
                train=len(i),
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

    if avg("rank2", "accuracy") < 0.75:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view") <= min(avg("vb") - 0.01, avg("gain") - 0.01, avg("rank1") + 0.02)
        and avg("view", "bytes") < avg("rank1", "bytes")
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
