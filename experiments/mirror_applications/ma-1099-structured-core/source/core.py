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


def rotate(x, a):
    for i, angles in enumerate(a.split(4, 1)):
        idx = t.arange(8).reshape(-1, 2, 2**i).transpose(1, 2).reshape(-1, 2)
        l, r = x[:, idx[:, 0]], x[:, idx[:, 1]]
        c, s = angles.cos()[..., None], angles.sin()[..., None]
        x = t.stack([l * c - r * s, l * s + r * c], 2).flatten(1, 2)[
            :, idx.flatten().argsort()
        ]
    return x


def delta(m, p, seed):
    if m == "vera":
        g = t.Generator().manual_seed(seed)
        u, v = t.randn(64, 8, generator=g) / 8, t.randn(8, 64, generator=g) / 8
        return (p[0][:, :64, None] * u * p[0][:, None, 64:]) @ v
    if len(p) == 2:
        return p[0] @ p[1]
    u, v, c = p
    if m == "dense":
        return u @ c @ v
    h = t.diag_embed(c[:, :8])
    if m != "diag":
        a, b = c[:, 8:].chunk(2, 1)
        h = rotate(rotate(h, a).mT, b).mT
    return u @ h @ v


def pack(m, seed, b, p):
    h = json.dumps(
        dict(
            method=m,
            seed=seed,
            shapes=[list(x.shape) for x in b + p],
            tasks=list(range(10)),
            scale=16,
            dtype="float64",
            activation="relu",
        )
    ).encode()
    assert len(h) <= 512
    return h.ljust(512) + b"".join(x.contiguous().numpy().tobytes() for x in b + p)


def load(blob):
    h = json.loads(blob[:512])
    a = t.frombuffer(bytearray(blob[512:]), dtype=t.float64)
    xs = [
        x.view(s)
        for x, s in zip(
            a.split([int(t.tensor(s).prod()) for s in h["shapes"]]), h["shapes"]
        )
    ]
    return xs[:6], delta(h["method"], xs[6:], h["seed"])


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
    rows = []
    hidden = (train @ b[0].T + b[1]).relu()
    pos = (1 - labels).sum(1) / labels.sum(1)
    for m in [
        "rank4",
        "rank1",
        "rank2",
        "out",
        "in",
        "diag",
        "g8",
        "g24",
        "dense",
        "vera",
    ]:
        if m.startswith("rank"):
            k = int(m[-1])
            p = [t.zeros(10, 64, k), t.randn(10, k, 64) / 8]
            n = 2
        else:
            n = 1
            if m == "out":
                p = [u[:, :2], t.zeros(10, 2, 64)]
            elif m == "in":
                p = [t.zeros(10, 64, 2), v[:2]]
            elif m == "vera":
                p = [t.cat([t.zeros(10, 64), t.ones(10, 8)], 1)]
            else:
                p = [
                    u,
                    v,
                    t.zeros(
                        dict(diag=(10, 8), dense=(10, 8, 8), g8=(10, 16), g24=(10, 32))[
                            m
                        ]
                    ),
                ]
        params = p[:1] if m == "in" else p[-n:]
        opt = t.optim.Adam([x.requires_grad_() for x in params], lr=0.01)

        def metrics(d):
            logits = pred(b, test, d)

            def bal(x):
                return sum((x * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

            return bal((logits > 0) == z), bal(
                loss(logits, z.double(), reduction="none")
            )

        start = now()
        for step in range(200):
            opt.zero_grad()
            d = delta(m, p, seed)
            logits = ((hidden @ (b[2] + d).mT + b[3]).relu() @ b[4].T + b[5]).squeeze(
                -1
            )
            loss(logits, labels, pos_weight=pos[:, None]).backward()
            opt.step()
            if step == 99:
                early = metrics(delta(m, [x.detach() for x in p], seed))[0]
        elapsed = now() - start
        p = [x.detach() for x in p]
        blob = pack(m, seed, b, p)
        start = now()
        bb, d = load(blob)
        cold = now() - start
        assert t.equal(d, delta(m, p, seed)) and all(
            t.equal(x, y) for x, y in zip(b, bb)
        )
        acc, nll = metrics(d)
        start = now()
        for _ in range(20):
            pred(bb, test, d)
        warm = (now() - start) / 20
        if m == "rank4":
            source = elapsed
            start = now()
            u = canon(t.cat(list(d[:6]), 1), 8)[0].contiguous()
            v = canon(d[:6].flatten(0, 1), 8)[2].contiguous()
            build = now() - start
        shared = m in ("out", "in", "diag", "dense", "g8", "g24")
        rows.append(
            dict(
                seed=seed,
                method=m,
                accuracy=acc[6:].mean().item(),
                early=early[6:].mean().item(),
                nll=nll[6:].mean().item(),
                bytes=len(blob),
                per_task=sum(x.numel() for x in params) * 8 // 10,
                base_s=base_time,
                fit_s=elapsed,
                source_s=source if shared else 0,
                build_s=build if shared else 0,
                cold_s=cold,
                warm_s=warm,
                updates=200,
                train=len(i),
                test=len(j),
                mac_per_input=8256,
                tasks=json.dumps(acc.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
        print(seed, m, rows[-1]["accuracy"], flush=True)
    return rows


def decision(rows):
    def avg(m, key="accuracy"):
        a = [r[key] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("rank4") < 0.8:
        return "NOT ESTABLISHED"
    good = (
        avg("g24") >= max(avg("dense") - 0.01, avg("rank4") - 0.01, avg("diag") + 0.01)
        and avg("g24", "bytes") < avg("dense", "bytes")
        and all(
            avg("g24") > avg(m)
            for m in set(r["method"] for r in rows)
            if avg(m, "bytes") < avg("g24", "bytes")
        )
    )
    return "PROMISING" if good else "FAIL"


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
