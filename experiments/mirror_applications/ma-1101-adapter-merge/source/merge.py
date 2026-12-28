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
            union=list(range(5)),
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
    return x[:6], decode(h["method"], x[6:])


def decode(m, p):
    if not p:
        return t.zeros(64, 64)
    if len(p) == 2:
        return p[0] @ p[1]
    u, v, c = p
    return u @ (t.diag_embed(c) if m == "view" else c) @ v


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
    for m in ["base", "independent", "view", "ctm4", "ctm8", "ctm16", "svd2"]:
        start = now()
        if m == "base":
            p = []
        elif m == "independent":
            p = pair
        elif m == "svd2":
            u, s, v = canon(d[:5].mean(0), 2)
            p = [u * s, v]
        elif m == "view":
            u, _, v = canon(d.mean(0), 8)
            p = [u, v, (u.T @ d @ v.T).diagonal(dim1=1, dim2=2)]
        else:
            k = int(m[3:])
            u = canon(t.cat(list(d), 1), k)[0]
            v = canon(d.flatten(0, 1), k)[2]
            p = [u, v, u.T @ d @ v.T]
        build = now() - start
        for mode in ["retrieve", "merge"]:
            if mode == "retrieve" and m == "svd2":
                continue
            bb = b
            pp = p
            key = m
            if mode == "merge" and m == "independent":
                bb = b.copy()
                bb[2] = b[2] + d[:5].mean(0)
                pp = []
                key = "dense_mean"
            elif mode == "merge" and len(p) == 3:
                pp = p[:2] + [p[2][:5].mean(0)]
            blob = pack(key, seed, bb, pp, mode)
            start = now()
            base, delta = read(blob)
            cold = now() - start
            assert t.equal(delta, decode(key, pp)) and all(
                t.equal(x, y) for x, y in zip(base, bb)
            )
            start = now()
            for _ in range(30):
                logits = pred(base, test, delta)
            wall = (now() - start) / 30
            target = z if mode == "retrieve" else (y[j] < 5)[None, :]
            logits = logits.expand_as(target)

            def score(q):
                return (
                    sum(
                        (q * (target == c)).sum(1) / (target == c).sum(1)
                        for c in (0, 1)
                    )
                    / 2
                )

            nll = score(loss(logits, target.double(), reduction="none"))
            acc = score((logits > 0) == target)
            rank = (
                t.linalg.matrix_rank(d[:5].mean(0) if key == "dense_mean" else delta)
                .double()
                .mean()
            )
            rows.append(
                dict(
                    seed=seed,
                    method=key,
                    mode=mode,
                    accuracy=acc.mean().item(),
                    nll=nll.mean().item(),
                    rank=rank.item(),
                    bytes=len(blob),
                    base_s=base_time,
                    fit_s=elapsed if m != "base" else 0,
                    build_s=build,
                    cold_s=cold,
                    warm_s=wall,
                    train=len(i),
                    test=len(j),
                    updates=100 if m != "base" else 0,
                    mac=8384,
                    task_nll=json.dumps(nll.tolist()),
                    sha384=hashlib.sha384(blob).hexdigest(),
                )
            )
    return rows


def decision(rows):
    def avg(m, mode, k="nll"):
        a = [r[k] for r in rows if r["method"] == m and r["mode"] == mode]
        return sum(a) / len(a)

    if (
        avg("independent", "retrieve", "accuracy") < 0.75
        or avg("dense_mean", "merge", "accuracy") < 0.55
    ):
        return "NOT ESTABLISHED"

    def cost(m):
        return avg(m, "retrieve", "bytes")

    good = (
        avg("view", "retrieve") <= avg("independent", "retrieve") + 0.02
        and avg("view", "merge") <= avg("dense_mean", "merge") + 0.02
        and cost("view") < cost("independent")
        and not any(
            cost(m) < cost("view")
            and all(avg(m, k) <= avg("view", k) for k in ("retrieve", "merge"))
            for m in ["ctm4", "ctm8", "ctm16"]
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
