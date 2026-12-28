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
from statistics import mean

counts = [1, 2, 4, 6, 8, 10]
configs = [("native", 4), ("svd", 1), ("svd", 2)] + [
    (m, k) for m in ["dense", "tt", "view", "private"] for k in (2, 4, 8, 16)
]


def low(d, k):
    u, s, v = canon(d, k)
    return [u * s[..., None, :], v]


def decode(m, p):
    if len(p) == 2:
        return p[0] @ p[1]
    u, v, c = p[:3]
    if m == "tt":
        return (u @ v.flatten(1)).reshape(len(u), 64, -1) @ c
    if m == "dense":
        return u @ c @ v
    d = (u * c[:, None, :]) @ v
    return d if m == "view" else d + p[3] @ p[4]


def encode(m, k, pair):
    if m == "native":
        return pair
    d = pair[0] @ pair[1]
    if m == "svd":
        return low(d, k)
    if m == "tt":
        u, s, v = canon(d.flatten(1), min(k, len(d)))
        a, b = low((s[:, None] * v).reshape(-1, 64), k)
        return [u, a.reshape(len(s), 64, k), b]
    if m == "dense":
        u = canon(t.cat(list(d), 1), k)[0]
        v = canon(d.flatten(0, 1), k)[2]
        return [u, v, u.T @ d @ v.T]
    u, _, v = canon(d.mean(0), k)
    p = [u, v, (u.T @ d @ v.T).diagonal(dim1=1, dim2=2)]
    return p + low(d - decode("view", p), 1) if m == "private" else p


def pack(m, f, ids, b, p):
    h = json.dumps(
        dict(
            method=m,
            family=f,
            ids=ids,
            scale=16,
            activation="relu",
            dtype="float64",
            shapes=[list(x.shape) for x in b + p],
        )
    ).encode()
    assert len(h) <= 384
    return h.ljust(384) + b"".join(x.numpy().tobytes() for x in b + p)


def read(blob):
    h = json.loads(blob[:384])
    sh = h["shapes"]
    v = t.frombuffer(bytearray(blob[384:]), dtype=t.float64)
    xs = [
        x.reshape(s) for x, s in zip(v.split([int(t.tensor(s).prod()) for s in sh]), sh)
    ]
    return xs[:6], decode(h["method"], xs[6:])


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
    order = t.randperm(10)
    rows = []
    for f in ("single", "union"):
        target = order[:, None] == y
        if f == "union":
            target = target | ((order[:, None] + 1) % 10 == y)
        start = now()
        a = [
            t.zeros(10, 64, 4, requires_grad=True),
            (t.randn(10, 4, 64) / 8).requires_grad_(),
        ]
        pair = fit(a, lambda: pred(b, train, a[0] @ a[1]), target[:, i].double())
        fit_s = now() - start
        for n in counts:
            z = target[:n, j]
            for m, k in configs:
                start = now()
                p = encode(m, k, [x[:n] for x in pair])
                build = now() - start
                blob = pack(m, f, order[:n].tolist(), b, p)
                start = now()
                bb, d = read(blob)
                cold = now() - start
                t.testing.assert_close(d, decode(m, p), rtol=0, atol=1e-12)
                assert all(t.equal(x, w) for x, w in zip(b, bb))
                start = now()
                for _ in range(3):
                    logits = pred(bb, test, d)
                warm = (now() - start) / 3

                def score(q):
                    return (
                        sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2
                    )

                nll = score(loss(logits, z.double(), reduction="none"))
                acc = score((logits > 0) == z)
                rows.append(
                    dict(
                        seed=seed,
                        family=f,
                        count=n,
                        method=m,
                        k=k,
                        nll=nll.mean().item(),
                        accuracy=acc.mean().item(),
                        bytes=len(blob),
                        bits_per_task=len(blob) * 8 / n,
                        base_s=base_time,
                        fit10_s=fit_s,
                        build_s=build,
                        cold_s=cold,
                        warm_s=warm,
                        eps=n * len(j) / warm,
                        train=len(i),
                        test=len(j),
                        mac=8256,
                        updates=100,
                        task_nll=json.dumps(nll.tolist()),
                        sha256=hashlib.sha256(blob).hexdigest(),
                    )
                )
    return rows


def frontier(rows):
    out = []
    for f in ("single", "union"):
        for n in counts:
            group = [r for r in rows if r["family"] == f and r["count"] == n]
            for m, k in configs:
                a = [r for r in group if r["method"] == m and r["k"] == k]
                q = {
                    key: mean(r[key] for r in a)
                    for key in ("nll", "accuracy", "bytes", "warm_s")
                }
                if m == "native":
                    base = q
                ok = (
                    q["nll"] <= base["nll"] + 0.02
                    and q["accuracy"] >= base["accuracy"] - 0.01
                )
                out.append(dict(family=f, count=n, method=m, k=k, eligible=ok, **q))
    return out


def decision(rows):
    a = frontier(rows)
    wins = []
    for f in ("single", "union"):
        b = [r for r in a if r["family"] == f and r["count"] == 10 and r["eligible"]]
        if b[0]["accuracy"] < 0.7:
            return "NOT ESTABLISHED"
        best = min(r["bytes"] for r in b if r["method"] not in ("view", "private"))
        wins.append(any(r["bytes"] < best for r in b))
    return "PROMISING" if all(wins) else "FAIL"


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
