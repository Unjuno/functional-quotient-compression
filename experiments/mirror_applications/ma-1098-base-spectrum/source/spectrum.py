import torch as t, json, sys, hashlib, csv
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.nn.functional import binary_cross_entropy_with_logits as loss
from time import perf_counter as now

t.set_num_threads(1)
t.set_default_dtype(t.float64)


def fit(params, fn, y):
    opt = t.optim.Adam(params, lr=0.01)
    pos = (1 - y).sum(-1) / y.sum(-1)
    for _ in range(100):
        opt.zero_grad()
        loss(fn(), y, pos_weight=pos[..., None]).backward()
        opt.step()
    return [p.detach() for p in params]


def decode(m, p):
    if m == "base":
        return t.zeros(10, 64, 64)
    if m == "span":
        return (p[1] @ p[0]).reshape(10, 64, 64)
    if m == "diag":
        return (p[0] * p[2][:, None, :]) @ p[1]
    if m in ("core", "random"):
        return p[0] @ p[2] @ p[1]
    return p[0] @ p[1]


def pred(b, x, d):
    w, a, v, c, o, e = b
    return (
        ((x @ w.T + a).relu() @ (v + d).transpose(-1, -2) + c).relu() @ o.T + e
    ).squeeze(-1)


def canon(x, k):
    u, s, v = t.linalg.svd(x, full_matrices=False)
    u = u[..., :k]
    v = v[..., :k, :]
    signs = v.gather(-1, v.abs().argmax(-1, keepdim=True)).sign()
    return u * signs.transpose(-1, -2), s[..., :k], v * signs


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

    def learn(m, p):
        return fit(
            [a.requires_grad_() for a in p],
            lambda: pred(b, train, decode(m, p)),
            labels,
        )

    def adapter(k):
        return learn("native", [t.zeros(10, 64, k), t.randn(10, k, 64) / 8])

    start = now()
    native = adapter(4)
    native_time = now() - start
    start = now()
    rank = adapter(1)
    rank_time = now() - start
    rows = []
    for m in ["base", "rank4", "rank1", "diag", "core", "random", "span"]:
        start = now()
        basis = extract(m, b, seed, native)
        extraction = now() - start
        start = now()
        if m == "base":
            params = []
        elif m == "rank4":
            params = native
        elif m == "rank1":
            params = [x.float() for x in rank]
        else:
            c = t.zeros(
                {"span": (10, 6), "diag": (10, 64)}.get(m, (10, 8, 8)),
                requires_grad=True,
            )
            params = fit([c], lambda: pred(b, train, decode(m, basis + [c])), labels)
        fit_s = {"rank1": rank_time, "rank4": native_time, "base": 0}.get(
            m, now() - start
        )
        packed = pack(m, seed, b, (basis if m == "span" else []) + params)
        start = now()
        bb, d = load(packed)
        cold = now() - start
        expected = decode(m, basis + [x.double() for x in params])
        assert t.equal(expected, d) and all(t.equal(a, k) for a, k in zip(bb, b))
        logits = pred(bb, test, d)
        start = now()
        for _ in range(30):
            pred(bb, test, d)
        wall = (now() - start) / 30
        losses = loss(logits, z.double(), reduction="none")

        def balanced(x):
            return sum((x * (z == v)).sum(1) / (z == v).sum(1) for v in (0, 1)) / 2

        nll = balanced(losses)
        acc = balanced((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=nll[6:].mean().item(),
                accuracy=acc[6:].mean().item(),
                rank=t.linalg.matrix_rank(d[6:]).double().mean().item(),
                bytes=len(packed),
                extract_s=extraction,
                cold_s=cold,
                warm_s=wall,
                fit_s=fit_s,
                source_s=native_time if m == "span" else 0,
                base_s=base_time,
                train=len(i),
                test=len(j),
                updates=0 if m == "base" else 100,
                mac_per_input=8256,
                task_nll=json.dumps(nll.tolist()),
                task_accuracy=json.dumps(acc.tolist()),
                sha256=hashlib.sha256(packed).hexdigest(),
            )
        )
    return rows


def extract(m, b, seed, native=None):
    if m == "span":
        return [canon(decode("native", native)[:6].flatten(1), 6)[2]]
    if m in ("core", "diag"):
        u, _, v = canon(b[2], 8 if m == "core" else 64)
        return [u.contiguous(), v.contiguous()]
    if m == "random":
        gen = t.Generator().manual_seed(seed)
        q = t.linalg.qr(t.randn(2, 64, 8, generator=gen)).Q
        return [q[0], q[1].T]
    return []


def pack(m, seed, b, p):
    header = json.dumps(
        dict(
            method=m,
            seed=seed,
            tasks=list(range(10)),
            scale=16,
            activation="relu",
            shapes=[list(x.shape) for x in b + p],
            dtype=["f8" if x.dtype == t.float64 else "f4" for x in b + p],
        )
    ).encode()
    assert len(header) <= 256
    return header.ljust(256) + b"".join(x.numpy().tobytes() for x in b + p)


def load(blob):
    h = json.loads(blob[:256])
    m = h["method"]
    pos = 256
    xs = []
    for shape, kind in zip(h["shapes"], h["dtype"]):
        size = int(t.tensor(shape).prod()) * int(kind[-1])
        x = t.frombuffer(
            bytearray(blob[pos : pos + size]),
            dtype=t.float64 if kind == "f8" else t.float32,
        )
        xs.append(x.reshape(shape).double())
        pos += size
    assert pos == len(blob)
    b = xs[:6]
    basis = [] if m == "span" else extract(m, b, h["seed"])
    return b, decode(m, basis + xs[6:])


def decision(rows):
    methods = set(r["method"] for r in rows)

    def mean(m, k):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if mean("rank4", "accuracy") < 0.8:
        return "NOT ESTABLISHED"
    n = {m: mean(m, "nll") for m in methods}
    return (
        "PROMISING"
        if n["core"]
        <= min(
            n["diag"] - 0.01, n["random"] - 0.01, n["span"] + 0.01, n["rank1"] + 0.01
        )
        and mean("core", "bytes") == mean("rank1", "bytes")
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
