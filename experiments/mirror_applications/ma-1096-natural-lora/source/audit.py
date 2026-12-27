import torch as t, json, sys, io, hashlib, csv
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
    if m == "view":
        return (p[0] * p[2][:, None, :]) @ p[1]
    if m == "dense":
        return p[0] @ p[2] @ p[1]
    return p[0] @ p[1]


def pack(m, b, p):
    f = io.BytesIO()
    t.save(
        dict(
            method=m,
            base=[x.clone().contiguous() for x in b],
            params=[x.clone().contiguous() for x in p],
            tasks=list(range(10)),
            scale=16,
            activation="relu",
            threshold=0,
        ),
        f,
    )
    return f.getvalue()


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
    g = t.linalg.qr(t.randn(10, 4, 4)).Q * t.tensor([0.5, 1.0, 1.5, 2.0])

    def evaluate(pair):
        start = now()
        d = decode("native", pair)
        u, s, v = canon(d[:6].mean(0), 8)
        basis_time = now() - start
        start = now()
        basis = canon(d[:6].flatten(1), 6)[2]
        span_time = now() - start
        left, _, right = canon(d, 4)
        projections = t.stack([left @ left.mT, right.mT @ right])
        overlap = (projections[:, 6:, None] * projections[:, None, :6]).sum(
            (-1, -2)
        ) / 4
        out = []
        scores = []
        ref = pred(b, test, d) > 0
        for m in ["base", "native", "rank1", "svd1", "svd2", "span", "view", "dense"]:
            start = now()
            if m == "base":
                p = []
            elif m == "native":
                p = pair
            elif m == "rank1":
                p = rank
            elif m.startswith("svd"):
                l, h, r = canon(d, int(m[-1]))
                p = [l * h[:, None], r]
            else:
                a = (
                    [t.zeros(10, 6)]
                    if m == "span"
                    else [t.zeros(10, 8)]
                    if m == "view"
                    else [t.zeros(10, 8, 8)]
                )
                params = ([basis] if m == "span" else [u, v]) + a
                fit(
                    [a[0].requires_grad_()],
                    lambda: pred(b, train, decode(m, params)),
                    labels,
                )
                p = [x.detach() for x in params]
            fit_s = (
                now()
                - start
                + dict(
                    rank1=rank_time,
                    native=native_time,
                    svd1=native_time,
                    svd2=native_time,
                    span=span_time,
                    view=basis_time,
                    dense=basis_time,
                ).get(m, 0)
            )
            payload = pack(m, b, p)
            q = t.load(io.BytesIO(payload), weights_only=True)

            def infer():
                return pred(q["base"], test, decode(q["method"], q["params"]))

            logits = infer()
            assert t.equal(logits, pred(b, test, decode(m, p)))
            start = now()
            for _ in range(20):
                infer()
            wall = (now() - start) / 20
            scores.append(logits)
            acc = (
                sum(
                    ((logits > 0) == z).logical_and(z == c).sum(1) / (z == c).sum(1)
                    for c in [0, 1]
                )
                / 2
            )
            err = (decode(m, p) - d).flatten(1).norm(dim=1) / d.flatten(1).norm(dim=1)
            out.append(
                dict(
                    seed=seed,
                    method=m,
                    balanced=float(acc[6:].mean()),
                    error=float(err[6:].mean()),
                    agreement=float(((logits > 0) == ref)[6:].double().mean()),
                    bytes=len(payload),
                    wall_s=wall,
                    fit_s=fit_s,
                    base_s=base_time,
                    source_bank_s=native_time if m in ("span", "view", "dense") else 0,
                    train=len(i),
                    test=len(j),
                    updates=0 if m == "base" else 100,
                    mac_per_input=8256,
                    decode_mac=dict(
                        base=0,
                        native=16384,
                        rank1=4096,
                        svd1=4096,
                        svd2=8192,
                        span=24576,
                        view=32768,
                        dense=36864,
                    )[m],
                    tasks=json.dumps(acc.tolist()),
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
            )
        return out, t.stack(scores), projections, overlap

    a, l, p, o = evaluate(native)
    c, h, q, r = evaluate([native[0] @ g, t.linalg.solve(g, native[1])])
    return dict(
        seed=seed,
        rows=a,
        gauged=c,
        left=o[0].mean().item(),
        right=o[1].mean().item(),
        drift=max(
            (l - h).abs().max().item(),
            (p - q).abs().max().item(),
            (o - r).abs().max().item(),
            max(abs(i["error"] - j["error"]) for i, j in zip(a, c)),
        ),
        changed=int(((l > 0) != (h > 0)).sum()),
        base_hash=hashlib.sha256(pack("base", b, [])).hexdigest(),
    )


def verdict(records, key):
    rows = [r for a in records for r in a[key]]
    v = {
        r["method"]: sum(x["balanced"] for x in rows if x["method"] == r["method"])
        / len(records)
        for r in rows
    }
    b = {r["method"]: r["bytes"] for r in rows}
    best = max(v[m] for m in ["base", "rank1", "svd1", "svd2"] if b[m] <= b["view"])
    if v["native"] < 0.8:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if v["view"] >= max(v["native"] - 0.02, v["span"] + 0.01)
        and v["view"] > best
        and b["view"] < b["native"]
        else "FAIL"
    )


def decision(a):
    d = verdict(a, "rows")
    return (
        d
        if d == verdict(a, "gauged")
        and all(not r["changed"] and r["drift"] <= 1e-7 for r in a)
        else "NOT ESTABLISHED"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    records = []
    for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]:
        a = run(seed)
        records.append(a)
        print(seed, a["drift"], a["changed"], decision(records), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(records, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, records[0]["rows"][0], lineterminator="\n")
            w.writeheader()
            for a in records:
                w.writerows(a["rows"])
