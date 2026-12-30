import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def chart(x, w, sign=1):
    a, b = x.chunk(2, -1)
    return torch.cat([a, b + sign * (a @ w).tanh()], -1)


def steer(x, w, d):
    return chart(chart(x, w) + d[:, None], w, -1)


def encode(w, b, x, y, m):
    if m == "linear":
        return pack((y - x).mean(1))
    t = (chart(y, w) - chart(x, w)).mean(1)
    if m == "full":
        return pack(w, t)
    k = dict(zero=0, two=2, mirror=4, eight=8)[m]
    z = t @ b.T
    for _ in range(8):
        r = t - z @ b
        idx = r.abs().topk(k).indices
        v = r.gather(1, idx)
        z = (t - torch.zeros_like(r).scatter_(1, idx, v)) @ b.T
    return pack(w, b, z, v) + idx.short().numpy().tobytes()


def unpack(raw, m):
    if m in ("full", "linear"):
        return load(raw)
    k = dict(zero=0, two=2, mirror=4, eight=8)[m]
    cut = len(raw) - 128 * k
    w, b, z, v = load(raw[:cut])
    idx = torch.tensor(np.frombuffer(raw[cut:], "i2")).long().view(64, k)
    return [w, (z @ b).scatter_add_(1, idx, v)]


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(32, 32) / 32**0.5
    b = torch.linalg.qr(rand(64, 4)).Q.T
    x = rand(64, 144, 64)
    d = rand(64, 4) @ b
    idx = rand(64, 64).argsort(1)
    v = rand(64, 16)
    k = 4 if kind == "aligned" else 16
    d.scatter_add_(1, idx[:, :k], v[:, :k])
    y = steer(x, w, d)
    for m in ["full", "zero", "two", "mirror", "eight", "linear"]:
        raw = encode(w, b, x[:, :16], y[:, :16], m)

        def predict():
            p = unpack(raw, m)
            return x[:, 16:] + p[0][:, None] if m == "linear" else steer(x[:, 16:], *p)

        out, e = timed(predict)
        err = (out - y[:, 16:]).norm(dim=(1, 2)) / (y[:, 16:] - x[:, 16:]).norm(
            dim=(1, 2)
        )
        change = out - x[:, 16:]
        off = change.scatter(2, idx[:, :k][:, None].expand(-1, 128, -1), 0)
        ref = (y[:, 16:] - x[:, 16:]).scatter(
            2, idx[:, :k][:, None].expand(-1, 128, -1), 0
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            worst=float(err.max()),
            spill=float((off - ref).norm() / ref.norm()),
            model=len(raw),
            private=dict(full=256, linear=256, zero=0, two=12, mirror=24, eight=48)[m],
            mac=0 if m == "linear" else 2048,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=e,
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
