import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
mask = t.ones(8, 8, dtype=t.bool).triu(1)


def attention(q, k, v):
    s = q @ k.mT / 12**0.5
    return s.masked_fill(mask, -t.inf).softmax(-1) @ v, s


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = t.nn.Parameter(
            t.randn(dict(full=3, qk=2, kv=2).get(m, 1), 12, 12) / 12**0.5
        )
        if m in ["gain", "mirror"]:
            self.a = t.nn.Parameter(t.zeros(2, 6))

    def view(self, x, i):
        if not hasattr(self, "a"):
            return x
        a = self.a[i]
        if self.m == "gain":
            return x * (1 + a.repeat_interleave(2))
        c, s = a.cos(), a.sin()
        u, v = x[..., ::2], x[..., 1::2]
        return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)

    def forward(self, x):
        k = x @ self.w[0]
        q = x @ self.w[1] if self.m in ["full", "kv"] else self.view(k, 0)
        v = x @ self.w[-1] if self.m in ["full", "qk"] else self.view(k, 1)
        return (*attention(q, k, v), k, v)

    def dump(self):
        return (
            json.dumps([self.m, 8, 12]).encode().ljust(128)
            + self.w.detach().numpy().tobytes()
            + (self.a.detach().numpy().tobytes() if hasattr(self, "a") else b"")
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    z = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    with t.no_grad():
        f.w.copy_(z[: f.w.numel()].view_as(f.w))
        if hasattr(f, "a"):
            f.a.copy_(z[-12:].view_as(f.a))
    return f


def run(seed, kind):
    t.manual_seed(seed)
    k, q, v = t.randn(3, 12, 12) / 12**0.5
    if kind == "aligned":
        a = t.randn(12, 12)
        q = k @ t.matrix_exp(0.25 * (a - a.T))
        v = k + 0.15 * v
    xs = t.randn(200, 16, 8, 12)
    test = t.randn(128, 8, 12)

    def teacher(x):
        return attention(x @ q, x @ k, x @ v)[0].softmax(-1)

    ys = teacher(xs)
    target = teacher(test)

    def nll(y, p):
        return -(y * p.log_softmax(-1)).sum(-1).mean()

    for m in ["full", "qk", "kv", "tied", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.03)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            nll(y, f(x)[0]).backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out, s, key, val = g(test)
            assert all(t.equal(a, d) for a, d in zip(f(test), g(test)))
            cache = key.numpy().tobytes() + (
                val.numpy().tobytes() if m in ["full", "qk"] else b""
            )
            z = t.frombuffer(bytearray(cache), dtype=t.float32).reshape(-1, *key.shape)
            assert t.equal(val, z[1] if len(z) == 2 else g.view(z[0], 1))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(nll(target, out)),
                asym=float((s - s.mT).norm() / s.norm()),
                model=len(b),
                cache=len(cache),
                sha=hashlib.sha256(b).hexdigest(),
                updates=200,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=1024,
                mac_per_token=f.w.numel() + 192,
                view_mults=dict(gain=24, mirror=48).get(m, 0),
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
