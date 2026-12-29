import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        P = t.nn.Parameter
        self.trunk = P(t.randn(32, 32) / 32**0.5)
        self.w = P(t.randn(2, 4 if m == "full" else 1, 8, 32) / 32**0.5)
        if m in ["gain", "mirror"]:
            self.a = P(t.zeros(2, 4, 1, 16))
        if m == "rank":
            self.u = P(t.randn(2, 4, 8, 1) / 8**0.5)
            self.v = P(t.zeros(2, 4, 1, 32))

    def weights(self):
        if self.m == "gain":
            return self.w * (1 + self.a.repeat_interleave(2, -1))
        if self.m == "rank":
            return self.w + self.u @ self.v
        if self.m == "mirror":
            c, s = self.a.cos(), self.a.sin()
            u, v = self.w[..., ::2], self.w[..., 1::2]
            return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
        return self.w.expand(2, 4, 8, 32)

    def forward(self, x):
        a, b = self.weights()
        h = ((x @ a).sum(0) @ self.trunk).relu()
        return h @ b.mT

    def dump(self):
        return (
            json.dumps([self.m, 4, 8, 32]).encode().ljust(128)
            + t.nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    t.nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), f.parameters()
    )
    return f


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(1 if kind == "aligned" else 4, 8, 8) / 8**0.5
    xs = t.randn(300, 4, 64, 8)
    test = t.randn(4, 1024, 8)
    rep = test[:1].expand_as(test)
    ys = (xs @ w).tanh()
    y = (test @ w).tanh()
    yr = (rep @ w).tanh()
    for m in ["full", "tied", "gain", "rank", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.01)
        start = time.perf_counter()
        for x, target in zip(xs, ys):
            opt.zero_grad()
            (f(x) - target).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
            r = g(rep)
            mean = r.mean(0)
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            wall = statistics.median(times[3:])
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((out - y).square().sum() / y.square().sum()),
                ensemble=float(
                    (mean - yr.mean(0)).square().sum() / yr.mean(0).square().sum()
                ),
                diversity=float((r - mean).square().mean()),
                model=len(b),
                boundary=len(b) - 4224,
                sha=hashlib.sha256(b).hexdigest(),
                updates=300,
                train_s=train,
                eval_s=wall,
                examples=4096,
                examples_s=4096 / wall,
                mac_per_tuple=3072,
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
