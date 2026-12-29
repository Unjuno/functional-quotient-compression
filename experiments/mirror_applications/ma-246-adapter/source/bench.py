import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m == "hyper":
            self.code = nn.Parameter(t.randn(16, 2))
            self.gen = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 128))
        else:
            n = 16 if m == "independent" else 1
            self.u = nn.Parameter(t.randn(n, 16, 4) / 4)
            self.v = nn.Parameter(t.randn(n, 4, 16) / 2)
            if m in ["gain", "mirror"]:
                self.code = nn.Parameter(t.zeros(16, 2))

    def forward(self, x):
        if self.m == "hyper":
            w = self.gen(self.code)
            return x @ w[:, :64].reshape(16, 16, 4) @ w[:, 64:].reshape(16, 4, 16)
        h = x @ self.u
        if self.m == "gain":
            h = h * (1 + self.code[:, None].repeat_interleave(2, -1))
        if self.m == "mirror":
            a = self.code[:, None]
            c, s = a.cos(), a.sin()
            u, v = h[..., ::2], h[..., 1::2]
            h = t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
        return h @ self.v

    def dump(self):
        return (
            json.dumps([self.m, 16, 4, 16, "identity"]).encode().ljust(128)
            + nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), f.parameters()
    )
    return f


def run(seed, kind):
    t.manual_seed(seed)
    w = (
        t.randn(1, 16, 4)
        / 4
        @ (t.eye(4) + 0.3 * t.randn(16, 4, 4))
        @ (t.randn(1, 4, 16) / 2)
    )
    if kind == "stress":
        w = t.randn(16, 16, 4) / 4 @ (t.randn(16, 4, 16) / 2)
    xs = t.randn(300, 16, 16, 16)
    test = t.randn(16, 128, 16)
    target = test @ w

    @t.no_grad()
    def score(f):
        return float((f(test) - target).square().sum() / target.square().sum())

    for m in ["independent", "hyper", "tied", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.02)
        start = time.perf_counter()
        for i, x in enumerate(xs):
            opt.zero_grad()
            (f(x) - x @ w).square().mean().backward()
            opt.step()
            if i == 49:
                early = score(f)
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            assert t.equal(g(test), f(test))
            times = []
            for _ in range(56):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=score(g),
                early=early,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=300,
                train_s=train,
                eval_s=statistics.median(times[5:]),
                examples=2048,
                eval_macs=2048 * 128 + int(m == "hyper") * 16 * 1040,
                view_mults=2048 * dict(mirror=8, gain=4).get(m, 0),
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
