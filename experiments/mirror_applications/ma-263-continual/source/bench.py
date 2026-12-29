import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def rot(x, a):
    c, s = a.cos(), a.sin()
    u, v = x[..., ::2], x[..., 1::2]
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = t.nn.Parameter(
            (t.randn(16, 16) / 4).repeat(6 if m == "independent" else 1, 1, 1)
        )
        if m in ["batch", "bias", "mirror"]:
            self.a = t.nn.Parameter(t.zeros(6, 32 if m == "batch" else 48))

    def forward(self, x, i):
        w = self.w[i if self.m == "independent" else 0]
        if not hasattr(self, "a"):
            return x @ w
        a = self.a[i]
        x = x * (1 + a[:16])
        if self.m == "mirror":
            x = rot(x, a[32:40])
        y = (x @ w) * (1 + a[16:32])
        if self.m == "mirror":
            return rot(y, a[40:])
        return y + a[32:] if self.m == "bias" else y

    def dump(self):
        return (
            json.dumps([self.m, 6, 16]).encode().ljust(128)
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
    w = t.randn(6, 16, 16) / 4
    if kind == "aligned":
        w = 0.2 * w + t.randn(16, 16) / 4
    xs = t.randn(6, 60, 32, 16)
    test = t.randn(6, 256, 16)
    target = test @ w

    def pred(f):
        return t.stack([f(x, i) for i, x in enumerate(test)])

    @t.no_grad()
    def score(f):
        return (pred(f) - target).square().sum((1, 2)) / target.square().sum((1, 2))

    for m in ["independent", "shared", "batch", "bias", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        hist = []
        start = time.perf_counter()
        for i in range(6):
            opt = t.optim.Adam(f.parameters(), lr=0.04)
            for x in xs[i]:
                opt.zero_grad()
                (f(x, i) - x @ w[i]).square().mean().backward()
                opt.step()
            hist.append(score(f))
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            assert t.equal(pred(g), pred(f))
            delta = (score(g) - t.stack(hist).diag())[:-1]
            times = []
            for _ in range(24):
                start = time.perf_counter()
                pred(g)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float(score(g).mean()),
                forget=float(delta.relu().mean()),
                positive=float((-delta).relu().mean()),
                history=t.stack(hist).tolist(),
                model=len(b),
                bytes_per_skill=len(b) / 6,
                sha=hashlib.sha256(b).hexdigest(),
                updates=360,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1536,
                mac_per_example=256,
                view_mults=dict(batch=32, bias=32, mirror=96).get(m, 0),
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
