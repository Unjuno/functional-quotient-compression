import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def blocks(x, w):
    return t.einsum("rbngi,rgij->rbngj", x, w)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m == "dense":
            self.w = t.nn.Parameter(t.randn(2, 4, 1, 16, 16) / 4)
            return
        self.w = t.nn.Parameter(t.randn(2, 2, 4 if m == "full" else 1, 4, 4, 4) / 2)
        if m in ["mirror", "gain"]:
            self.a = t.nn.Parameter(t.zeros(2, 4, 1, 1, 4, 2))

    def mix(self, x, i):
        if self.m == "dense":
            return x @ self.w[i]
        y = blocks(x.unflatten(-1, (4, 4)), self.w[i, 0])
        if self.m == "gain":
            y = y * (1 + self.a[i].repeat_interleave(2, -1))
        if self.m == "mirror":
            c, s = self.a[i].cos(), self.a[i].sin()
            u, v = y[..., ::2], y[..., 1::2]
            y = t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
        return blocks(y.transpose(-2, -1), self.w[i, 1]).flatten(-2)

    def forward(self, x):
        return self.mix(self.mix(x.mT, 0).mT, 1)

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 4]).encode().ljust(128)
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
    teacher = Model("full").requires_grad_(False)
    if kind == "aligned":
        teacher.w.mul_(0.25).add_(t.randn_like(teacher.w[:, :, :1]) / 2)
    xs = t.randn(160, 4, 8, 16, 16)
    test = t.randn(4, 128, 16, 16)
    ys = [teacher(x).softmax(-1) for x in xs]
    target = teacher(test).softmax(-1)

    def loss(x, y):
        return -(x.log_softmax(-1) * y).sum(-1).mean()

    for m in ["full", "dense", "tied", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.03)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            loss(f(x), y).backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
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
                nll=float(loss(out, target)),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=160,
                train_s=train,
                eval_s=wall,
                tokens=8192,
                tokens_s=8192 / wall,
                mac_per_token=512 if m == "dense" else 256,
                view_mults_per_token=dict(gain=32, mirror=64).get(m, 0),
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
