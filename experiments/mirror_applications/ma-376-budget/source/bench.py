import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
widths = list(range(16, 113, 16))
nn = t.nn


def timed(fn, n=31):
    times = []
    for _ in range(n + 8):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times[8:])


def width(tau):
    assert 0 <= tau <= 1
    return round(16 + 96 * tau)


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.a = nn.Parameter(t.randn(32, 112) / 32**0.5)
        self.b = nn.Parameter(t.randn(112, 16) / 112**0.5)
        if m != "plain":
            self.film = nn.Parameter(
                t.zeros(dict(affine=2, mirror=3, table=4, oracle=7)[m], 2, 16)
            )

    def correction(self, tau):
        if self.m in ("table", "oracle"):
            v = tau * (len(self.film) - 1)
            j = min(int(v), len(self.film) - 2)
            return self.film[j].lerp(self.film[j + 1], v - j)
        u = 2 * tau - 1
        z = self.film[0] + u * self.film[1]
        return z + u * u * self.film[2] if self.m == "mirror" else z

    def forward(self, x, tau):
        h = width(tau)
        y = (x @ self.a[:, :h]).relu() @ self.b[:h]
        if self.m == "plain":
            return y
        a, b = self.correction(tau)
        return y * (1 + a) + b

    def dump(self):
        return json.dumps([self.m, widths, 32, 16]).encode().ljust(128) + b"".join(
            v.numpy().tobytes() for v in self.state_dict().values()
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    data = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    for v in f.state_dict().values():
        v.copy_(data[: v.numel()].reshape_as(v))
        data = data[v.numel() :]
    assert not data.numel()
    return f


def run(seed, kind):
    t.manual_seed(seed)
    teacher = Model("plain").requires_grad_(False)
    xs = t.randn(200, 64, 32)
    test = t.randn(1024, 32)

    def target(x):
        y = teacher(x, 1)
        return y if kind == "aligned" else y.tanh()

    ys = target(xs)
    y = target(test)
    for m in ["plain", "affine", "table", "oracle", "mirror"]:
        grid = range(7) if m == "oracle" else range(0, 7, 2)
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.01)
        start = time.perf_counter()
        for x, z in zip(xs, ys):
            opt.zero_grad()
            loss = sum((f(x, i / 6) - z).square().mean() for i in grid) / len(grid)
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            for i, h in enumerate(widths):
                out = g(test, i / 6)
                assert t.equal(out, f(test, i / 6))
                yield dict(
                    seed=seed,
                    kind=kind,
                    mode=m,
                    width=h,
                    error=float((out - y).square().sum() / y.square().sum()),
                    model=len(b),
                    sha=hashlib.sha256(b).hexdigest(),
                    updates=200,
                    train_s=train,
                    eval_s=timed(lambda: g(test, i / 6)),
                    examples=1024,
                    mac_per_example=48 * h,
                    midpoint=bool(i % 2),
                    coordinate=i / 6,
                    train_widths=len(grid),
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
