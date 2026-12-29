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
        ws = widths if m == "private" else [112]
        self.a = nn.ParameterList([nn.Parameter(t.randn(32, h) / 32**0.5) for h in ws])
        self.b = nn.ParameterList([nn.Parameter(t.randn(h, 16) / h**0.5) for h in ws])
        if m in ("mirror", "hyper"):
            self.first = nn.Linear(1, 2)
            self.last = nn.Linear(2, 32)
            nn.init.zeros_(self.last.weight)
            nn.init.zeros_(self.last.bias)
        if m == "lookup":
            self.table = nn.Parameter(t.zeros(7, 2, 16))

    def forward(self, x, tau):
        h = width(tau)
        i = round(tau * 6)
        j = i if self.m == "private" else 0
        y = (x @ self.a[j][:, :h]).relu() @ self.b[j][:h]
        if self.m in ("plain", "private"):
            return y
        if self.m == "lookup":
            a, b = self.table[i]
        else:
            u = self.first(t.tensor([2.0 * tau - 1]))
            a, b = self.last(u.sin() if self.m == "mirror" else u.tanh()).reshape(2, 16)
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
    xs = t.randn(160, 64, 32)
    test = t.randn(1024, 32)

    def target(x):
        y = teacher(x, 1)
        return y if kind == "aligned" else y.tanh()

    ys = target(xs)
    y = target(test)
    for m in ["plain", "hyper", "lookup", "private", "mirror"]:
        grid = range(7)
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
                    updates=160,
                    train_s=train,
                    eval_s=timed(lambda: g(test, i / 6)),
                    examples=1024,
                    mac_per_example=48 * h,
                    generator_bytes=0 if m in ("plain", "private") else len(b) - 21632,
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
