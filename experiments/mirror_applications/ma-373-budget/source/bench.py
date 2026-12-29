import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
widths = [16, 32, 64, 128]
nn = t.nn


def timed(fn, n=51):
    times = []
    for _ in range(n + 8):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times[8:])


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        ws = widths if m == "private" else [128]
        self.a = nn.ParameterList([nn.Parameter(t.randn(32, h) / 32**0.5) for h in ws])
        self.b = nn.ParameterList([nn.Parameter(t.randn(h, 16) / h**0.5) for h in ws])
        if m not in ("plain", "private"):
            self.gains = nn.ParameterList(
                [
                    nn.Parameter(
                        t.ones(h if m == "all" else 1 if m == "scalar" else 16)
                    )
                    for h in widths
                ]
            )

    def hidden(self, x, i, neutral=False):
        j = i if self.m == "private" else 0
        h = widths[i]
        z = (x @ self.a[j][:, :h]).relu()
        if not neutral and hasattr(self, "gains"):
            g = self.gains[i]
            if self.m == "mirror":
                z = t.cat([z[:, :16] * g, z[:, 16:]], 1)
            elif self.m == "tail":
                z = t.cat([z[:, :-16], z[:, -16:] * g], 1)
            else:
                z = z * g
        return z, self.b[j][:h]

    def forward(self, x, i, neutral=False):
        z, w = self.hidden(x, i, neutral)
        return z @ w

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
    xs = t.randn(250, 64, 32)
    test = t.randn(1024, 32)

    def target(x):
        y = teacher(x, 3)
        return y if kind == "aligned" else y.tanh()

    ys = target(xs)
    y = target(test)
    for m in ["plain", "scalar", "tail", "all", "private", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.01)
        start = time.perf_counter()
        for x, z in zip(xs, ys):
            opt.zero_grad()
            loss = sum((f(x, i) - z).square().mean() for i in range(4)) / 4
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            for i, h in enumerate(widths):
                out = g(test, i)
                assert t.equal(out, f(test, i))
                z, w = g.hidden(test, i)
                energy = z.square().mean(0) * w.square().sum(1)
                yield dict(
                    seed=seed,
                    kind=kind,
                    mode=m,
                    width=h,
                    error=float((out - y).square().sum() / y.square().sum()),
                    model=len(b),
                    sha=hashlib.sha256(b).hexdigest(),
                    updates=250,
                    train_s=train,
                    eval_s=timed(lambda: g(test, i)),
                    examples=1024,
                    mac_per_example=48 * h,
                    utilization=float(energy.sum() ** 2 / (h * energy.square().sum())),
                    neutral=float(
                        (g(test, i, True) - y).square().sum() / y.square().sum()
                    ),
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
