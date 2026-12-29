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


def standard(v):
    z = t.tensor(v, dtype=t.float32).log()
    return (z - z.mean()) / z.std()


class Model(nn.Module):
    def __init__(self, m, lat=None):
        super().__init__()
        self.m = m
        ws = widths if m == "private" else [128]
        self.a = nn.ParameterList([nn.Parameter(t.randn(32, h) / 32**0.5) for h in ws])
        self.b = nn.ParameterList([nn.Parameter(t.randn(h, 16) / h**0.5) for h in ws])
        if m in ("lookup", "mirror", "width"):
            self.film = nn.Parameter(t.zeros(4 if m == "lookup" else 2, 2, 16))
        if m == "mirror":
            self.register_buffer("code", standard(lat or widths))
        if m == "width":
            self.code = standard(widths)

    def forward(self, x, i):
        j = i if self.m == "private" else 0
        h = widths[i]
        y = (x @ self.a[j][:, :h]).relu() @ self.b[j][:h]
        if hasattr(self, "film"):
            g, b = (
                self.film[i]
                if self.m == "lookup"
                else self.film[0] + self.code[i] * self.film[1]
            )
            y = y * (1 + g) + b
        return y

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
    path = Path("runs/profile.json")
    if seed == 370000 and kind == "aligned":
        path.write_text(
            json.dumps([timed(lambda: teacher(test, i), 101) for i in range(4)])
        )
    lat = json.loads(path.read_text())
    for m in ["plain", "width", "lookup", "private", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m, lat)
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
                    profile_s=lat[i],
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
