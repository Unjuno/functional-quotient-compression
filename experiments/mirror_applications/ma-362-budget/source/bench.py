import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn
nn = t.nn
F = nn.functional
mask = t.ones(6, 6, dtype=t.bool).triu(1)
budgets = [1, 2, 4]


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.qkv = nn.Parameter(t.randn(8, 3, h, 4) / 8**0.5)
        self.o = nn.Parameter(t.randn(4 * h, 8) / (4 * h) ** 0.5)
        self.a = nn.Parameter(t.randn(8, 8 * h) / 8**0.5)
        self.b = nn.Parameter(t.randn(8 * h, 8) / (8 * h) ** 0.5)

    def forward(self, x, h, g):
        z = F.layer_norm(x, (8,))
        q, k, v = (
            (z @ self.qkv[:, :, :h].reshape(8, -1))
            .reshape(len(x), 6, 3, h, 4)
            .permute(2, 0, 3, 1, 4)
        )
        y = (
            ((q @ k.mT / 2).masked_fill(mask, -t.inf).softmax(-1) @ v)
            .transpose(1, 2)
            .flatten(2)
        )
        x = x + (y @ self.o[: 4 * h]) * g[0]
        return (
            x
            + (F.gelu(F.layer_norm(x, (8,)) @ self.a[:, : 8 * h]) @ self.b[: 8 * h])
            * g[1]
        )


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.blocks = nn.ModuleList(
            Block(h) for h in (budgets if m == "private" else [4])
        )
        if m in ["mirror", "scalar"]:
            self.g = nn.Parameter(t.ones(3, 2, 8 if m == "mirror" else 1))

    def forward(self, x, i):
        return self.blocks[i if self.m == "private" else 0](
            x, budgets[i], self.g[i] if hasattr(self, "g") else (1, 1)
        )

    def dump(self):
        return (
            json.dumps([self.m, budgets, 8, 6]).encode().ljust(128)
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
    a, b = [Model("plain").requires_grad_(False) for _ in range(2)]

    def teacher(x):
        y = a(x, 2)
        return b(y, 2) if kind == "stress" else y

    xs = t.randn(200, 16, 6, 8)
    ys = teacher(xs.flatten(0, 1)).reshape_as(xs)
    test = t.randn(128, 6, 8)
    target = teacher(test)
    for m in ["plain", "scalar", "private", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.01)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            loss = sum((f(x, i) - y).square().mean() for i in range(3)) / 3
            loss.backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            payload = f.dump()
            g = load(payload)
            for i, h in enumerate(budgets):
                out = g(test, i)
                assert t.equal(out, f(test, i))
                times = []
                for _ in range(24):
                    start = time.perf_counter()
                    g(test, i)
                    times.append(time.perf_counter() - start)
                yield dict(
                    seed=seed,
                    kind=kind,
                    mode=m,
                    heads=h,
                    error=float(
                        (out - target).square().sum() / (target - test).square().sum()
                    ),
                    model=len(payload),
                    sha=hashlib.sha256(payload).hexdigest(),
                    updates=200,
                    train_s=train,
                    eval_s=statistics.median(times[3:]),
                    tokens=768,
                    mac_per_token=304 * h,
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
