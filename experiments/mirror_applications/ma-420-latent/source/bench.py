import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


class Model(nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.m = m
        self.register_buffer("w", w)
        if m != "fixed":
            self.z = nn.Parameter(
                t.zeros(
                    dict(shared=(1, 8), scalar=(4, 1), private=(4, 8), mirror=(4, 2))[m]
                )
            )

    def forward(self, x, j, stress=False):
        pos = t.arange(x.size(1))[None, :, None]
        freq = 10000 ** (-t.arange(8) / 8)
        a = pos * freq
        if self.m != "fixed":
            z = self.z if self.m == "shared" else self.z[j]
            if self.m == "mirror":
                z = z.repeat_interleave(4, 1)
            if self.m == "scalar":
                z = z * freq
            a = a + (pos - 2 * (pos - 15).relu() if stress else pos) * z[:, None]
        q = rotate(x[:, -1:] @ self.w[0], a[:, -1:])
        k = rotate(x @ self.w[1], a)
        return (q @ k.mT).squeeze(1) / 4

    def dump(self):
        return json.dumps([self.m, 16, 4, 10000]).encode().ljust(128) + b"".join(
            v.numpy().tobytes() for v in self.state_dict().values()
        )


def load(b):
    f = Model(json.loads(b[:128])[0], t.empty(2, 16, 16))
    data = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    for v in f.state_dict().values():
        v.copy_(data[: v.numel()].reshape_as(v))
        data = data[v.numel() :]
    assert not data.numel()
    return f


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(2, 16, 16) / 4
    teacher = Model("mirror", w).requires_grad_(False)
    teacher.z.uniform_(-0.09, 0.09)

    def sample(n, l):
        x = t.randn(n, l, 16)
        j = t.randint(4, (n,))
        return x, j, teacher(x, j, kind == "stress").softmax(-1)

    train = [sample(64, 16) for _ in range(160)]
    tests = {l: sample(256, l) for l in [16, 32, 64, 128]}

    def loss(f, x, j, y):
        return -(y * f(x, j).log_softmax(-1)).sum(1).mean()

    for m in ["fixed", "scalar", "shared", "private", "mirror"]:
        f = Model(m, w)
        elapsed = 0
        if m != "fixed":
            opt = t.optim.Adam(f.parameters(), lr=0.01)
            start = time.perf_counter()
            for data in train:
                opt.zero_grad()
                loss(f, *data).backward()
                opt.step()
            elapsed = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            x, j, _ = tests[64]
            assert t.equal(g(x, j), f(x, j))
            scores = {"l" + str(l): float(loss(g, *v)) for l, v in tests.items()}
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(x, j)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                **scores,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=160 if elapsed else 0,
                train_s=elapsed,
                eval_s=statistics.median(times[3:]),
                queries=256,
                mac_per_query=65 * 256 + 64 * 16,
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
