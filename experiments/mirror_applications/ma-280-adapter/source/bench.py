import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def kron(s, b):
    return (
        (s[:, None, :, None, :, None] * b[:, :, None, :, None, :])
        .sum(0)
        .reshape(8, 16, 16)
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        P = t.nn.Parameter
        if m == "lora":
            self.u = P(t.randn(8, 16, 2) / 4)
            self.v = P(t.randn(8, 2, 16) / 2)
            return
        self.s = P(t.randn(2 if m == "compacter" else 1, 4, 4) / 2)
        if m == "compacter":
            self.u = P(t.randn(2, 8, 4, 1) / 2)
            self.v = P(t.randn(2, 8, 1, 4) / 2)
            return
        self.b = P(t.randn(1, 8 if m == "independent" else 1, 4, 4) / 2)
        if m != "independent":
            self.a = P(t.zeros(8, 4))

    def forward(self):
        if self.m == "lora":
            return self.u @ self.v
        if self.m == "compacter":
            return kron(self.s, self.u @ self.v)
        b = self.b
        if self.m == "gain":
            b = b * (1 + self.a[:, :, None])
        if self.m == "mirror":
            g = 1 + self.a[:, :2, None]
            a = self.a[:, 2:, None]
            c, s = g * a.cos(), g * a.sin()
            u, v = b[:, :, ::2], b[:, :, 1::2]
            b = t.stack([u * c - v * s, u * s + v * c], 3).flatten(2, 3)
        return kron(self.s, b)

    def dump(self):
        return (
            json.dumps([self.m, 8, 4, 16]).encode().ljust(128)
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
    s = t.randn(1, 4, 4) / 2
    b = t.randn(1, 1, 4, 4) / 2
    d = t.eye(2) + 0.3 * t.randn(8, 2, 2, 2)
    b = t.stack([t.block_diag(*p) for p in d]) @ b
    if kind == "stress":
        b = t.randn(1, 8, 4, 4) / 2
    w = kron(s, b)
    x = t.randn(8, 256, 16)
    y = x @ w
    for m in ["independent", "compacter", "lora", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.04)
        start = time.perf_counter()
        for _ in range(250):
            opt.zero_grad()
            (f() - w).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = x @ g()
            assert t.equal(out, x @ f())
            times = []
            for _ in range(24):
                start = time.perf_counter()
                x @ g()
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((out - y).square().sum() / y.square().sum()),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=250,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=2048,
                projection_macs=2048 * 256,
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
