import torch as t, numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def basis(seed):
    return t.from_numpy(
        np.random.default_rng(seed).normal(size=(8, 256)).astype("f") / 8
    )


def angles(z):
    return t.stack([z.cos(), z.sin()], -1).flatten(-2)


class Model(t.nn.Module):
    def __init__(self, m, seed):
        super().__init__()
        self.m = m
        self.seed = seed
        if m != "rank":
            self.b = basis(seed)
        if m == "static":
            self.a = t.nn.Parameter(t.zeros(8))
        else:
            self.gen = t.nn.Sequential(
                t.nn.Linear(8, 32),
                t.nn.Tanh(),
                t.nn.Linear(32, dict(rank=64, direct=8).get(m, 4)),
            )

    def code(self, c):
        return self.a.expand(len(c), 8) if self.m == "static" else self.gen(c)

    def apply_code(self, z, x):
        if self.m == "rank":
            return (x @ z[:, :32].reshape(-1, 16, 2)) @ z[:, 32:].reshape(-1, 2, 16)
        if self.m == "mirror":
            z = angles(z)
        if self.m == "gain":
            z = t.stack([z, t.zeros_like(z)], -1).flatten(-2)
        return x @ (z @ self.b).reshape(-1, 16, 16)

    def forward(self, c, x):
        return self.apply_code(self.code(c), x)

    def dump(self):
        return (
            json.dumps([self.m, self.seed, 8, 32, 16]).encode().ljust(128)
            + t.nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    m, seed, *_ = json.loads(b[:128])
    f = Model(m, seed)
    t.nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), f.parameters()
    )
    return f


def run(seed, kind):
    t.manual_seed(seed)
    b = basis(seed + 10000)
    u, v = t.randn(2, 8, 4) / 8**0.5

    def teacher(c, x):
        z = (
            angles(c @ u) * (1 + 0.1 * (c @ v).repeat_interleave(2, -1))
            if kind == "aligned"
            else c @ t.cat([u, v], 1)
        )
        return x @ (z @ b).reshape(-1, 16, 16)

    cs = t.randn(240, 32, 8)
    xs = t.randn(240, 32, 8, 16)
    ys = [teacher(c, x) for c, x in zip(cs, xs)]
    test = t.randn(256, 8)
    q = t.randn(256, 8, 16)
    target = teacher(test, q)
    for m in ["static", "direct", "gain", "rank", "mirror"]:
        t.manual_seed(seed + 20000)
        f = Model(m, seed + 10000)
        opt = t.optim.Adam(f.parameters(), lr=0.015)
        start = time.perf_counter()
        for c, x, y in zip(cs, xs, ys):
            opt.zero_grad()
            (f(c, x) - y).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            buf = f.dump()
            g = load(buf)
            out = g(test, q)
            assert t.equal(out, f(test, q))
            state = g.code(test).contiguous().numpy().tobytes()
            assert t.equal(
                out,
                g.apply_code(
                    t.frombuffer(bytearray(state), dtype=t.float32).reshape(256, -1), q
                ),
            )
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test, q)
                times.append(time.perf_counter() - start)
            wall = statistics.median(times[3:])
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((out - target).square().sum() / target.square().sum()),
                model=len(buf),
                state=0 if m == "static" else len(state) // 256,
                expanded_matrix=0 if m == "rank" else 1024,
                cache=0 if m == "rank" else 8192,
                sha=hashlib.sha256(buf).hexdigest(),
                updates=240,
                train_s=train,
                eval_s=wall,
                examples=2048,
                mac_per_context=(
                    0 if m == "static" else 256 + 32 * g.code(test).size(1)
                )
                + (512 if m == "rank" else 4096),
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
