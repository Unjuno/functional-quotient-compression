import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
diag = t.eye(4, dtype=t.bool)
i, j = (~diag).nonzero(as_tuple=True)


def factors(s, u, v):
    return (
        (
            s[:, None, :, None, :, None]
            * u[:, :, None, :, None, None]
            * v[:, :, None, None, None, :]
        )
        .sum(0)
        .reshape(-1, 16, 16)
    )


def view(x, a, m):
    if m == "gain":
        return x * (1 + a.repeat_interleave(2, -1))
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.s = t.nn.Parameter(t.randn(2, 4, 4) / 2)
        self.b = t.nn.Parameter(
            t.randn(2, 2, dict(independent=12, split=4).get(m, 1), 4) / 2
        )
        if m in ["gain", "mirror"]:
            self.a = t.nn.Parameter(t.zeros(2, 2, 4, 2))

    def forward(self):
        u, v = view(self.b, self.a, self.m) if hasattr(self, "a") else self.b
        if self.m == "independent":
            w = factors(self.s, u, v)
            grid = w.new_zeros(4, 4, 16, 16)
            grid[i, j] = w
            grid[diag] = (grid.sum(0) + grid.sum(1)) / 6
            return grid
        return factors(
            self.s,
            u.expand(2, 4, 4).repeat_interleave(4, 1),
            v.expand(2, 4, 4).repeat(1, 4, 1),
        ).reshape(4, 4, 16, 16)

    def dump(self):
        return (
            json.dumps([self.m, 4, 2, "off-diagonal"]).encode().ljust(128)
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
    s = t.randn(2, 4, 4) / 2
    b = t.randn(2, 2, 1, 4) / 2
    u, v = b + 0.35 * t.randn(2, 2, 4, 4) / 2
    u = u.repeat_interleave(4, 1)
    v = v.repeat(1, 4, 1)
    if kind == "stress":
        u, v = b + 0.35 * t.randn(2, 2, 16, 4) / 2
    w = factors(s, u, v).reshape(4, 4, 16, 16)
    x = t.randn(4, 4, 128, 16)
    y = x @ w
    for m in ["independent", "shared", "split", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.04)
        start = time.perf_counter()
        for _ in range(300):
            opt.zero_grad()
            (f()[i, j] - w[i, j]).square().mean().backward()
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

            def err(mask):
                return float(
                    (out[mask] - y[mask]).square().sum() / y[mask].square().sum()
                )

            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=err(diag),
                seen=err(~diag),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=300,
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
