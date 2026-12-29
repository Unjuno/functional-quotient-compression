import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
mask = t.ones(6, 6, dtype=t.bool).triu(1)


def rot(x, a):
    z = t.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    return t.view_as_real(z * t.exp(t.tensor(1j * a))).flatten(-2)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        p = t.nn.Parameter
        if m == "full":
            self.w = p(t.randn(3, 4, 8, 4) / 8**0.5)
            return
        self.w = p(t.randn(3, 4 if m == "eq" else 1, 4, 2, 2) / 8**0.5)
        if m in ("mirror", "gain", "free"):
            self.a = p(t.zeros(2, 4))
        if m == "free":
            self.b = p(t.zeros(2, 4))

    def coefficients(self):
        z = t.view_as_complex(self.w).expand(3, 4, 4, 2)
        if self.m == "tied" or self.m == "eq":
            return z
        if self.m == "mirror":
            v = t.exp(1j * self.a)
        elif self.m == "gain":
            v = 1 + self.a
        else:
            v = 1 + self.a + 1j * self.b
        return z * t.stack([v[0], t.ones_like(v[0]), v[1]])[:, :, None, None]

    def forward(self, x):
        if self.m == "full":
            w = self.w
        else:
            z = self.coefficients()
            a, b = z.real, z.imag
            w = (
                t.stack([a, b, -b, a], -1)
                .reshape(3, 4, 4, 2, 2, 2)
                .transpose(3, 4)
                .reshape(3, 4, 8, 4)
            )
        q, k, v = (x[:, None, None] @ w).unbind(1)
        return (q @ k.mT / 2).masked_fill(mask, -t.inf).softmax(-1) @ v

    def dump(self):
        return (
            json.dumps([self.m, 4, 8, 4, 6]).encode().ljust(128)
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
    teacher = Model("eq" if kind == "aligned" else "full").requires_grad_(False)
    if kind == "aligned":
        base = Model("mirror").requires_grad_(False)
        base.a.uniform_(-1, 1)
        teacher.w.copy_(
            t.view_as_real(base.coefficients()) + 0.05 * t.randn_like(teacher.w)
        )
    xs = t.randn(240, 16, 6, 8)
    test = t.randn(128, 6, 8)
    ys = teacher(xs.flatten(0, 1)).reshape(240, 16, 4, 6, 4)
    target = teacher(test)

    def loss(out):
        return float((out - target).square().sum() / target.square().sum())

    for m in ["full", "eq", "tied", "gain", "free", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.025)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            (f(x) - y).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
            error = max(
                float((g(rot(test, a)) - rot(out, a)).norm() / out.norm())
                for a in [0.73, -1.8]
            )
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=loss(out),
                collapse=min(map(loss, out.chunk(4, 1))),
                error=error,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=240,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=768,
                mac_per_token=4 * (3 * 8 * 4 + 2 * 6 * 4),
                cache=2 * out.numpy().nbytes,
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
