import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        n = 3 if m in ["independent", "path"] else 1
        self.r = t.nn.Parameter(
            t.randn(3 if m == "independent" else 1, 12, 4) / 12**0.5
        )
        self.u = t.nn.Parameter(t.randn(n, 4, 12, 24) / 12**0.5)
        self.v = t.nn.Parameter(t.randn(n, 4, 24, 12) / 24**0.5)
        if m in ["gain", "mirror"]:
            self.a = t.nn.Parameter(t.zeros(3, 4, 12))

    def forward(self, x):
        h = x
        ids = []
        for i in range(3):
            p, j = (h @ self.r[i % len(self.r)]).softmax(-1).max(-1)
            ids.append(j)
            k = i % len(self.u)
            z = t.bmm(h[:, None], self.u[k, j]).squeeze(1)
            if hasattr(self, "a"):
                a = self.a[i, j]
                u, v = z[:, ::2], z[:, 1::2]
                if self.m == "gain":
                    z = z * (1 + a.repeat_interleave(2, dim=1))
                else:
                    c, s = a.cos(), a.sin()
                    z = t.stack([u * c - v * s, u * s + v * c], -1).flatten(1)
            h = h + p[:, None] * t.bmm(z.relu()[:, None], self.v[k, j]).squeeze(1)
        return h - x, t.stack(ids)

    def dump(self):
        return (
            json.dumps([self.m, 3, 4, 12, 24]).encode().ljust(128)
            + t.nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    model = Model(json.loads(b[:128])[0])
    t.nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), model.parameters()
    )
    return model


def run(seed, kind):
    t.manual_seed(seed)
    teacher = Model("path").requires_grad_(False)
    if kind == "aligned":
        for w in [teacher.u, teacher.v]:
            w.mul_(0.25).add_(t.randn_like(w[:1]) / w.size(-2) ** 0.5)
    x = t.randn(240, 96, 12)
    test = t.randn(1024, 12)
    ys = [teacher(a)[0] for a in x]
    target = teacher(test)[0]
    for m in ["independent", "path", "tied", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        net = Model(m)
        opt = t.optim.Adam(net.parameters(), lr=0.01)
        start = time.perf_counter()
        for a, y in zip(x, ys):
            opt.zero_grad()
            (net(a)[0] - y).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = net.dump()
            f = load(b)
            pred, j = f(test)
            assert all(t.equal(a, d) for a, d in zip(net(test), (pred, j)))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((pred - target).square().sum() / target.square().sum()),
                consistent=float((j[1:] == j[:-1]).float().mean()),
                paths=int(j.T.unique(dim=0).size(0)),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=240,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1024,
                mac_per_example=3 * (48 + 576),
                view_mults_per_example={"gain": 72, "mirror": 144}.get(m, 0),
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
        if r["mode"] == "interleaved":
            print(r)
