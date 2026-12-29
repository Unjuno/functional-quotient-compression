import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def contract(l, b, r):
    z = (l @ b.reshape(*b.shape[:2], 2, 8)).reshape(2, -1, 16, 2) @ r
    return (
        z.reshape(2, -1, 2, 2, 2, 2, 4, 4)
        .permute(0, 1, 2, 4, 6, 3, 5, 7)
        .reshape(2, -1, 16, 16)
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        p = t.nn.Parameter
        self.r = p(t.randn(16, 4) / 4)
        if m == "full":
            self.w = p(t.randn(2, 4, 16, 16) / 4)
            return
        n = 4 if m == "tt" else 1
        self.left = p(t.randn(2, n, 4, 2) / 2**0.5)
        self.mid = p(t.randn(2, n, 2, 4, 2) / 2)
        self.right = p(t.randn(2, n, 2, 16) / 8**0.5)
        if m in ["gain", "mirror"]:
            self.a = p(t.zeros(2, 4, 8))

    def weights(self):
        if self.m == "full":
            return self.w
        b = self.mid
        if self.m == "gain":
            b = b * (1 + self.a.reshape(2, 4, 2, 4, 1))
        if self.m == "mirror":
            g = 1 + self.a[:, :, None, :4]
            a = self.a[:, :, None, 4:]
            c, s = g * a.cos(), g * a.sin()
            u, v = b.unbind(-1)
            b = t.stack([u * c - v * s, u * s + v * c], -1)
        return contract(self.left, b, self.right).expand(2, 4, 16, 16)

    def forward(self, x, role=None):
        p, j = (x @ self.r).softmax(-1).max(-1)
        if role is not None:
            j = t.full_like(j, role)
        u, v = self.weights()
        h = t.bmm(x[:, None], u[j]).relu()
        return p[:, None] * t.bmm(h, v[j]).squeeze(1), j

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 4]).encode().ljust(128)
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
    teacher = Model("tt" if kind == "aligned" else "full").requires_grad_(False)
    if kind == "aligned":
        teacher.left.copy_(teacher.left[:, :1].clone())
        teacher.right.copy_(teacher.right[:, :1].clone())
        teacher.mid.mul_(0.25).add_(t.randn_like(teacher.mid[:, :1]) / 2)
    x = t.randn(240, 96, 16)
    test = t.randn(1024, 16)
    ys = [teacher(a)[0] for a in x]
    target = teacher(test)[0]
    for m in ["full", "tt", "tied", "gain", "mirror"]:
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
            builds = []
            for _ in range(24):
                start = time.perf_counter()
                f.weights()
                builds.append(time.perf_counter() - start)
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
                collapse=min(
                    float(
                        (f(test, r)[0] - target).square().sum() / target.square().sum()
                    )
                    for r in range(4)
                ),
                peak_share=float(j.bincount().max() / len(j)),
                paths=int(j.unique(dim=0).size(0)),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=240,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1024,
                mac_per_example=576,
                router_macs=64,
                build_s=statistics.median(builds[3:]),
                build_macs=0
                if m == "full"
                else 2 * (1 if m == "tied" else 4) * (64 + 512),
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
