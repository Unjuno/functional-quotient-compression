import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def contract(l, b, r):
    z = (l @ b.reshape(*b.shape[:2], 2, 8)).reshape(1, -1, 16, 2) @ r
    return (
        z.reshape(1, -1, 2, 2, 2, 2, 4, 4)
        .permute(0, 1, 2, 4, 6, 3, 5, 7)
        .reshape(1, -1, 16, 16)
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        p = t.nn.Parameter
        self.emb = p(t.randn(16, 16) / 2, requires_grad=False)
        if m == "embed":
            return
        if m == "full":
            self.w = p(t.randn(1, 4, 16, 16) / 4)
            return
        n = 4 if m == "tt" else 1
        self.left = p(t.randn(1, n, 4, 2) / 2**0.5)
        self.mid = p(t.randn(1, n, 2, 4, 2) / 2)
        self.right = p(t.randn(1, n, 2, 16) / 8**0.5)
        if m in ["gain", "mirror"]:
            self.a = p(t.zeros(1, 4, 8))

    def weights(self):
        if self.m == "full":
            return self.w[0]
        if self.m == "embed":
            return self.emb.T.expand(4, 16, 16)
        b = self.mid
        if self.m == "gain":
            b = b * (1 + self.a.reshape(1, 4, 2, 4, 1))
        if self.m == "mirror":
            g = 1 + self.a[:, :, None, :4]
            a = self.a[:, :, None, 4:]
            c, s = g * a.cos(), g * a.sin()
            u, v = b.unbind(-1)
            b = t.stack([u * c - v * s, u * s + v * c], -1)
        return contract(self.left, b, self.right).expand(1, 4, 16, 16)[0]

    def forward(self, x):
        return x @ self.weights()

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 16]).encode().ljust(128)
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
    teacher = Model("tt" if kind == "aligned" else "full").requires_grad_(False)
    if kind == "aligned":
        for v in (teacher.left, teacher.mid, teacher.right):
            v.copy_(v[:, :1].clone().expand_as(v))
        teacher.mid.add_(0.125 * t.randn_like(teacher.mid))

    def sample(*shape):
        return teacher.emb[t.randint(16, shape)] + t.randn(*shape, 16)

    xs = sample(200, 4, 32)
    test = sample(4, 512)
    ys = teacher(xs).softmax(-1)
    target = teacher(test).softmax(-1)

    def loss(z, y):
        return -(y * z.log_softmax(-1)).sum(-1).mean()

    for m in ["full", "embed", "tt", "tied", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        f.emb.copy_(teacher.emb)
        opt = t.optim.Adam(f.parameters(), lr=0.02)
        start = time.perf_counter()
        if m != "embed":
            for x, y in zip(xs, ys):
                opt.zero_grad()
                loss(f(x), y).backward()
                opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(g.emb, teacher.emb) and t.equal(out, f(test))
            collapse = min(float(loss(test @ w, target)) for w in g.weights())
            times = []
            for j in range(24):
                start = time.perf_counter()
                ((g.emb[j % 16] + test[0, j]) @ g.weights()[j % 4]).softmax(-1)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(loss(out, target)),
                collapse=collapse,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=0 if m == "embed" else 200,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=2048,
                mac_per_token=256,
                build_macs=0
                if m in ["full", "embed"]
                else 576 * (1 if m == "tied" else 4),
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
