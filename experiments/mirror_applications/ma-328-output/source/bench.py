import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)

ranks = dict(
    one=[1] * 4,
    two=[2] * 4,
    three=[3] * 4,
    mirror=[1, 1, 2, 3],
    reverse=[3, 2, 1, 1],
    full=[0] * 4,
)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        p = t.nn.Parameter
        self.m = m
        self.emb = p(t.randn(16, 16) / 2, requires_grad=False)
        n = max(ranks[m])
        if not n:
            self.w = p(t.randn(4, 16, 16) / 4)
            return
        self.left = p(t.randn(4, n) / 2**0.5)
        self.right = p(t.randn(n, 16) / 2)
        self.mid = t.nn.ParameterList(
            [p(t.randn(r, 4 * r) / (r * 2**0.5)) for r in ranks[m]]
        )

    def weight(self, j):
        r = ranks[self.m][j]
        if not r:
            return self.w[j]
        z = (self.left[:, :r] @ self.mid[j]).reshape(16, r) @ self.right[:r]
        return z.reshape(2, 2, 2, 2, 4, 4).permute(0, 2, 4, 1, 3, 5).reshape(16, 16)

    def weights(self):
        return t.stack([self.weight(j) for j in range(4)])

    def forward(self, x):
        return x @ self.weights()

    def dump(self):
        return (
            json.dumps([self.m, ranks[self.m], 16]).encode().ljust(128)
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
    teacher = Model("mirror" if kind == "aligned" else "full").requires_grad_(False)

    def sample(*shape):
        return teacher.emb[t.randint(16, shape)] + t.randn(*shape, 16)

    xs = sample(200, 4, 32)
    test = sample(4, 512)
    ys = teacher(xs).softmax(-1)
    target = teacher(test).softmax(-1)

    def loss(z, y):
        return -(y * z.log_softmax(-1)).sum(-1).mean()

    for m in ranks:
        t.manual_seed(seed + 10000)
        f = Model(m)
        f.emb.copy_(teacher.emb)
        opt = t.optim.Adam(f.parameters(), lr=0.02)
        start = time.perf_counter()
        if True:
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
            medians = []
            for domain in range(4):
                times = []
                for j in range(24):
                    start = time.perf_counter()
                    ((g.emb[j % 16] + test[0, j]) @ g.weight(domain)).softmax(-1)
                    times.append(time.perf_counter() - start)
                medians.append(statistics.median(times[3:]))
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(loss(out, target)),
                collapse=collapse,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=200,
                train_s=train,
                eval_s=statistics.mean(medians),
                active_rank=statistics.mean(ranks[m]),
                tokens=2048,
                mac_per_token=256,
                build_macs=statistics.mean(16 * r * r + 256 * r for r in ranks[m]),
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
