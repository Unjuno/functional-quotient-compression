import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn
mask = t.ones(6, 6, dtype=t.bool).triu(1)


def attend(q, k, v):
    return (q @ k.mT / 8**0.5).masked_fill(mask, -t.inf).softmax(-1) @ v


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = nn.Parameter(t.randn(4 if m == "private" else 1, 8, 24) / 8**0.5)
        if m not in ("private", "tied"):
            self.z = nn.Parameter(t.zeros(4, dict(ia3=16, film=48).get(m, 8)))

    def weights(self):
        if self.m in ("input", "mirror"):
            w = self.w * (1 + self.z[:, :, None])
            return nn.functional.normalize(w, dim=1) if self.m == "mirror" else w
        return self.w

    def forward(self, x, j):
        w = self.weights()
        y = x @ (w[j] if len(w) > 1 else w[0])
        if self.m == "film":
            a, b = self.z[j, None].chunk(2, -1)
            y = y * (1 + a) + b
        q, k, v = y.chunk(3, -1)
        if self.m == "ia3":
            a, b = self.z[j, None].chunk(2, -1)
            k, v = k * (1 + a), v * (1 + b)
        return attend(q, k, v)

    def dump(self):
        return (
            json.dumps([self.m, 4, 6, 8]).encode().ljust(128)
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
    a = Model("mirror").requires_grad_(False)
    a.z.normal_(0, 0.8)
    w = a.weights() + 0.015 * t.randn(4, 8, 24)
    other = Model("private").requires_grad_(False).weights()
    if kind == "stress":
        w = other

    def sample(n):
        x = t.randn(n, 6, 8)
        j = t.randint(4, (n,))
        return x, j, attend(*(x @ w[j]).chunk(3, -1)).softmax(-1)

    train = sample(8000)
    test, ids, y = sample(512)

    def loss(out, target=y):
        return -(target * out.log_softmax(-1)).sum(-1).mean()

    for m in ["tied", "ia3", "film", "input", "private", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.025)
        start = time.perf_counter()
        for x, j, z in zip(*(v.split(32) for v in train)):
            opt.zero_grad()
            loss(f(x, j), z).backward()
            opt.step()
        elapsed = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test, ids)
            assert t.equal(out, f(test, ids))
            collapse = min(float(loss(g(test, t.full_like(ids, i)))) for i in range(4))
            times = []
            for _ in range(39):
                start = time.perf_counter()
                g(test, ids)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(loss(out)),
                collapse=collapse,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=250,
                train_s=elapsed,
                eval_s=statistics.median(times[8:]),
                tokens=3072,
                mac_per_token=288,
                assembly_mults=768 if m in ("input", "mirror") else 0,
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
