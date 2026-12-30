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

        def weight(a, b):
            return nn.Parameter(t.randn(a, b) / a**0.5)

        self.w = weight(8, 16 if m == "gqa" else 24)
        if m in ["mirror", "adapter"]:
            self.r = weight(8, 2)
        if m == "mirror":
            self.v = weight(8, 24)
        if m == "adapter":
            self.a = weight(8, 6)
            self.b = weight(6, 24)

    def forward(self, x, collapse=False):
        y = x @ self.w
        if hasattr(self, "r"):
            p = 0.5 if collapse else (x @ self.r).softmax(-1)[..., 1:]
            if self.m == "mirror":
                y = y * (1 - p) + (x @ self.v) * p
            else:
                y = y + ((x @ self.a) @ self.b) * p

        def heads(z):
            return z.reshape(len(x), 6, -1, 2).transpose(1, 2)

        if self.m == "gqa":
            q, k, v = map(heads, y.split([8, 4, 4], -1))
            k, v = [z.repeat_interleave(2, 1) for z in (k, v)]
        else:
            q, k, v = map(heads, y.chunk(3, -1))
        return (
            ((q @ k.mT / 2**0.5).masked_fill(mask, -t.inf).softmax(-1) @ v)
            .transpose(1, 2)
            .flatten(2)
        )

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
    teacher = Model("mirror" if kind == "aligned" else "mha").requires_grad_(False)

    def sample(n):
        x = t.randn(n, 6, 8)
        return x, teacher(x).softmax(-1)

    train = sample(8000)
    test, y = sample(512)

    def loss(out, target=y):
        return -(target * out.log_softmax(-1)).sum(-1).mean()

    for m in ["mha", "gqa", "adapter", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.025)
        start = time.perf_counter()
        for x, z in zip(*(v.split(32) for v in train)):
            opt.zero_grad()
            loss(f(x), z).backward()
            opt.step()
        elapsed = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
            collapse = float(loss(g(test, True)))
            times = []
            for _ in range(39):
                start = time.perf_counter()
                g(test)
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
                mac_per_token=dict(mha=288, gqa=224).get(m, 496),
                router_mac=16 if hasattr(g, "r") else 0,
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
