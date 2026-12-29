import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def mod(x, a, m):
    if m == "batch":
        return x * (1 + a)
    if m == "gain":
        return x * (1 + a.repeat_interleave(2, -1))
    c, s = a.cos(), a.sin()
    u, v = x[..., ::2], x[..., 1::2]
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def logits(x, w):
    return (x @ w).transpose(0, 1)


def accepted(out, target):
    ids = out.argmax(-1)
    ok = (ids == target.argmax(-1)).cumprod(-1).bool()
    pairs = ids.unfold(1, 2, 1)[ok[:, 1:]]
    return dict(
        prefix=float(ok.float().sum(1).mean()),
        distinct=int(ids[ok].unique().numel()),
        bigrams=int(pairs.unique(dim=0).size(0)),
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = t.nn.Parameter(t.randn(4 if m == "full" else 1, 16, 16) / 4)
        if m not in ["full", "tied"]:
            self.a = t.nn.Parameter(t.zeros(4, 32 if m == "batch" else 16))

    def weights(self):
        if not hasattr(self, "a"):
            return self.w.expand(4, 16, 16)
        a, b = self.a.split([16, 16] if self.m == "batch" else [8, 8], -1)
        return mod(mod(self.w.mT, a[:, None], self.m).mT, b[:, None], self.m)

    def forward(self, x):
        return logits(x, self.weights())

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
    w = t.randn(4, 16, 16) / 4
    if kind == "aligned":
        w = 0.35 * w + t.randn(1, 16, 16) / 4
    xs = t.randn(160, 64, 16)
    test = t.randn(1024, 16)
    ys = logits(xs.flatten(0, 1), w).softmax(-1).reshape(160, 64, 4, 16)
    target = logits(test, w).softmax(-1)

    def nll(y, p):
        return -(y * p.log_softmax(-1)).sum(-1).sum(-1).mean()

    for m in ["full", "tied", "batch", "gain", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.03)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            nll(y, f(x)).backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test).argmax(-1)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(nll(target, out)),
                **accepted(out, target),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=160,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=4096,
                mac_per_token=256,
                view_mults_per_forward=dict(batch=2048, gain=2048, mirror=4096).get(
                    m, 0
                ),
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
