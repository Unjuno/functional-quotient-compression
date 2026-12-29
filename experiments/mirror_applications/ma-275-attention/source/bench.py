import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
mask = t.ones(6, 6, dtype=t.bool).triu(1)


def mod(x, a, m):
    if m == "batch":
        return x * (1 + a)
    if m == "gain":
        return x * (1 + a.repeat_interleave(2, -1))
    c, s = a.cos(), a.sin()
    u, v = x[..., ::2], x[..., 1::2]
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def logits(x, w):
    q, k, v = (x[:, None, None] @ w).unbind(1)
    return (
        ((q @ k.mT / 8**0.5).masked_fill(mask, -t.inf).softmax(-1) @ v)
        .transpose(1, 2)
        .flatten(2)
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m == "gqa":
            self.q = t.nn.Parameter(t.randn(4, 16, 8) / 4)
            self.kv = t.nn.Parameter(t.randn(2, 2, 16, 8) / 4)
            return
        self.w = t.nn.Parameter(t.randn(3, 4 if m == "full" else 1, 16, 8) / 4)
        if m not in ["full", "tied"]:
            self.a = t.nn.Parameter(
                t.zeros(3, 4, 24 if m == "batch" else (4 if m == "pair" else 12))
            )

    def weights(self):
        if self.m == "gqa":
            return t.cat([self.q[None], self.kv.repeat_interleave(2, 1)])
        if self.m in ["mirror", "pair"]:
            x = self.w.expand(3, 4, 16, 8)
            for j, a in enumerate(self.a.split(4, -1)):
                stride = 2**j
                u, v = x.reshape(3, 4, 16, -1, 2, stride).unbind(-2)
                angle = a.reshape(3, 4, 1, -1, stride)
                c, s = angle.cos(), angle.sin()
                x = t.stack([u * c - v * s, u * s + v * c], -2).reshape_as(x)
            return x
        if not hasattr(self, "a"):
            return self.w.expand(3, 4, 16, 8)
        a, b = self.a.split([16, 8] if self.m == "batch" else [8, 4], -1)
        return mod(mod(self.w.mT, a[:, :, None], self.m).mT, b[:, :, None], self.m)

    def forward(self, x):
        return logits(x, self.weights())

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 8, 6]).encode().ljust(128)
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
    w = t.randn(3, 4, 16, 8) / 4
    if kind == "aligned":
        w = 0.35 * w + t.randn(3, 1, 16, 8) / 4
    xs = t.randn(160, 12, 6, 16)
    test = t.randn(128, 6, 16)
    ys = logits(xs.flatten(0, 1), w).softmax(-1).reshape(160, 12, 6, 32)
    target = logits(test, w).softmax(-1)

    def nll(y, p):
        return -(y * p.log_softmax(-1)).sum(-1).mean()

    for m in ["full", "tied", "batch", "pair", "gqa", "mirror"]:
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
            collapse = min(
                float(nll(target, h.repeat(1, 1, 4))) for h in out.chunk(4, -1)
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
                nll=float(nll(target, out)),
                collapse=collapse,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=160,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=768,
                mac_per_token=4 * (3 * 16 * 8 + 2 * 6 * 8),
                view_mults_per_forward=dict(batch=3072, pair=3072, mirror=9216).get(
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
