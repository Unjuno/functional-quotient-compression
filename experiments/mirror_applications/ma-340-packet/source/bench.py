import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m == "embed":
            self.e = nn.Embedding(4, 4)
            self.net = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 12))
        else:
            self.net = nn.Linear(8, 48 if m == "full" else 12)
        if m == "table":
            self.register_buffer(
                "ids", (t.arange(4) - t.arange(4)[:, None]).remainder(4).byte()
            )

    def forward(self, x):
        if self.m == "embed":
            z = t.cat(
                [x[:, None].expand(-1, 4, -1), self.e.weight.expand(len(x), -1, -1)], -1
            )
            return self.net(z).reshape(-1, 4, 3, 4)
        y = self.net(x).reshape(-1, 3, 4)
        if self.m == "full":
            return y.reshape(-1, 4, 3, 4)
        if self.m == "tied":
            return y[:, None].expand(-1, 4, -1, -1)
        if self.m == "table":
            return y[:, :, self.ids.long()].transpose(1, 2)
        return t.stack([y.roll(j, -1) for j in range(4)], 1)

    def dump(self):
        return (
            json.dumps([self.m, 8, 3, 4]).encode().ljust(128)
            + nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
            + (self.ids.numpy().tobytes() if self.m == "table" else b"")
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    if f.m == "table":
        f.ids.copy_(t.frombuffer(bytearray(b[-16:]), dtype=t.uint8).reshape(4, 4))
        b = b[:-16]
    nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), f.parameters()
    )
    return f


def metrics(y, target):
    lp = y.log_softmax(-1)
    joint = (lp[:, None] * nn.functional.one_hot(target, 4)[:, :, None]).sum((-1, -2))
    hit = (y.argmax(-1)[:, None] == target[:, :, None]).all(-1)
    return dict(
        nll=float((t.log(t.tensor(4.0)) - joint.logsumexp(-1)).mean()),
        valid=float(hit.any(1).float().mean()),
        coverage=float(hit.any(2).float().mean()),
    )


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(1 if kind == "aligned" else 4, 8, 8)

    def paths(x):
        a = (x[:, None, None] @ w).reshape(len(x), -1, 2, 4).argmax(-1)
        return (
            t.cat([t.zeros_like(a[:, :, :1]), a], -1) + t.arange(4)[None, :, None]
        ) % 4

    xs = t.randn(250, 32, 8)
    js = t.randint(4, (250, 32))
    ys = paths(xs.flatten(0, 1)).reshape(250, 32, 4, 3)
    test = t.randn(1024, 8)
    target = paths(test)
    for m in ["tied", "embed", "full", "table", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.03)
        start = time.perf_counter()
        for x, j, y in zip(xs, js, ys):
            opt.zero_grad()
            idx = t.arange(32), j
            nn.functional.cross_entropy(
                f(x)[idx].flatten(0, 1), y[idx].flatten()
            ).backward()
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
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                **metrics(out, target),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=250,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                contexts=1024,
                mac_per_context=dict(full=384, embed=3072).get(m, 96),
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
