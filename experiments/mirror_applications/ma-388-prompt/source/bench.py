import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.first = nn.Linear(8, 16)
        self.last = nn.Linear(16, 12)
        if m == "mirror":
            self.codes = nn.Parameter(t.randn(4, 2))
            self.basis = nn.Parameter(t.randn(2, 16) / 2)
        if m in ("explicit", "slot"):
            self.prompts = nn.Parameter(
                t.randn(4, 3, 16) / 2 if m == "slot" else t.randn(4, 16) / 2
            )

    def forward(self, x):
        h = self.first(x)
        if self.m == "none":
            return self.last(h.relu()).reshape(-1, 1, 3, 4).expand(-1, 4, -1, -1)
        if self.m == "slot":
            z = (h[:, None, None] + self.prompts).relu()
            return t.einsum(
                "nbsh,sch->nbsc", z, self.last.weight.reshape(3, 4, 16)
            ) + self.last.bias.reshape(3, 4)
        p = self.codes @ self.basis if self.m == "mirror" else self.prompts
        return self.last((h[:, None] + p).relu()).reshape(-1, 4, 3, 4)

    def dump(self):
        return (
            json.dumps([self.m, 8, 16, 3, 4]).encode().ljust(128)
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
    a = t.randn(8, 16) / 8**0.5
    b = t.randn(16, 8)
    theta = t.arange(4) * t.pi / 2
    p = t.stack([theta.cos(), theta.sin()], 1) @ t.randn(2, 16)
    stress = t.randn(4, 16)
    if kind == "stress":
        p = stress

    def paths(x):
        z = (((x @ a)[:, None] + p).relu() @ b).reshape(-1, 4, 2, 4).argmax(-1)
        return t.cat([t.arange(4)[None, :, None].expand(len(x), 4, 1), z], 2)

    xs = t.randn(350, 64, 8)
    js = t.randint(4, (350, 64))
    ys = paths(xs.flatten(0, 1)).reshape(350, 64, 4, 3)
    test = t.randn(1024, 8)
    target = paths(test)
    for m in ["none", "explicit", "slot", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.03)
        start = time.perf_counter()
        for x, j, y in zip(xs, js, ys):
            opt.zero_grad()
            idx = t.arange(64), j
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
                updates=350,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                contexts=1024,
                mac_per_context=320 if m == "none" else 896,
                assembly_mac=128 if m == "mirror" else 0,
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
