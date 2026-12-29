import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn
nn = t.nn


def rows():
    return nn.ParameterList(
        [nn.Parameter(t.randn(32, 16)), nn.Parameter(t.randn(64, 4))]
    )


def projections():
    return nn.ParameterList([nn.Parameter(t.randn(d, 16) / d**0.5) for d in [16, 4]])


def rotate(x, z):
    a = z[:8]
    c, s = (1 + z[8:]) * a.cos(), (1 + z[8:]) * a.sin()
    u, v = x.reshape(-1, 8, 2).unbind(-1)
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(1)


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.x = rows()
        self.p = projections()
        if m == "full":
            self.y = rows()
        if m in ("full", "project"):
            self.q = projections()
        if m in ("gain", "mirror"):
            self.z = nn.Parameter(t.zeros(2, 16))

    def tables(self):
        x = [a @ b for a, b in zip(self.x, self.p)]
        y = x
        if self.m in ("full", "project"):
            y = [a @ b for a, b in zip(getattr(self, "y", self.x), self.q)]
        if self.m == "gain":
            y = [a * (1 + b) for a, b in zip(x, self.z)]
        if self.m == "mirror":
            y = [rotate(a, b) for a, b in zip(x, self.z)]
        return t.cat(x), t.cat(y)

    def forward(self, i=None):
        a, b = self.tables()
        return (a if i is None else a[i]) @ b.T / 4

    def dump(self):
        return (
            json.dumps([self.m, 32, 64, 16, 4]).encode().ljust(128)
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
    teacher = Model("mirror" if kind == "aligned" else "full").requires_grad_(False)
    if kind == "aligned":
        teacher.z[:, :8].uniform_(-1.5, 1.5)
        teacher.z[:, 8:].uniform_(-0.3, 0.3)
    a, b = teacher.tables()
    if kind == "aligned":
        b = b + 0.05 * t.randn_like(b)
    target = (a @ b.T / 4).softmax(1)

    def losses(f):
        e = -(target * f().log_softmax(1)).sum(1)
        return e[:32].mean(), e[32:].mean()

    for m in ["tied", "gain", "project", "full", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.025)
        start = time.perf_counter()
        for _ in range(300):
            opt.zero_grad()
            h, l = losses(f)
            (0.75 * h + 0.25 * l).backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            payload = f.dump()
            g = load(payload)
            assert t.equal(g(), f())
            h, l = losses(g)
            times = []
            for j in range(39):
                start = time.perf_counter()
                g(j % 96)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(0.75 * h + 0.25 * l),
                head=float(h),
                tail=float(l),
                model=len(payload),
                sha=hashlib.sha256(payload).hexdigest(),
                updates=300,
                train_s=train,
                eval_s=statistics.median(times[8:]),
                mac_per_decode=1536 + 12288 * (1 + int(m in ("project", "full"))),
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
