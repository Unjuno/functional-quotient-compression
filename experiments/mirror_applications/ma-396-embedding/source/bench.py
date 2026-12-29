import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


def rotate(y, z):
    u, v = y.reshape(-1, 8, 2).unbind(-1)
    c, s = z.cos(), z.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(1)


class Model(nn.Module):
    def __init__(self, m, x):
        super().__init__()
        self.m = m
        self.register_buffer("x", x)
        p = t.randn(4, 16) * 0.1
        self.p = nn.Parameter(p.repeat(8, 1, 1) if m == "project" else p)
        if m not in ("plain", "project"):
            self.z = nn.Parameter(t.zeros(256 if m == "private" else 8, 8))

    def forward(self, i):
        x = self.x[i]
        j = i % 8
        if self.m == "project":
            return (x[:, None] @ self.p[j]).squeeze(1)
        y = x @ self.p
        if self.m == "plain":
            return y
        if self.m == "gain":
            return y * (1 + self.z[j].repeat_interleave(2, 1))
        if self.m == "wrong":
            j = i // 8 % 8
        return rotate(y, self.z[i if self.m == "private" else j])

    def dump(self):
        return json.dumps([self.m, 256, 4, 16, 8]).encode().ljust(128) + b"".join(
            v.numpy().tobytes() for v in self.state_dict().values()
        )


def load(b):
    f = Model(json.loads(b[:128])[0], t.empty(256, 4))
    data = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    for v in f.state_dict().values():
        v.copy_(data[: v.numel()].reshape_as(v))
        data = data[v.numel() :]
    assert not data.numel()
    return f


def run(seed, kind):
    t.manual_seed(seed)
    x = t.randn(256, 4)
    p = t.randn(4, 16) * 0.5
    ids = t.arange(256)
    angles = t.rand(256, 8) * 2 - 1
    target = rotate(x @ p, angles[ids % 8] if kind == "aligned" else angles).softmax(1)
    train, test = ids[:192], ids[192:]
    for m in ["plain", "gain", "project", "private", "wrong", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m, x)
        opt = t.optim.Adam(f.parameters(), lr=0.03)

        def loss(f, i):
            return -(target[i] * f(i).log_softmax(1)).sum(1).mean()

        start = time.perf_counter()
        for _ in range(250):
            opt.zero_grad()
            loss(f, train).backward()
            opt.step()
        elapsed = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            assert t.equal(g(ids), f(ids))
            times = []
            for _ in range(39):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(loss(g, test)),
                seen=float(loss(g, train)),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=250,
                train_s=elapsed,
                eval_s=statistics.median(times[8:]),
                tokens=64,
                mac_per_token=64,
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
