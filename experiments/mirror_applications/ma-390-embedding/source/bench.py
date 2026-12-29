import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
nn = t.nn


def buckets():
    return t.arange(64).repeat_interleave(t.tensor([1, 2, 4, 8]).repeat_interleave(16))


def rotate(x, a):
    u, v = x.reshape(-1, 2, 4, 2).unbind(-1)
    c, s = a.cos()[..., None], a.sin()[..., None]
    return t.stack([c * u - s * v, s * u + c * v], -1).flatten(1)


class Model(nn.Module):
    def __init__(self, m, r):
        super().__init__()
        self.m = m
        self.register_buffer("readout", r)
        self.w = nn.Parameter(t.randn(240 if m == "full" else 64, 16) * 0.1)
        if m not in ("full", "hard"):
            self.z = nn.Parameter(t.zeros(240, 2))
        if m == "add":
            self.b = nn.Parameter(t.randn(2, 16) * 0.1)

    def forward(self):
        if self.m == "full":
            return self.w @ self.readout
        x = self.w[buckets()]
        if self.m == "mirror":
            x = rotate(x, self.z)
        if self.m == "gain":
            x = x * (1 + self.z.repeat_interleave(8, dim=1))
        if self.m == "add":
            x = x + self.z @ self.b
        if self.m == "hash":
            x = (
                x * (1 + self.z[:, :1])
                + self.w[(37 * t.arange(240) + 11) % 64] * self.z[:, 1:]
            )
        return x @ self.readout

    def dump(self):
        return json.dumps([self.m, 16, [1, 2, 4, 8], 37, 11, 64]).encode().ljust(
            128
        ) + b"".join(v.numpy().tobytes() for v in self.state_dict().values())


def load(b):
    f = Model(json.loads(b[:128])[0], t.empty(16, 16))
    data = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    for v in f.state_dict().values():
        v.copy_(data[: v.numel()].reshape_as(v))
        data = data[v.numel() :]
    assert not data.numel()
    return f


def run(seed, kind):
    t.manual_seed(seed)
    ids = buckets()
    x = rotate(t.randn(64, 16)[ids], 2 * t.rand(240, 2) - 1) + 0.05 * t.randn(240, 16)
    other = t.randn_like(x)
    r = t.randn(16, 16) * 0.25
    target = ((x if kind == "aligned" else other) @ r).softmax(1)

    def loss(out):
        return -(target * out.log_softmax(1)).sum(1)

    for m in ["hard", "gain", "hash", "add", "full", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m, r)
        opt = t.optim.Adam(f.parameters(), lr=0.04)
        start = time.perf_counter()
        for _ in range(250):
            opt.zero_grad()
            loss(f()).mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            assert t.equal(g(), f())
            losses = loss(g())
            times = []
            for _ in range(39):
                start = time.perf_counter()
                g()
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(losses.mean()),
                **{
                    "d" + str(2**j): float(losses[ids // 16 == j].mean())
                    for j in range(4)
                },
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=250,
                train_s=train,
                eval_s=statistics.median(times[8:]),
                tokens=240,
                mac_per_token=256 + 32 * (m == "add"),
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
