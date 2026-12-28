import torch as t, io, time, sys, json, hashlib, csv
from torch import nn
from pathlib import Path


def rot(y, p):
    a, b = y[:, :2].unbind(1)
    c, s = p.cos(), p.sin()
    return t.cat([t.stack([a * c - b * s, a * s + b * c], 1), y[:, 2:]], 1)


def mv(w, x):
    return t.bmm(w, x[:, :, None]).squeeze(2)


class Net(nn.Module):
    def __init__(self, m, seed):
        super().__init__()
        self.m = m
        t.manual_seed(seed)
        self.register_buffer("router", t.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]]))
        self.register_buffer("keys", t.tensor([[1.0, 0, -1, 0], [0, 1, 0, -1]]))
        n = 36 if m == "full" else 4
        self.a = nn.Parameter(t.randn(n, 32, 16) * 0.12)
        self.b = nn.Parameter(t.randn(n, 16, 32) * 0.12)
        if m in ["gate", "linear", "rank", "mirror", "angle"]:
            self.p = nn.Parameter(
                t.zeros(
                    9 if m == "angle" else 6,
                    dict(gate=16, linear=4, rank=16, mirror=1, angle=1)[m],
                )
            )
        if m == "rank":
            self.r = nn.Parameter(t.randn(6, 16) * 0.02)

    def forward(self, x, r, i, j):
        k = (r @ self.router @ self.keys).argmax(1)
        if self.m == "full":
            k = k + 4 * (3 * i + j)
        y = mv(self.b[k], nn.functional.gelu(mv(self.a[k], x)))
        if self.m in ["full", "tie"]:
            return y
        if self.m == "angle":
            return rot(y, self.p[3 * i + j, 0])
        p = self.p[i] + self.p[j + 3]
        if self.m == "gate":
            return y * (1 + p)
        if self.m == "mirror":
            return rot(y, p[:, 0])
        if self.m == "rank":
            return y + p * (y * (self.r[i] + self.r[j + 3])).sum(1, keepdim=True)
        return t.cat([y[:, :2] + mv(p.reshape(-1, 2, 2), y[:, :2]), y[:, 2:]], 1)


def world(seed, kind):
    teacher = Net("mirror" if kind == "aligned" else "full", seed)
    if kind == "aligned":
        teacher.p.data.uniform_(-1, 1)

    @t.no_grad()
    def sample(n, held):
        x = t.randn(n, 16)
        r = t.randn(n, 4)
        i = t.randint(3, (n,))
        j = i if held else (i + t.randint(1, 3, (n,))) % 3
        return (x, r, i, j), teacher(x, r, i, j)

    seen, held = sample(3072, False), sample(3072, True)
    for m in ["tie", "gate", "linear", "rank", "angle", "mirror", "full"]:
        model = Net(m, seed + 100)
        opt = t.optim.Adam(model.parameters(), lr=0.003)
        t.manual_seed(seed + 200)
        start = time.perf_counter()
        for _ in range(600):
            inputs, target = sample(128, False)
            opt.zero_grad()
            nn.functional.mse_loss(model(*inputs), target).backward()
            opt.step()
        train = time.perf_counter() - start
        buf = io.BytesIO()
        t.save((m, model.state_dict()), buf)
        mode, state = t.load(io.BytesIO(buf.getvalue()), weights_only=True)
        net = Net(mode, 0)
        net.load_state_dict(state)
        with t.no_grad():
            assert t.equal(net(*held[0]), model(*held[0]))
            start = time.perf_counter()
            a, b = [
                float(nn.functional.mse_loss(net(*inputs), y))
                for inputs, y in [seen, held]
            ]
            wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            seen=a,
            held=b,
            bytes=buf.tell(),
            train_s=train,
            eval_s=wall,
            macs=1040 + dict(rank=32, linear=4).get(m, 0),
            steps=600,
            examples=76800,
            sha=hashlib.sha256(buf.getvalue()).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for seed in [16000] if stage == "development" else [16011, 16012, 16013]:
        for kind in ["aligned", "private"]:
            for r in world(seed, kind):
                rows.append(r)
                print(kind, r["mode"], r["held"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
