import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


import os, zipfile, io, functools


from torch import nn

F = nn.functional


@functools.lru_cache(None)
def dataset():
    raw = Path(os.environ["MLZIP"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    )
    rows = np.loadtxt(
        io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read("ml-100k/u.data")), dtype=int
    )
    seq = [[] for _ in range(944)]
    for u, i, r, t in sorted(rows.tolist(), key=lambda a: a[3]):
        seq[u].append([i - 1, r - 1])
    train, test = [], []
    for s in seq:
        n = int(0.8 * len(s))
        for k in [*range(10, n, 3), n]:
            if k < 10 or k >= len(s):
                continue
            a = next((i for i, r in s[k : n if k < n else len(s)] if r >= 3), None)
            if a is not None:
                (train if k < n else test).append(s[k - 10 : k] + [[s[k][0], a]])
    return torch.tensor(train), torch.tensor(test)


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.item = nn.Embedding(1682, 16)
        self.rating = nn.Embedding(5, 16)
        self.pos = nn.Parameter(0.1 * rand(10, 16))
        self.layers = nn.ModuleList(
            [nn.Linear(16, 64) for _ in range(2 if m == "dual" else 1)]
        )
        if m == "heads":
            self.p = nn.Parameter(torch.eye(16).repeat(2, 1, 1))
        if m in ("mirror", "bias"):
            self.p = nn.Parameter(torch.zeros(2, 16))

    def forward(self, h):
        x = self.item(h[:, :, 0]) + self.rating(h[:, :, 1]) + self.pos
        states = []
        for layer in self.layers:
            q, k, v, g = F.silu(layer(x)).chunk(4, -1)
            y = (F.silu(q[:, -1:] @ k.transpose(1, 2) / 4) @ v) / 10
            states.append(
                x[:, -1]
                if self.m == "last"
                else F.layer_norm(y[:, 0], (16,)) * g[:, -1]
            )
        a = torch.stack(states).expand(2, -1, -1)
        if self.m == "heads":
            a = a @ self.p
        if self.m == "mirror":
            a = a * (1 + self.p[:, None])
        if self.m == "bias":
            a = a + self.p[:, None]
        return a @ self.item.weight.T


def run(seed, kind):
    tr, te = dataset()
    if seed == 1069000:
        te = tr[:128]
    j = int(kind == "stress")
    for m in ["mirror", "common", "heads", "dual", "bias", "last"]:
        raw, delay, log = fit(seed, m)
        z = log[j]
        y = te[:, -1, j]
        score = z.gather(1, y[:, None])
        rank = (z > score).sum(1) + 1
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((rank <= 10) / torch.log2(rank + 1)).mean()),
            hr=float((rank <= 10).float().mean()),
            auc=float(1 - (rank.float().mean() - 1) / 1681),
            users=len(y),
            model=len(raw),
            state=80
            + len(np.zeros((2 if m == "dual" else 1, 10, 32), dtype="f").tobytes()),
            eval_s=delay,
            sha=hashlib.sha256(raw).hexdigest(),
        )


@functools.lru_cache(None)
def fit(seed, m):
    tr, te = dataset()
    if seed == 1069000:
        te = tr[:128]
    torch.manual_seed(seed)
    net = Net(m)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    torch.manual_seed(seed + 300)
    for _ in range(400):
        b = tr[torch.randint(len(tr), (128,))]
        loss = F.cross_entropy(net(b[:, :10]).flatten(0, 1), b[:, -1].T.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.requires_grad_(False)
    raw = pack(*net.parameters())
    for a, b in zip(net.parameters(), load(raw)):
        a.copy_(b)
    out = net(te[:, :10])
    ts = []
    for _ in range(101):
        start = time.perf_counter()
        net(te[:64, :10])
        ts.append(time.perf_counter() - start)
    return raw, float(np.percentile(ts, 99)), out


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
