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
from sklearn.metrics import roc_auc_score


def split(rows):
    test = rows[:, 1] % 10 == 0
    train = []
    seen = []
    for u in np.unique(rows[:, 0]):
        a = rows[(rows[:, 0] == u) & ~test]
        a = a[np.argsort(a[:, 3], kind="stable")]
        n = int(0.8 * len(a))
        train.extend(a[:n])
        seen.extend(a[n:])
    return [torch.tensor(np.array(a)[:, :3]) for a in (train, seen, rows[test])]


def data(seed):
    if seed == 1078000:
        rng = np.random.default_rng(seed)
        return split(
            np.stack([rng.integers(1, k, 20000) for k in (944, 1683, 6, 999999)], 1)
        )
    raw = Path(os.environ["MLZIP"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    )
    return split(
        np.loadtxt(
            io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read("ml-100k/u.data")),
            dtype=int,
        )
    )


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        if m == "dense":
            self.a = nn.Embedding(2625, 16)
        elif m == "dhe":
            self.a = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
        else:
            n = 84 if m in ("qr", "tt") else 42
            self.a = nn.Embedding(n, 16)
            self.b = nn.Embedding(n, 16)
            if m == "mirror":
                self.g = nn.Parameter(torch.ones(2, 16))

    def forward(self, x):
        j = x[:, :2] - 1
        off = torch.arange(2)
        if self.m in ("dense", "dhe"):
            k = j + off * 943
            if self.m == "dense":
                v = self.a(k)
            else:
                v = self.a(
                    ((k[:, :, None] * (torch.arange(16) ** 3 + 37)) % 2633).float()
                    / 1316
                    - 1
                )
        else:
            shift = off * 42 if self.m in ("qr", "tt") else 0
            a, b = self.a(j // 42 + shift), self.b(j % 42 + shift)
            if self.m == "tt":
                v = (a.view(-1, 2, 4, 4) @ b.view(-1, 2, 4, 4)).flatten(2) / 2
            else:
                v = a * b
            if self.m == "mirror":
                v = v * self.g
        return self.head(torch.cat([v.flatten(1), v[:, 0] * v[:, 1]], 1)).flatten()


def bench(seed):
    tr, seen, cold = data(seed)
    counts = torch.bincount(tr[:, 1], minlength=1683)
    for m in ["mirror", "qr", "dense", "tied", "dhe", "tt"]:
        torch.manual_seed(seed)
        f = Model(m)
        opt = torch.optim.Adam(f.parameters(), lr=0.01)
        torch.manual_seed(seed + 100)
        for _ in range(800):
            b = tr[torch.randint(len(tr), (512,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                f(b), (b[:, 2] >= 4).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        f.requires_grad_(False)
        raw = pack(*f.parameters())
        for p, a in zip(f.parameters(), load(raw)):
            p.copy_(a)
        for kind, x in [("aligned", seen), ("stress", cold)]:
            y = f(x).sigmoid().numpy()
            t = (x[:, 2] >= 4).numpy()
            k = (counts[x[:, 1]] <= 20).numpy()
            ts = []
            for _ in range(31):
                start = time.perf_counter()
                f(x[:512]).sigmoid()
                ts.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=float(roc_auc_score(t, y)),
                tail=float(roc_auc_score(t[k], y[k])),
                n=len(t),
                rare=int(k.sum()),
                model=len(raw),
                qps=512 / statistics.median(ts),
                eval_s=float(np.percentile(ts, 99)),
                sha=hashlib.sha256(raw).hexdigest(),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [r for seed in p[stage]["worlds_or_seeds"] for r in bench(seed)]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
