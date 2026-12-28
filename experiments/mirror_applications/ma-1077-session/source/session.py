import torch as t, numpy as np, zipfile, sys, time, io, hashlib, json, csv, itertools
from torch import nn
from pathlib import Path
from collections import defaultdict, deque


def data(dev):
    with zipfile.ZipFile("/dev/shm/small.zip") as z:
        x = np.loadtxt(
            z.open("ml-latest-small/ratings.csv"), delimiter=",", skiprows=1
        ).astype(int)
    x = x[np.argsort(x[:, 3], kind="stable")]
    a, b = x[len(x) * 6 // 10, 3], x[len(x) * 7 // 10, 3]
    ids = np.unique(x[x[:, 3] < a, 1])
    index = {i: j for j, i in enumerate(ids)}
    hist = defaultdict(lambda: deque(maxlen=5))
    sets = [[], []]
    for stamp, group in itertools.groupby(x, key=lambda r: r[3]):
        if dev and stamp >= b:
            break
        rows = list(group)
        for user, item, _, now in rows:
            h = hist[user]
            if len(h) == 5 and item in index and (now < a or dev or now >= b):
                assert h[-1][1] < now
                sets[int(now >= a)].append(
                    [user, *[k for k, _ in h], h[-2][1], h[-1][1], index[item]]
                )
        for user, item, _, now in rows:
            if item in index:
                hist[user].append((index[item], now))
    return t.tensor(ids), *[t.tensor(s) for s in sets]


def save(obj):
    b = io.BytesIO()
    t.save(obj, b)
    return b.getvalue()


class Net(nn.Module):
    def __init__(self, m, n):
        super().__init__()
        self.m = m
        self.tab = nn.Embedding(n, 32)
        if m != "history":
            self.code = nn.Parameter(
                t.zeros(611 if m == "user" else 4, 32 if m in ["user", "add"] else 8)
            )

    def forward(self, x, candidates):
        h = self.tab(x[:, 1:6]).mean(1)
        if self.m != "history":
            i = t.bucketize(x[:, 7] - x[:, 6], t.tensor([60, 3600, 86400]))
            p = self.code[x[:, 0] if self.m == "user" else i]
            a, b, c = h.split([8, 8, 16], 1)
            if self.m == "mirror":
                h = t.cat([a * p.cos() - b * p.sin(), b * p.cos() + a * p.sin(), c], 1)
            elif self.m == "gate":
                h = t.cat([a * (1 + p), b, c], 1)
            else:
                h = h + p
        return t.bmm(self.tab(candidates), h[:, :, None]).squeeze(-1)


def candidates(y, n, g):
    arr = g.integers(n, size=(len(y), 99))
    for j, row in enumerate(arr):
        if y[j] in row or len(set(row)) < 99:
            z = g.choice(n - 1, 99, replace=False)
            arr[j] = z + (z >= y[j])
    return t.cat([t.tensor(y)[:, None], t.tensor(arr)], 1)


def run(stage):
    dev = stage == "development"
    ids, train, test = data(dev)
    rows = []
    for seed in [1077] if dev else [107701, 107702, 107703]:
        rng = np.random.default_rng(seed)
        tr = candidates(train[:, -1].numpy(), len(ids), rng)
        te = candidates(test[:, -1].numpy(), len(ids), rng)
        for m in ["history", "add", "gate", "user", "mirror"]:
            t.manual_seed(seed)
            net = Net(m, len(ids))
            opt = t.optim.Adam(net.parameters(), lr=0.003)
            start = time.perf_counter()
            steps = 0
            for _ in range(3):
                for i in t.randperm(len(train)).split(256):
                    opt.zero_grad()
                    nn.functional.cross_entropy(
                        net(train[i], tr[i]), t.zeros(len(i), dtype=t.long)
                    ).backward()
                    opt.step()
                    steps += 1
            train_s = time.perf_counter() - start
            blob = save((m, ids, net.state_dict()))
            mode, mapping, state = t.load(io.BytesIO(blob), weights_only=True)
            q = Net(mode, len(mapping))
            q.load_state_dict(state)
            with t.no_grad():
                assert t.equal(q(test[:256], te[:256]), net(test[:256], te[:256]))
                start = time.perf_counter()
                logits = t.cat(
                    [q(x, c) for x, c in zip(test.split(256), te.split(256))]
                )
                wall = time.perf_counter() - start
                rank = 1 + (logits[:, 1:] >= logits[:, :1]).sum(1)
                hit = rank <= 10
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    ndcg=float((hit / t.log2(rank + 1)).mean()),
                    hr=float(hit.float().mean()),
                    bytes=len(blob),
                    session=len(test[0, 0 if m == "user" else 1 : 8].numpy().tobytes()),
                    train_s=train_s,
                    score_s=wall,
                    steps=steps,
                    n_train=len(train),
                    n_test=len(test),
                    macs=3200,
                    sha=hashlib.sha256(blob).hexdigest(),
                )
            )
            print(m, rows[-1]["ndcg"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1])
