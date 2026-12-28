import torch as t, numpy as np, zipfile, sys, time, io, hashlib, json, csv, copy
from torch import nn
from pathlib import Path
from sklearn.metrics import roc_auc_score


def windows(x):
    x = x[np.argsort(x[:, 3], kind="stable")]
    return np.split(
        x, [np.searchsorted(x[:, 3], x[len(x) * k // 10, 3]) for k in range(5, 10)]
    )


def save(x):
    b = io.BytesIO()
    t.save(x, b)
    return b.getvalue()


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("hashes", t.randint(1, 1000002, (2, 64)))

        def block():
            return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16))

        self.user = block()
        self.item = block()
        if m in ("mirror", "diag"):
            self.g = nn.Parameter(t.ones(16))
        if m in ("lookup", "bias"):
            self.g = nn.Parameter(t.zeros(200000, 16 if m == "lookup" else 1))

    def encode(self, x):
        a, b = self.hashes
        return ((x[:, None] * a + b) % 1000003).float() / 500001.5 - 1

    def forward(self, x):
        a = self.user(self.encode(x[:, 0]))
        b = self.item(self.encode(x[:, 1]))
        if self.m == "lookup":
            b = b + self.g[x[:, 1]]
        if self.m == "mirror":
            b = b * self.g
        if self.m == "diag":
            a = a * self.g
        y = (a * b).sum(1)
        if self.m == "bias":
            y = y + self.g[x[:, 1], 0]
        return y


def train(net, opt, x, seed):
    gen = t.Generator().manual_seed(seed)
    for i in t.randperm(len(x), generator=gen).split(512):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[i]), x[i, 2].float()
        )
        loss.backward()
        opt.step()


def world(seed, w):
    t.manual_seed(seed)
    net = Net("full")
    opt = t.optim.Adam(net.parameters(), lr=0.003)
    start = time.perf_counter()
    for j in range(5):
        train(net, opt, w[0], seed + j)
    prep = time.perf_counter() - start
    for m in ["frozen", "bias", "lookup", "full", "diag", "mirror"]:
        n = Net(m)
        n.user = copy.deepcopy(net.user)
        n.item = copy.deepcopy(net.item)
        n.hashes = net.hashes.clone()
        if m != "full":
            n.user.requires_grad_(False)
            n.item.requires_grad_(False)
        opt = (
            None
            if m == "frozen"
            else t.optim.Adam([p for p in n.parameters() if p.requires_grad], lr=0.003)
        )
        for j, x in enumerate(w[1:]):
            assert w[j][:, 3].max() < x[:, 3].min()
            blob = save((m, n.state_dict()))
            mode, state = t.load(io.BytesIO(blob), weights_only=True)
            fresh = Net(mode)
            fresh.load_state_dict(state)
            with t.no_grad():
                start = time.perf_counter()
                pred = fresh(x)
                wall = time.perf_counter() - start
                assert t.equal(pred, n(x))
                auc = roc_auc_score(x[:, 2], pred)
            start = time.perf_counter()
            if opt:
                train(n, opt, x, seed + 100 + j)
            update = time.perf_counter() - start
            yield dict(
                seed=seed,
                mode=m,
                window=j,
                auc=float(auc),
                delta=float(auc - baseline[j]) if m != "frozen" else 0,
                bytes=len(blob),
                optimizer=len(save(opt.state_dict())) if opt else 0,
                prep_s=prep,
                score_s=wall,
                update_s=update,
                examples=len(x),
                steps=(len(x) + 511) // 512 if opt else 0,
                sha=hashlib.sha256(blob).hexdigest(),
            )
            if m == "frozen":
                if j == 0:
                    baseline = []
                baseline.append(auc)


def run(stage):
    with zipfile.ZipFile("/dev/shm/small.zip") as z:
        x = np.loadtxt(z.open("ml-latest-small/ratings.csv"), delimiter=",", skiprows=1)
    x[:, 2] = x[:, 2] >= 4
    w = [t.tensor(a, dtype=t.long) for a in windows(x)]
    dev = stage == "development"
    rows = [
        r
        for s in ([1074] if dev else [107401, 107402, 107403])
        for r in world(s, w[:2] if dev else w)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for m in dict.fromkeys(r["mode"] for r in rows):
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("auc", "delta", "bytes", "optimizer", "update_s")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
