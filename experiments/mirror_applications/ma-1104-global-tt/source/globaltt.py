import torch as t, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from time import perf_counter as clock
from pathlib import Path
import json, sys, csv, hashlib

t.set_num_threads(1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(16, 16)
        self.pos = nn.Parameter(t.randn(4, 16) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.LayerNorm(16),
                        nn.Linear(16, 16),
                        nn.Linear(16, 16),
                        nn.Linear(16, 16),
                        nn.Linear(16, 16),
                        nn.Sequential(
                            nn.LayerNorm(16),
                            nn.Linear(16, 32),
                            nn.GELU(),
                            nn.Linear(32, 16),
                        ),
                    ]
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(16, 1)

    def forward(self, x, d):
        h = (self.embed(x) + self.pos)[None].expand(len(d), -1, -1, -1)
        for i, (norm, q, k, v, o, ff) in enumerate(self.blocks):
            z = norm(h)

            def apply(l, j):
                return z @ (l.weight + d[:, i, j])[:, None].mT + l.bias

            att = (apply(q, 0) @ k(z).mT / 4).softmax(-1)
            h = h + o(att @ apply(v, 1))
            h = h + ff(h)
        return self.head(h.mean(2)).squeeze(-1)


def init(m, seed):
    g = t.Generator().manual_seed(seed)

    def rand(*s):
        return t.randn(*s, generator=g) * 0.25

    if m == "private":
        return [rand(4, 2, 2, 16, 1), t.zeros(4, 2, 2, 1, 16)]
    if m == "hyper":
        return [rand(4, 4), rand(2, 4), rand(2, 4), rand(12, 8), rand(8, 32)]
    r = 5 if m == "tt5" else 4
    return [
        rand(4, r),
        rand(2, r, r),
        rand(2, r, r),
        rand(r, 16, r),
        t.zeros(r, 16),
    ] + ([t.zeros(4, 2, 2, 2)] if m in ("view", "gain") else [])


def decode(m, p):
    if m == "private":
        return p[0] @ p[1]
    if m == "hyper":
        x = t.cat(
            t.broadcast_tensors(
                p[0][:, None, None], p[1][None, :, None], p[2][None, None]
            ),
            -1,
        )
        l, r = (F.gelu(x @ p[3]) @ p[4]).chunk(2, -1)
        return l[..., None] * r[..., None, :]
    h = t.einsum("ta,lab->tlb", p[0], p[1])
    h = t.einsum("tlb,mbc->tlmc", h, p[2])
    if m == "view":
        a, b = h[..., ::2], h[..., 1::2]
        c, s = p[5].cos(), p[5].sin()
        h = t.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    if m == "gain":
        h = h * (1 + p[5].repeat_interleave(2, -1))
    return t.einsum("tlmc,cor->tlmor", h, p[3]) @ p[4]


def pack(net, m, p):
    xs = list(net.state_dict().values()) + p
    h = json.dumps(
        dict(
            method=m,
            shapes=[list(x.shape) for x in xs],
            tasks=[[0, 1], [2, 3], [4, 5], [6, 7]],
            scale=16,
            dtype="float32",
            arch="globaltt.v1",
        )
    ).encode()
    assert len(h) <= 768
    return h.ljust(768) + b"".join(x.detach().numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:768])
    sh = h["shapes"]
    v = t.frombuffer(bytearray(blob[768:]), dtype=t.float32)
    a = [
        x.reshape(s) for x, s in zip(v.split([int(t.tensor(s).prod()) for s in sh]), sh)
    ]
    net = Net().requires_grad_(False)
    state = net.state_dict()
    net.load_state_dict(dict(zip(state, a)))
    return net, decode(h["method"], a[len(state) :])


def run(seed):
    t.manual_seed(seed)
    x, y = load_digits(return_X_y=True)
    i, j = train_test_split(range(len(x)), test_size=0.3, stratify=y, random_state=seed)
    x = (
        t.tensor(x, dtype=t.float32)
        .reshape(-1, 2, 4, 2, 4)
        .transpose(2, 3)
        .reshape(-1, 4, 16)
        / 16
    )
    y = t.tensor(y)
    net = Net()
    batches = t.tensor(i)[t.randint(len(i), (100, 64))]

    def train(params, labels, fn):
        opt = t.optim.Adam(params, lr=0.003)
        weight = (1 - labels[:, i]).sum(1) / labels[:, i].sum(1)
        start = clock()
        for idx in batches:
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                net(x[idx], fn()), labels[:, idx], pos_weight=weight[:, None]
            ).backward()
            opt.step()
        return clock() - start

    base = train(
        net.parameters(), (y % 2).float()[None], lambda: t.zeros(1, 2, 2, 16, 16)
    )
    net.requires_grad_(False)
    labels = (y // 2 == t.arange(4)[:, None]).float()
    rows = []
    for m in ["private", "hyper", "tt4", "tt5", "gain", "view"]:
        p = [a.requires_grad_() for a in init(m, seed)]
        elapsed = train(p, labels, lambda: decode(m, p))
        blob = pack(net, m, p)
        start = clock()
        model, d = read(blob)
        cold = clock() - start
        test = x[j]
        z = labels[:, j]
        with t.no_grad():
            logits = model(test, d)
            assert t.equal(logits, net(test, decode(m, p)))
            start = clock()
            for _ in range(10):
                model(test, d)
            warm = (clock() - start) / 10

        def score(q):
            return sum((q * (z == c)).sum(1) / (z == c).sum(1) for c in (0, 1)) / 2

        nll = score(F.binary_cross_entropy_with_logits(logits, z, reduction="none"))
        acc = score((logits > 0) == z)
        rows.append(
            dict(
                seed=seed,
                method=m,
                nll=nll.mean().item(),
                accuracy=acc.mean().item(),
                bytes=len(blob),
                adapter=sum(a.numel() * 4 for a in p),
                mac=4 * 256 + 2 * (4 * 4 * 256 + 2 * 4 * 16 * 32 + 2 * 16 * 16) + 16,
                updates=100,
                examples=6400,
                test=len(j),
                base_s=base,
                fit_s=elapsed,
                cold_s=cold,
                warm_s=warm,
                eps=4 * len(j) / warm,
                task_nll=json.dumps(nll.tolist()),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("private", "accuracy") < 0.70:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view")
        <= min(
            avg("gain") - 0.01,
            avg("tt4") - 0.01,
            avg("private") + 0.02,
            avg("hyper") + 0.02,
            avg("tt5") + 0.02,
        )
        and avg("view", "bytes") < avg("tt5", "bytes")
        else "FAIL"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
