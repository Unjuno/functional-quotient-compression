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


from sklearn.datasets import load_digits
from sklearn.metrics import average_precision_score
import functools
from torch import nn

d = load_digits()
x = torch.tensor(d.data, dtype=torch.float32) / 16
y = torch.tensor(d.target)


def events(a, rev):
    h = torch.linspace(1.5, 0.5, 12)
    if rev:
        h = h.flip(0)
    return (torch.rand(12, *a.shape) < h[:, None, None] * a).float()


def fire(e, w, v, t, gain=False):
    h = torch.zeros(len(t), len(e[0]), 64)
    z = torch.zeros_like(h)
    for a, b in zip(e @ w, t.T):
        b = b[:, None, None]
        h = h + (a / b if gain else a)
        k = (h >= (1 if gain else b)).float()
        h = h - (k if gain else k * b)
        z += k
    return z @ v, z.sum((1, 2)) / len(e[0])


@functools.lru_cache(None)
def train(seed):
    torch.manual_seed(seed)
    f = nn.Sequential(
        nn.Linear(64, 64, bias=False), nn.ReLU(), nn.Linear(64, 10, bias=False)
    )
    opt = torch.optim.Adam(f.parameters(), lr=0.01)
    for _ in range(400):
        j = torch.randint(1200, (128,))
        loss = nn.functional.cross_entropy(f(x[j]), y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    w, v = [p.detach().T for p in f.parameters()]
    a = x[1200:1400] @ w
    s = torch.arange(1, 9) * 0.2 * a[a > 0].median()
    t = s[:, None, None] * torch.stack(
        [torch.linspace(1 - r, 1 + r, 12) for r in (-0.4, 0, 0.4)]
    )
    o, h = fire(events(x[1200:1400], False), w, v, t.flatten(0, 1))
    l = (
        nn.functional.cross_entropy(
            o.flatten(0, 1), y[1200:1400].repeat(24), reduction="none"
        )
        .view(8, 3, -1)
        .mean(2)
    )
    j = (l + torch.arange(8)[:, None] * 0.001 * h.view(8, 3)).argmin(1)
    return w, v, s, t[torch.arange(8), j]


def schedule(m, p):
    if m == "scalar":
        return p[0][:, None].expand(8, 12)
    if m == "fixed":
        return p[0].expand(8, 12)
    if len(p) == 2:
        return p[0] @ p[1]
    return p[0]


def run(seed, kind):
    w, v, s, t = train(seed)
    torch.manual_seed(seed + 100)
    e = events(x[1400:], kind == "stress")
    u, b, r = torch.linalg.svd(t, full_matrices=False)
    labels = np.eye(10)[y[1400:].numpy()]
    for m, q in dict(
        mirror=[u[:, :1] * b[:1], r[:1]],
        rank2=[u[:, :2] * b[:2], r[:2]],
        gain=[t],
        table=[t],
        fixed=[s[3:4]],
        scalar=[s],
    ).items():
        raw = pack(w, v, *q)
        W, V, *p = load(raw)
        (o, h), delay = timed(lambda: fire(e, W, V, schedule(m, p), m == "gain"))
        ap = [float(average_precision_score(labels, z.softmax(1).numpy())) for z in o]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean(ap)),
            acc=float((o.argmax(2) == y[1400:]).float().mean()),
            spikes=float(h.mean()),
            pj=float(e.sum() * 64 / len(labels) + 10 * h.mean()),
            model=len(raw),
            rule=len(raw) - len(pack(w, v)),
            eval_s=delay,
            sha=hashlib.sha256(raw).hexdigest(),
            **{f"ap{i}": a for i, a in enumerate(ap)},
            **{f"h{i}": float(a) for i, a in enumerate(h)},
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
