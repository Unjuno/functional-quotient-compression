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


@functools.lru_cache(None)
def data():
    raw = Path(os.environ["MLZIP"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    )
    z = zipfile.ZipFile(io.BytesIO(raw))
    rows = [
        l.split("|") for l in z.read("ml-100k/u.item").decode("latin1").splitlines()
    ]
    x = torch.tensor(
        [
            [*map(int, r[-19:]), (int(r[2][-4:]) - 1980) / 20 if r[2] else 0.0]
            for r in rows
        ]
    )
    group = torch.where(x[:, 5] > 0, 2, ((torch.arange(len(x)) + 1) % 5 == 0).long())
    ratings = np.loadtxt(io.BytesIO(z.read("ml-100k/u.data")), dtype=int)
    seq = [[] for _ in range(944)]
    for u, i, r, t in sorted(ratings.tolist(), key=lambda a: a[3]):
        if r >= 4:
            seq[u].append(i - 1)
    splits = [[], [], []]
    for s in seq:
        if not s:
            continue
        h = [i for i in s[: int(0.8 * len(s))] if group[i] == 0]
        for k in range(5, len(h)):
            splits[0].append(h[k - 5 : k + 1])
        if len(h) >= 5 and group[s[-1]]:
            splits[int(group[s[-1]])].append(h[-5:] + [s[-1]])
    return x, group, [torch.tensor(s) for s in splits]


def quant(x, mask):
    books = []
    codes = []
    for a in x.chunk(4, 1):
        b = a[mask]
        c = b[torch.randperm(len(b))[:16]]
        for _ in range(20):
            j = torch.cdist(b, c).argmin(1)
            n = torch.bincount(j, minlength=16)[:, None]
            c = torch.where(
                n > 0, torch.zeros_like(c).index_add_(0, j, b) / n.clamp_min(1), c
            )
        books.append(c)
        codes.append(torch.cdist(a, c).argmin(1))
    h = torch.stack(codes, 1).byte()
    return torch.stack(books), (h[:, ::2] * 16 + h[:, 1::2]).numpy().tobytes()


def unpack(b, raw):
    v = torch.tensor(np.frombuffer(raw, "uint8")).long().view(-1, 2)
    j = torch.stack([v // 16, v % 16], 2).flatten(1)
    return b[torch.arange(4), j].flatten(1)


def score(m, p, x, h, c):
    a = x[h]
    u = a.mean(1)
    if m == "uniform":
        return torch.zeros(len(h), len(c))
    if m == "last":
        u = a[:, -1]
    z = u @ p[0]
    if len(p) > 1:
        g = u @ p[1]
        if len(p) > 2:
            g = g @ p[2]
        z = z * (1 + g.tanh())
    return z @ x[c].T


@functools.lru_cache(None)
def fit(seed):
    x, g, (t, *_) = data()
    torch.manual_seed(seed)
    b, code = quant(x, g == 0)
    v = unpack(b, code)
    c = torch.where(g == 0)[0]
    out = {}
    for m in ["mirror", "plain", "dense", "raw", "last", "uniform"]:
        torch.manual_seed(seed)
        p = [torch.eye(20)]
        if m == "mirror":
            p.extend([rand(20, 2) * 0.1, torch.zeros(2, 20)])
        if m == "dense":
            p.append(torch.zeros(20, 20))
        if m != "uniform":
            opt = torch.optim.Adam([a.requires_grad_() for a in p], lr=0.01)
            torch.manual_seed(seed + 123)
            for _ in range(300):
                a = t[torch.randint(len(t), (128,))]
                loss = torch.nn.functional.cross_entropy(
                    score(m, p, x if m == "raw" else v, a[:, :5], c),
                    torch.searchsorted(c, a[:, 5].contiguous()),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        raw = pack(x if m == "raw" else b, *[a.detach() for a in p])
        out[m] = (raw, b"" if m == "raw" else code)
    return out


def run(seed, kind):
    _, g, s = data()
    k = 0 if seed == 1068000 else 1 + int(kind == "stress")
    a = s[k][:512]
    c = torch.where(g == k)[0]
    for m, (raw, code) in fit(seed).items():
        b, *p = load(raw)
        x = unpack(b, code) if code else b
        y, e = timed(lambda: score(m, p, x, a[:, :5], c))
        ids = c[y.argsort(dim=1, descending=True, stable=True)[:, :10]]
        hit = (ids == a[:, 5:]).float()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((hit / torch.arange(2, 12).log2()).sum(1).mean()),
            hr=float(hit.sum(1).mean()),
            queries=len(a),
            items=len(c),
            model=len(raw) + len(code),
            mac=0 if m == "uniform" else sum(z.numel() for z in p) + 20 * len(c),
            eval_s=e,
            sha=hashlib.sha256(raw + code).hexdigest(),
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
