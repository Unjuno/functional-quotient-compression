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


import zlib


def rvq(t, c):
    books = []
    ids = []
    for _ in range(4):
        b = t[:256].clone()
        for _ in range(12):
            j = torch.cdist(t, b).argmin(1)
            n = torch.bincount(j, minlength=256)[:, None]
            b = torch.where(
                n > 0, torch.zeros_like(b).index_add_(0, j, t) / n.clamp_min(1), b
            )
        t = t - b[torch.cdist(t, b).argmin(1)]
        k = torch.cdist(c, b).argmin(1)
        books.append(b)
        ids.append(k)
        c = c - b[k]
    return torch.stack(books), torch.stack(ids, 1)


levels = dict(two=3, mirror=15, eight=255, random=15)


def encode(m, b, c, t):
    if m == "float":
        return pack(b, c), c.numel() * 4
    if m == "rvq":
        book, k = rvq(t, c)
        head = pack(b, book)
    else:
        k = ((c.clamp(-3, 3) + 3) * levels[m] / 6).round()
        head = pack(b)
    stream = zlib.compress(k.byte().numpy().tobytes(), 9)
    return head + stream, len(stream)


def decode(m, raw):
    if m == "float":
        b, c = load(raw)
    else:
        n = 128 + 2048 + (32768 if m == "rvq" else 0)
        b, *p = load(raw[:n])
        k = (
            torch.tensor(np.frombuffer(zlib.decompress(raw[n:]), "uint8"))
            .long()
            .view(1024, -1)
        )
        c = p[0][torch.arange(4), k].sum(1) if p else k.float() * 6 / levels[m] - 3
    return (c @ b).view(-1, 16, 4)


def run(seed, kind):
    torch.manual_seed(seed)
    b, r = [torch.linalg.qr(rand(64, 8)).Q.T for _ in range(2)]
    c = rand(1024, 8) * (1 if kind == "aligned" else 3)
    t = rand(4096, 8)
    x = rand(128, 16)
    target = (x @ (c @ b).view(-1, 16, 4)).argmax(-1)
    for m in ["mirror", "float", "two", "eight", "rvq", "random"]:
        raw, n = encode(m, r, c @ b @ r.T, t) if m == "random" else encode(m, b, c, t)
        y, e = timed(lambda: (x @ decode(m, raw)).argmax(-1))
        a = (y == target).float().mean(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=1 - a.mean().item(),
            useful=int((a >= 0.95).sum()),
            bits=n * 8 / 1024,
            model=len(raw),
            mac=1024 * 64 * (128 + 8),
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
