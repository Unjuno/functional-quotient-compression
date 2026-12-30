import torch, time, statistics, json, sys, csv, hashlib, numpy as np, zlib
from pathlib import Path

torch.set_num_threads(1)


def bits(x, k):
    return np.packbits((x.astype(int).ravel()[:, None] >> np.arange(k)) & 1).tobytes()


def encode(m, r):
    if m == "raw":
        return bits(r, 3)
    if m == "zip":
        return zlib.compress(bits(r, 3), 9)
    if m == "whole":
        d, i = np.unique(r, axis=0, return_inverse=True)
        return (
            len(d).to_bytes(2, "little")
            + bits(d, 3)
            + bits(i, max(1, (len(d) - 1).bit_length()))
        )
    n = 2 if m == "pairs" else 4
    raw = b""
    for a in range(0, 12, n):
        u = r[:, a : a + n]
        d, c = np.unique(u, axis=0, return_counts=True)
        d = d[np.argsort(-c)[:16]]
        d = np.resize(d, (16, n))
        i = (u[:, None] != d).sum(2).argmin(1)
        raw += bits(d, 3) + bits(i, 4)
        if m != "lossy":
            j = np.flatnonzero(u != d[i])
            raw += (
                len(j).to_bytes(2, "little")
                + bits(j, 9 if n == 2 else 10)
                + bits(u.flatten()[j], 3)
            )
    return raw


def decode(m, b):
    pos = 0

    def read(n, k):
        nonlocal pos
        size = (n * k + 7) // 8
        a = np.unpackbits(np.frombuffer(b, "u1", size, pos))[: n * k].reshape(n, k) @ (
            1 << np.arange(k)
        )
        pos += size
        return a

    def count():
        nonlocal pos
        pos += 2
        return int.from_bytes(b[pos - 2 : pos], "little")

    if m == "zip":
        return decode("raw", zlib.decompress(b))
    if m == "raw":
        return read(3072, 3).reshape(256, 12)
    if m == "whole":
        k = count()
        return read(k * 12, 3).reshape(k, 12)[read(256, max(1, (k - 1).bit_length()))]
    n = 2 if m == "pairs" else 4
    out = []
    for _ in range(12 // n):
        u = read(16 * n, 3).reshape(16, n)[read(256, 4)]
        if m != "lossy":
            k = count()
            j = read(k, 9 if n == 2 else 10)
            u.flat[j] = read(k, 3)
        out.append(u)
    assert pos == len(b)
    return np.hstack(out)


def forward(x, w, r):
    for j in range(12):
        x = x + 0.25 * torch.bmm(x, w[j, r[:, j]]).tanh()
    return x


def timed(f):
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


def run(seed, kind):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    r = np.hstack(
        [rng.integers(8, size=(16, 4))[rng.integers(16, size=256)] for _ in range(3)]
    )
    j = np.where(rng.random(256) < 0.1)[0]
    r[j, rng.integers(12, size=len(j))] += 1
    r %= 8
    if kind == "stress":
        r = rng.integers(8, size=(256, 12))
    w = torch.randn(12, 8, 8, 8) / 8**0.5
    x = torch.randn(256, 64, 8)
    target = forward(x, w, torch.tensor(r))
    for m in ["raw", "zip", "whole", "mirror", "lossy", "pairs"]:
        code = encode(m, r)
        raw = (
            json.dumps([m, 256, 12, 8, 8, 0.25]).encode().ljust(128)
            + w.numpy().tobytes()
            + code
        )
        bank = torch.tensor(np.frombuffer(raw, "f", w.numel(), 128)).reshape_as(w)

        def route():
            return torch.tensor(
                decode(json.loads(raw[:128])[0], raw[128 + 4 * w.numel() :])
            )

        ids = route()
        pred = forward(x, bank, ids)
        if m != "lossy":
            assert torch.equal(pred, target) and np.array_equal(ids.numpy(), r)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - target).square().mean() / (target - x).square().mean()),
            exact=float((ids.numpy() == r).all(1).mean()),
            model=len(raw),
            code=len(code),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=timed(lambda: forward(x, bank, ids)),
            route_s=timed(route),
            mac=768,
            active=12,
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
