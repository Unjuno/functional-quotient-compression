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


def features(n):
    t = torch.arange(n) / 1024
    return torch.cos(2 * torch.pi * torch.arange(64)[:, None] * t) * torch.exp(-2 * t)


def encode(w, m):
    if m == "full":
        return [w]
    if m == "table":
        return [w @ features(1024)]
    b = torch.linalg.svd(w, full_matrices=False).Vh[: 2 if m == "half" else 4]
    z = w @ b.T
    return [z.relu() if m == "positive" else z, b]


def generate(p, m):
    if m == "table":
        return p[0]
    f = features(1024)
    if m == "full":
        return p[0] @ f
    z, b = p
    return (z @ b) @ f if m == "late" else z @ (b @ f)


def conv(x, h):
    n = x.size(-1)
    return (
        x.sigmoid()
        * torch.fft.irfft(
            torch.fft.rfft(x, 2 * n) * torch.fft.rfft(h, 2 * n)[:, None], 2 * n
        )[..., :n]
    )


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(32, 4) @ rand(4, 64) / 2 if kind == "aligned" else rand(32, 64)
    x = rand(32, 8, 1024)
    y = conv(x, w @ features(1024))
    for m in ["full", "mirror", "half", "late", "positive", "table"]:
        raw = pack(*encode(w, m))
        p = load(raw)
        h, g = timed(lambda: generate(p, m))
        out, e = timed(lambda: conv(x, h))
        mac = (
            0
            if m == "table"
            else 32 * 64 * 1024 + (8192 if m == "late" else 0)
            if m in ("full", "late")
            else len(p[1]) * 96 * 1024
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).norm() / y.norm()),
            model=len(raw),
            mac=mac,
            sha=hashlib.sha256(raw).hexdigest(),
            gen_s=g,
            eval_s=e,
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
