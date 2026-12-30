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


def signs(n):
    return (
        torch.randint(2, (n, 128), generator=torch.Generator().manual_seed(748)) * 2.0
        - 1
    )


def encode(t, b, m):
    if m == "int8":
        s = t.abs().amax(1, True).clamp_min(1e-8) / 127
        return pack(s) + ((t / s).round().to(torch.int8)).numpy().tobytes()
    if m == "full":
        return pack(t)
    if m == "project":
        return pack(t @ b.T, b)
    n = 2 if m == "pair" else 4
    v = t.view(-1, n, 128)
    if m == "mean":
        return pack(v.mean(1))
    return pack((v * signs(n)).sum(1), b)


def decode(raw, m):
    if m == "int8":
        (s,) = load(raw[:4224])
        return s * torch.tensor(np.frombuffer(raw, "i1", offset=4224)).view(1024, 128)
    p = load(raw)
    if m == "full":
        return p[0]
    if m == "mean":
        return p[0].repeat_interleave(4, 0)
    a, b = p
    if m == "project":
        return a @ b
    v = (a[:, None] * signs(2 if m == "pair" else 4)).reshape(-1, 128)
    return (v @ b.T) @ b


def run(seed, kind):
    torch.manual_seed(seed)
    t = rand(1024, 16) @ rand(16, 128) / 4 if kind == "aligned" else rand(1024, 128)
    b = torch.linalg.svd(t, full_matrices=False).Vh[:16]
    x = rand(1024, 16, 128)
    ref = x * t[:, None]
    norm = torch.nn.functional.normalize
    for m in ["full", "mirror", "pair", "mean", "project", "int8"]:
        raw = encode(t, b, m)
        out, e = timed(lambda: x * decode(raw, m)[:, None])
        v = decode(raw, m)
        j = (norm(v) @ norm(t).T).argmax(1)
        ids = torch.arange(len(t))
        n = 2 if m == "pair" else 4
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            hit=float((j == ids).float().mean()),
            collision=float(((j != ids) & (j // n == ids // n)).float().mean()),
            model=len(raw),
            mac=dict(mirror=4096, pair=4096, project=2048).get(m, 0),
            sha=hashlib.sha256(raw).hexdigest(),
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
