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


def rotate(x, a):
    z = torch.view_as_complex(x.unflatten(-1, (16, 2)).contiguous())
    return torch.view_as_real(
        z * torch.polar(torch.ones_like(a), a).unsqueeze(-2)
    ).flatten(-2)


def encode(x, a, m):
    if m == "after":
        x = rotate(x, a)
    bit = 32 if m == "full" else 8 if m == "int8" else 4
    header = json.dumps([list(x.shape), bit, m]).encode().ljust(128)
    if bit == 32:
        payload = x.numpy().tobytes()
    else:
        n = 2 ** (bit - 1) - 1
        s = x.abs().amax(-1, True).clamp_min(1e-8) / n
        u = (x / s).round().clamp(-n, n).to(torch.int8).flatten()
        if bit == 4:
            u = (u[::2] & 15) | (u[1::2] << 4)
        payload = s.numpy().tobytes() + u.numpy().tobytes()
    return header + payload + (b"" if m in ("plain", "after") else a.numpy().tobytes())


def read(raw, q):
    shape, bit, m = json.loads(raw[:128])
    n = int(np.prod(shape))

    def get(pos, count, dtype="f"):
        return torch.tensor(np.frombuffer(raw, dtype, offset=pos, count=count))

    if bit == 32:
        x = get(128, n).view(shape)
        end = 128 + 4 * n
    else:
        s = get(128, n // 32).view(-1, 1)
        pos = 128 + n // 8
        u = get(pos, n * bit // 8, "i1")
        end = pos + n * bit // 8
        if bit == 4:
            u = torch.stack([(u << 4) >> 4, u >> 4], 1)
        x = (u.reshape(-1, 32) * s).view(shape)
    if m not in ("plain", "after"):
        a = get(end, 256).view(2, 8, 16)
        if m == "fold":
            q = rotate(q, -a[0])
        else:
            x = rotate(x, a)
    y = (q @ x[0].mT / 32**0.5).softmax(-1) @ x[1]
    return rotate(y, a[1]) if m == "fold" else y


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(2, 1, 512, 32)
    if kind == "stress":
        x[..., 0] += 12
    a = rand(2, 8, 16)
    q = rand(8, 64, 32)
    for m in ["full", "mirror", "after", "fold", "int8", "plain"]:
        raw, enc = timed(lambda: encode(x, a, m))
        out, e = timed(lambda: read(raw, q))
        if m == "full":
            y = out
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).norm() / y.norm()),
            model=len(raw),
            bits=len(raw) * 8 / 512,
            rotated_pairs=0
            if m in ("plain", "after")
            else 2 * 8 * 16 * (64 if m == "fold" else 512),
            mac=2 * 8 * 64 * 512 * 32,
            sha=hashlib.sha256(raw).hexdigest(),
            enc_s=enc,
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
