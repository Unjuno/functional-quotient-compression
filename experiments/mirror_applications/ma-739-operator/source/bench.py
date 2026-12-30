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


def bank():
    h = torch.ones(1, 1)
    for _ in range(5):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    signs = (
        torch.randint(2, (15, 1, 32), generator=torch.Generator().manual_seed(739)) * 2
        - 1
    )
    return torch.cat([torch.eye(32)[None], h * signs / 32**0.5])


def quant(z, bits):
    n = 2 ** (bits - 1) - 1
    s = z.abs().amax(-2, True).clamp_min(1e-8) / n
    return (z / s).round().clamp(-n, n).to(torch.int8), s


def encode(w, b, idx, bits, m):
    head = json.dumps([bits, m]).encode().ljust(128)
    if m == "full":
        return head + w.numpy().tobytes()
    u, s = quant(b[idx] @ w, bits)
    u = u.flatten()
    if bits == 4:
        u = (u[::2] & 15) | (u[1::2] << 4)
    return (
        head
        + s.numpy().tobytes()
        + u.numpy().tobytes()
        + (b"" if m in ("plain", "fixed") else idx.byte().numpy().tobytes())
    )


def decode(raw, b):
    bits, m = json.loads(raw[:128])

    def get(start, n, dt="f"):
        return torch.tensor(np.frombuffer(raw, dt, count=n, offset=start))

    if m == "full":
        return get(128, 65536).view(8, 16, 32, 16)
    s = get(128, 2048).view(8, 16, 1, 16)
    u = get(8320, 8192 * bits, "i1")
    if bits == 4:
        u = torch.stack([(u << 4) >> 4, u >> 4], 1)
    z = u.reshape(8, 16, 32, 16) * s
    if m == "plain":
        return z
    idx = (
        1
        if m == "fixed"
        else get(8320 + 8192 * bits, -1, "u1")
        .long()
        .reshape(-1, 16 if m != "global" else 1)
    )
    return b[idx].mT @ z


def run(seed, kind):
    torch.manual_seed(seed)
    b = bank()
    w = rand(8, 16, 32, 16)
    if kind == "aligned":
        w = w[:1] + 0.15 * w
        w[:, torch.arange(16), torch.arange(16)] += 12
    x = rand(16, 128, 32)
    ref = x @ w
    rows = {}
    for bits in [4, 8]:
        z = b[:, None, None] @ w
        u, s = quant(z, bits)
        err = (z - u * s).square().sum((-1, -2))
        if bits == 4:
            shared = err.sum(1).argmin(0)
            global_id = err.sum((1, 2)).argmin().view(1)
        for m, idx in [
            ("full", 0),
            ("mirror", shared),
            ("fixed", 1),
            ("plain", 0),
            ("private", err.argmin(0)),
            ("global", global_id),
        ]:
            raw = encode(w, b, idx, bits, m)
            out, e = timed(lambda: x @ decode(raw, b))
            r = rows.setdefault(
                m, dict(seed=seed, kind=kind, mode=m, mac=8 * 16 * 128 * 32 * 16)
            )
            r["error" if bits == 4 else "err8"] = float((out - ref).norm() / ref.norm())
            r["model" + str(bits)] = len(raw)
            r["eval" + str(bits)] = e
            r["sha" if bits == 4 else "sha8"] = hashlib.sha256(raw).hexdigest()
            r["drift"] = float(
                (x @ (b[idx].mT @ (b[idx] @ w)) - ref).norm() / ref.norm()
            )
    yield from rows.values()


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
