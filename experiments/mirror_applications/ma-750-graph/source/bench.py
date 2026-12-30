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


def book(m):
    i = torch.arange(32)
    if m == "gray":
        i = i ^ (i >> 1)
    a = ((i[:, None] >> torch.arange(5)) & 1).bool()
    if m == "repeat":
        return a.repeat(1, 3)
    if m == "random":
        return torch.cat(
            [a, torch.rand(32, 11, generator=torch.Generator().manual_seed(750)) > 0.5],
            1,
        )
    if m == "mirror":
        h = torch.ones(1, 1)
        for _ in range(4):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        return torch.cat([h, -h]) > 0
    return a


def unpack(raw, n):
    return torch.tensor(np.unpackbits(np.frombuffer(raw, "u1")).reshape(-1, n)).bool()


def route(q, b):
    return ((q.float() * 2 - 1) @ (b.float() * 2 - 1).T).argmax(1)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(32, 32)
    x = rand(8192, 32)
    j = torch.randint(32, (8192,))
    y = x * w[j]
    u = torch.rand(8192, 16)
    start = torch.rand(8192, 1)
    active = torch.rand(8192, 1) < 0.2
    for m in ["raw", "mirror", "repeat", "random", "gray", "clean"]:
        b = book(m)
        n = b.size(1)
        table = np.packbits(b.numpy()).tobytes()
        stream = np.packbits(b[j].numpy()).tobytes()
        payload = pack(w)
        (v,) = load(payload)
        q = unpack(stream, n)
        b = unpack(table, n)
        noise = (
            u[:, :n] < 0.05
            if kind == "aligned"
            else active & ((torch.arange(n) - (start * n).long()) % n < 4)
        )
        if m != "clean":
            q ^= noise
        ids, e = timed(lambda: route(q, b))
        err = (x * v[ids] - y).norm(dim=1) / y.norm(dim=1)
        raw = payload + table + stream
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((err > 0.5).float().mean()),
            wrong=float((ids != j).float().mean()),
            rmse=float(err.square().mean().sqrt()),
            model=len(raw),
            bits=n,
            mac=32 * n,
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
