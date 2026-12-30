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


def switch(x, w, g, reverse=False, wrong=False):
    a, b = x.chunk(2, 1)
    s = -1 if reverse else 1
    if reverse and not wrong:
        a = a - g[1] * (b @ w[1]).tanh()
        b = b - g[0] * (a @ w[0]).tanh()
    else:
        b = b + s * g[0] * (a @ w[0]).tanh()
        a = a + s * g[1] * (b @ w[1]).tanh()
    return torch.cat([a, b], 1)


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(64, 32)
    w = rand(2, 16, 16) / 4
    g = 2 * torch.rand(24, 2) - 1
    ids = torch.randint(24, (1024,)).tolist()
    ref = torch.stack([switch(x, w, u) for u in g])
    for m in ["full", "mirror", "wrong", "tied", "double", "identity"]:
        raw = pack(
            w.repeat(24, 1, 1, 1) if m == "full" else w,
            g.mean(0, True) if m == "tied" else g,
        )
        if m == "identity":
            raw = pack(torch.zeros(1))
        if m == "double":
            raw = raw[:128] + np.frombuffer(raw[128:], "f").astype("d").tobytes()
        if m == "double":
            buf = torch.tensor(np.frombuffer(raw[128:], "d"))
            a, b = buf[:512].reshape(2, 16, 16), buf[512:].view(24, 2)
        elif m != "identity":
            a, b = load(raw)
        else:
            load(raw)

        def step(z, j, inv=False):
            if m == "identity":
                return z
            y = switch(
                z,
                a[j] if m == "full" else a,
                b[0 if m == "tied" else j],
                inv,
                m == "wrong",
            )
            return y.half().to(y.dtype) if kind == "stress" else y

        z = x.double() if m == "double" else x
        out, e = timed(lambda: torch.stack([step(z, j) for j in range(24)]))
        drift = []
        start = time.perf_counter()
        for j in ids:
            z = step(step(z, j), j, True)
            drift.append(float((z - x).norm() / x.norm()))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            peak=max(drift),
            final=drift[-1],
            first=drift[0],
            model=len(raw),
            mac=0 if m == "identity" else 512,
            sha=hashlib.sha256(raw).hexdigest(),
            cycle_s=(time.perf_counter() - start) / 1024,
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
