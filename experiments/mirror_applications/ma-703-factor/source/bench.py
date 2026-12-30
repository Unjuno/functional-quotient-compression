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


unit = lambda x: torch.nn.functional.normalize(x, dim=-1)


def reflect(x, u):
    return x - 2 * (x * u[..., None, :]).sum(-1, True) * u[..., None, :]


def apply(x, p, m):
    if m == "full":
        return reflect(x, p[0])
    a, b = p
    o = a[0]
    if m == "product":
        return reflect(reflect(reflect(x, a[:, None]), o), torch.cat([o[None], b]))
    if m == "nearest":
        return reflect(x, a[:, None])
    b = torch.cat([o[None], b])

    def chart(v):
        c = (v @ o)[:, None]
        if m == "mirror":
            return v / c
        return v * c.sign() if m == "sync" else v

    return reflect(x, unit(chart(a)[:, None] + chart(b) - o))


def run(seed, kind):
    torch.manual_seed(seed)
    o = unit(rand(32))

    def offsets():
        v = rand(8, 32)
        v[0] = 0
        return 0.9 * unit(v - (v @ o)[:, None] * o)

    t = (
        unit(o + offsets()[:, None] + offsets())
        if kind == "aligned"
        else unit(rand(8, 8, 32))
    )
    t *= rand(8, 8, 1).sign()
    x = rand(8, 8, 128, 32)
    y = reflect(x, t)
    for m in ["full", "mirror", "product", "raw", "nearest", "sync"]:
        raw = pack(t) if m == "full" else pack(t[:, 0], t[0, 1:])
        p = load(raw)
        out, e = timed(lambda: apply(x, p, m))
        err = (out - y).norm(dim=(-2, -1)) / y.norm(dim=(-2, -1))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[1:, 1:].mean()),
            seen=float(torch.cat([err[0], err[1:, 0]]).mean()),
            model=len(raw),
            dots=3 if m == "product" else 1,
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
