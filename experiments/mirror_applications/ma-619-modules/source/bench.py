import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn
unit = torch.nn.functional.normalize


def expand(k):
    return torch.cat([k[0].repeat_interleave(32, 0), k[1].repeat(32, 1)], 1)


def factor(k):
    a, b = k.reshape(32, 32, 24).chunk(2, -1)
    return torch.stack([unit(a.mean(1)), unit(b.mean(0))])


def route(m, k, q):
    if m == "oracle":
        return q
    if m == "mirror":
        return (q[:, :12] @ k[0].T).argmax(1) * 32 + (q[:, 12:] @ k[1].T).argmax(1)
    return (q @ k.T).argmax(1)


def interpret(p, x, j):
    a, b, c = p
    return ((x @ a) * c[j]).tanh() @ b


def pack(m, p, k):
    return (
        json.dumps([m, 32, 12, 16, 8, list(k.shape)]).encode().ljust(128)
        + b"".join(v.numpy().tobytes() for v in p)
        + k.numpy().astype("f2" if m == "half" else "f").tobytes()
    )


def load(raw):
    m, *_, shape = json.loads(raw[:128])
    a, b, c = torch.tensor(np.frombuffer(raw, "f", 8448, 128)).split([128, 128, 8192])
    k = (
        torch.tensor(
            np.frombuffer(raw, "f2" if m == "half" else "f", offset=128 + 8448 * 4)
        )
        .float()
        .reshape(shape)
    )
    return m, [a.reshape(16, 8), b.reshape(8, 16), c.reshape(1024, 8)], k


def timed(f):
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


def run(seed, kind):
    torch.manual_seed(seed)
    k = expand(torch.stack([unit(rand(32, 12)), unit(rand(32, 12))]))
    other = unit(rand(2048, 12)).reshape(1024, 24)
    if kind == "stress":
        k = other
    p = [rand(16, 8) / 4, rand(8, 16) / 3, rand(1024, 8)]
    ids = torch.arange(1024).repeat(4)
    q = k[ids] + 0.1 * rand(4096, 24)
    x = rand(4096, 16)
    y = interpret(p, x, ids)
    f = factor(k)
    for m, key in [
        ("dense", k),
        ("mirror", f),
        ("half", k),
        ("random", k[torch.randperm(1024)]),
        ("oracle", torch.empty(0)),
        ("flat", expand(f)),
    ]:
        raw = pack(m, p, key)
        mode, bank, w = load(raw)

        def lookup():
            return route(mode, w, ids if mode == "oracle" else q)

        j = lookup()
        z = interpret(bank, x, j)
        ok = (j == ids) & ((z - y).abs().amax(1) < 1e-5)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((z - y).square().mean() / y.square().mean()),
            recall=float((j == ids).float().mean()),
            verified=int(ok.reshape(4, -1).all(0).sum()),
            model=len(raw),
            keys=len(raw) - 128 - 8448 * 4,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=timed(lambda: interpret(bank, x, lookup())),
            route_s=timed(lookup),
            mac=dict(mirror=768, oracle=0).get(m, 24576),
            apply_mac=256,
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
