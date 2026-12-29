import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def maps(m, w, a, idx):
    z = t.nn.functional.pad(w, (0, 0, 0, 16 - w.size(1)))
    if m == "private":
        return z
    if m == "tied":
        return z.expand(4, -1, -1)
    z = t.stack([z[0].roll(4 * i, 0) for i in idx])
    if m == "gain":
        return z * (1 + a[:, None].repeat_interleave(2, -1))
    if m == "mirror":
        c, s = a[:, None].cos(), a[:, None].sin()
        u, v = z[..., ::2], z[..., 1::2]
        return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
    return z


def dump(m, w, a, idx):
    return (
        json.dumps([m, w.shape, 16, 4, len(idx)]).encode().ljust(128)
        + bytes(idx)
        + w.numpy().tobytes()
        + a.numpy().tobytes()
    )


def load(b):
    m, shape, _, _, n = json.loads(b[:128])
    idx = list(b[128 : 128 + n])
    z = t.frombuffer(bytearray(b[128 + n :]), dtype=t.float32)
    k = shape[0] * shape[1] * 16
    return lambda: maps(m, z[:k].reshape(shape), z[k:].reshape(4, -1), idx)


def run(seed, kind):
    t.manual_seed(seed)
    h = t.randn(16, 16) / 4
    z = t.randn(4, 16, 16)
    target = t.stack([h.roll(4 * i, 0) for i in range(4)]) @ t.matrix_exp(
        0.06 * (z - z.mT)
    )
    if kind == "stress":
        target = t.randn(4, 16, 16) / 4
    x = t.randn(4, 256, 16)
    y = x @ target
    for m in ["private", "tied", "phase", "gain", "mirror"]:
        idx = [] if m in ["private", "tied"] else list(range(4))
        w = t.empty(4 if m == "private" else 1, 0, 16)
        a = t.zeros(4, 8 if m in ["gain", "mirror"] else 0)
        train = 0.0
        for n in range(1, 5):
            start = time.perf_counter()
            p = t.zeros(len(w), 4, 16, requires_grad=True)
            opt = t.optim.Adam(
                [p] + ([a.requires_grad_()] if n == 1 and a.numel() else []), lr=0.05
            )
            for _ in range(80):
                opt.zero_grad()
                pred = maps(m, t.cat([w, p], 1), a, idx)
                (pred - target).square().mean().backward()
                opt.step()
            w = t.cat([w, p.detach()], 1)
            a = a.detach()
            train += time.perf_counter() - start
            if n == 3:
                continue
            b = dump(m, w, a, idx)
            f = load(b)
            out = x @ f()
            assert t.equal(out, x @ maps(m, w, a, idx))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                x @ f()
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                n=n,
                nmse=float((out - y).square().sum() / y.square().sum()),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=80 * n,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1024,
                mac_per_input=256,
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
