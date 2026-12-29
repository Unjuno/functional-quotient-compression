import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
idx = (t.arange(16)[:, None] - t.arange(16)) % 16


def transform(x, m, a):
    if m == "rank":
        return x + (x @ a[:, :16, None]) * a[:, None, 16:]
    for j in range(dict(two=2, four=4, mirror=2).get(m, 0)):
        d = 2**j
        u, v = x.reshape(8, -1, 8 // d, 2, d).unbind(3)
        z = a[:, 8 * j : 8 * j + 8].reshape(8, 1, 8 // d, d)
        c, s = z.cos(), z.sin()
        x = t.stack([u * c - v * s, u * s + v * c], 3).flatten(2)
    if m in ["circ", "mirror"]:
        x = x + x @ a[:, -16:][:, idx]
    return x


def dump(m, w, a):
    return (
        json.dumps([m, 8, 16]).encode().ljust(128)
        + w.numpy().tobytes()
        + a.detach().numpy().tobytes()
    )


def load(b):
    m = json.loads(b[:128])[0]
    z = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return lambda x: transform(x @ z[:256].reshape(16, 16), m, z[256:].reshape(8, -1))


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(16, 16) / 4
    h = w.expand(8, -1, -1)
    skew = t.zeros(8, 16, 16)
    i = t.arange(0, 16, 2)
    skew[:, i, i + 1] = 0.25 * t.randn(8, 8)
    delta = skew - skew.mT + 0.08 * t.randn(8, 16)[:, idx]
    if kind == "stress":
        delta = 0.1 * t.randn(8, 16, 16)
    target = h + h @ delta
    x = t.randn(8, 128, 16)
    y = x @ target
    errors = {}
    for m, n in dict(base=0, two=16, circ=16, four=32, rank=32, mirror=32).items():
        if m == "mirror" and seed == 285000 and kind == "aligned":
            assert max(errors["two"], errors["circ"]) <= 0.95 * errors["base"]
        a = t.zeros(8, n)
        if m == "rank":
            a[:, :16].normal_(0, 0.1)
        start = time.perf_counter()
        if n:
            a.requires_grad_()
            opt = t.optim.Adam([a], lr=0.03)
            for _ in range(120):
                opt.zero_grad()
                (transform(h, m, a) - target).square().mean().backward()
                opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = dump(m, w, a)
            f = load(b)
            out = f(x)
            assert t.equal(out, transform(x @ w, m, a))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(x)
                times.append(time.perf_counter() - start)
            errors[m] = float((out - y).square().sum() / y.square().sum())
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=errors[m],
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=120 if n else 0,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1024,
                mac_per_input=256 + dict(circ=256, mirror=256, rank=32).get(m, 0),
                rotation_mults=dict(two=64, four=128, mirror=64).get(m, 0),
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
