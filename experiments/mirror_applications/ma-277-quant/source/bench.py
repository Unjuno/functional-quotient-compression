import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def quant(x, s):
    return (x / s).round().clamp(-127, 127).to(t.int8)


def view(x, a, m):
    if m == "gain":
        return x * (1 + a[:, None])
    if m not in ["mirror", "oft"]:
        return x
    for j, p in enumerate(a.split(32, -1)):
        d = 2**j
        u, v = x.reshape(4, -1, 32 // d, 2, d).unbind(-2)
        z = p.reshape(4, 1, -1, d)
        if m == "oft":
            c, s = (1 - z * z) / (1 + z * z), 2 * z / (1 + z * z)
        else:
            c, s = z.cos(), z.sin()
        x = t.stack([u * c - v * s, u * s + v * c], -2).reshape_as(x)
    return x


def extra(y, x, a, m):
    if m == "lora":
        return y + (x @ a[:, :64, None]) * a[:, None, 64:]
    return y


def dump(m, w, a):
    s = w.abs().max() / 127
    return (
        json.dumps([m, 4, 64, 127]).encode().ljust(128)
        + quant(w, s).numpy().tobytes()
        + t.cat([s[None], a.detach().flatten()]).numpy().tobytes()
    )


def load(b):
    m = json.loads(b[:128])[0]
    q = t.frombuffer(bytearray(b[128:4224]), dtype=t.int8).reshape(64, 64)
    z = t.frombuffer(bytearray(b[4224:]), dtype=t.float32)
    a = z[1:].reshape(4, -1)

    def f(x):
        u = view(x, a, m).reshape(-1, 64)
        scale = u.abs().amax(1, keepdim=True).clamp_min(1e-10) / 127
        y = t._int_mm(quant(u, scale), q) * scale * z[0]
        return extra(y.reshape_as(x), x, a, m)

    return f


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(64, 64) / 8
    z = t.randn(4, 16, 4, 4)
    r = t.matrix_exp(0.15 * (z - z.mT))
    teacher = t.stack([t.block_diag(*b) for b in r]) @ w
    if kind == "stress":
        teacher = w + t.randn(4, 64, 1) @ t.randn(4, 1, 64) / 32
    x = t.randn(4, 256, 64)
    test = t.randn(4, 512, 64)
    y = x @ teacher
    target = test @ teacher
    for m, n in dict(base=0, oft=32, mirror=64, gain=64, lora=128).items():
        a = t.zeros(4, n)
        if m == "lora":
            a[:, :64].normal_(0, 0.1)
        start = time.perf_counter()
        if n:
            a.requires_grad_()
            opt = t.optim.Adam([a], lr=0.03)
            for _ in range(100):
                opt.zero_grad()
                pred = extra(view(x, a, m) @ w, x, a, m)
                (pred - y).square().mean().backward()
                opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = dump(m, w, a)
            f = load(b)
            out = f(test)
            assert t.equal(out, load(bytes(bytearray(b)))(test))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((out - target).square().sum() / target.square().sum()),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=100 if n else 0,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=2048,
                int_mac_per_input=4096,
                extra_mults_per_input=dict(mirror=256, oft=128, gain=64, lora=128).get(
                    m, 0
                ),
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
