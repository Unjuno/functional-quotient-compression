import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def compress(w):
    mean = w.mean(0)
    u, s, v = t.linalg.svd(w - mean, full_matrices=False)
    return [mean, v[:4], u[:, :4] * s[:4]]


def mix(x, w, p):
    return ((x @ w.reshape(-1, 16, 16)).transpose(0, 1) * p[:, :, None]).sum(1)


def forward(x, m, r, parts):
    p = (r if r.ndim == 1 else x @ r).softmax(-1)
    if len(parts) == 1:
        return mix(x, parts[0], p.expand(len(x), 8))
    mean, v, z = parts
    if m == "output":
        return mix(x, mean + z @ v, p)
    return x @ mean.reshape(16, 16) + mix(x, v, (p @ z).expand(len(x), 4))


def pack(m, r, parts):
    h = json.dumps([m, 8, 16, 4]).encode().ljust(128)
    return h + b"".join(a.detach().contiguous().numpy().tobytes() for a in [r, *parts])


def load(b):
    m = json.loads(b[:128])[0]
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    n = 8 if "static" in m else 128
    r = a[:n].reshape(8) if n == 8 else a[:n].reshape(16, 8)
    a = a[n:]
    return (
        m,
        r,
        [a.reshape(8, 256)]
        if m.startswith("full")
        else [a[:256], a[256:1280].reshape(4, 256), a[1280:].reshape(8, 4)],
    )


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(8, 4) @ t.randn(4, 256) * 0.125 + 0.01 * t.randn(8, 256)
    stress = t.randn(8, 256) * 0.25
    if kind == "stress":
        w = stress
    basis = compress(w)
    router = t.randn(16, 8) * 0.35
    xs = t.randn(200, 64, 16)
    test = t.randn(2048, 16)
    ys = forward(xs.flatten(0, 1), "full", router, [w]).reshape_as(xs)
    y = forward(test, "full", router, [w])
    for m in ["fullstatic", "full", "static", "output", "mirror"]:
        parts = [w] if m.startswith("full") else basis
        r = t.zeros(8 if "static" in m else (16, 8), requires_grad=True)
        opt = t.optim.Adam([r], lr=0.03)
        start = time.perf_counter()
        for x, z in zip(xs, ys):
            opt.zero_grad()
            (forward(x, m, r, parts) - z).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = pack(m, r, parts)
            state = load(b)
            out = forward(test, *state)
            t.testing.assert_close(out, forward(test, m, r, parts))
            delta = (
                float((out - forward(test, "output", r, parts)).norm() / out.norm())
                if m == "mirror"
                else 0.0
            )
            times = []
            for _ in range(39):
                start = time.perf_counter()
                forward(test, *state)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=float((out - y).square().sum() / y.square().sum()),
                equiv=delta,
                model=len(b),
                router_bytes=r.numel() * 4,
                sha=hashlib.sha256(b).hexdigest(),
                updates=200,
                train_s=train,
                eval_s=statistics.median(times[8:]),
                examples=2048,
                mac_per_example=(
                    2176
                    if m in ["output", "full"]
                    else 2048
                    if m == "fullstatic"
                    else 1280
                    if m == "static"
                    else 1472
                ),
                extra_batch_mac=dict(output=8192, static=32).get(m, 0),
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
