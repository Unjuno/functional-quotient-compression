import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def pack(m, k, c, w, s):
    h = json.dumps(
        [
            m,
            dict(mirror=2, three=3).get(m, 1),
            1 / s**2 if m == "posterior" else 12,
            32,
            16,
            8,
            4,
        ]
    ).encode()
    return (
        h.ljust(128)
        + c.numpy().tobytes()
        + w.numpy().tobytes()
        + (b"" if m == "uniform" else k.numpy().tobytes())
    )


def load(b):
    m, n, beta, *_ = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return (
        m,
        n,
        beta,
        a[:256].reshape(32, 8),
        a[256:288].reshape(8, 4),
        a[288:].reshape(-1, 16),
    )


def forward(x, q, m, n, beta, c, w, k):
    if m == "uniform":
        p = t.full((len(q), 32), 1 / 32)
    elif m == "nearest":
        p = t.nn.functional.one_hot((q @ k.T).argmax(1), 32).float()
    else:
        for j in range(n):
            p = (beta * (q @ k.T)).softmax(1)
            if j + 1 < n:
                q = p @ k
    return (x * (p @ c)) @ w, p


def run(seed, kind):
    t.manual_seed(seed)
    k = t.nn.functional.normalize(t.randn(32, 16))
    c, w = t.randn(32, 8), t.randn(8, 4)
    ids = t.randint(32, (4096,))
    s = 0.25 if kind == "aligned" else 0.55
    q = k[ids] + s * t.randn(4096, 16)
    x = t.randn(4096, 8)
    y = (x * c[ids]) @ w
    for m in ["uniform", "nearest", "one", "posterior", "three", "mirror"]:
        b = pack(m, k, c, w, s)
        state = load(b)
        assert (
            t.equal(state[3], c)
            and t.equal(state[4], w)
            and (m == "uniform" or t.equal(state[5], k))
        )
        times = []
        for _ in range(24):
            start = time.perf_counter()
            out, p = forward(x, q, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).square().sum() / y.square().sum()),
            entropy=float(-(p * p.clamp_min(1e-30).log()).sum(1).mean()),
            hit=float((p.argmax(1) == ids).float().mean()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(times[3:]),
            examples=4096,
            mac_per_example=288 + (0 if m == "uniform" else (2 * state[1] - 1) * 512),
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
