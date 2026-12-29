import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
widths = list(range(16, 113, 16))
nn = t.nn


def timed(fn, n=31):
    times = []
    for _ in range(n + 8):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times[8:])


def child(x, a, b, h):
    return (x @ a[:, :h]).relu() @ b[:h]


def pack(m, ids, parts):
    header = json.dumps([m, ids, widths, 32, 16, 4]).encode()
    assert len(header) <= 128
    return header.ljust(128) + b"".join(v.detach().numpy().tobytes() for v in parts)


def load(b):
    m, ids, ws, _, _, r = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    shapes = [(32, 112), (112, 16)] + [(32, r), (r, 16)] * len(ids)
    if m == "private":
        shapes = [s for h in ws for s in [(32, h), (h, 16)]]
    parts = []
    for i, j in shapes:
        parts.append(a[: i * j].reshape(i, j))
        a = a[i * j :]
    assert not a.numel()
    return m, ids, parts


def forward(x, i, m, ids, p):
    j = 2 * i if m == "private" else 0
    y = child(x, p[j], p[j + 1], widths[i])
    if i in ids:
        k = 2 + 2 * ids.index(i)
        y = y + x @ p[k] @ p[k + 1]
    return y


def fit(a, b, x, y, steps, lr, hs):
    a, b = nn.Parameter(a.clone()), nn.Parameter(b.clone())
    opt = t.optim.Adam([a, b], lr=lr)
    for u, v in zip(x.reshape(steps, 64, 32), y.reshape(steps, 64, 16)):
        opt.zero_grad()
        loss = sum((child(u, a, b, h) - v).square().mean() for h in hs) / len(hs)
        loss.backward()
        opt.step()
    return a.detach(), b.detach()


def error(y, z):
    return float((y - z).square().sum() / z.square().sum())


def run(seed, kind):
    t.manual_seed(seed)

    def init():
        return t.randn(32, 112) / 32**0.5, t.randn(112, 16) / 112**0.5

    teacher = init()

    def sample(n):
        x = t.randn(n, 32)
        y = child(x, *teacher, 112)
        return x, y if kind == "aligned" else y.tanh()

    train = sample(160 * 64)
    x, y = sample(2048)
    cal, truth = sample(1024)
    start = time.perf_counter()
    a, b = fit(*init(), *train, 160, 0.01, widths)
    shared = time.perf_counter() - start
    start = time.perf_counter()
    factors = []
    gains = []
    for h in widths:
        mat = t.linalg.lstsq(x, y - child(x, a, b, h), driver="gels").solution
        u, s, v = t.linalg.svd(mat, full_matrices=False)
        l, r = u[:, :4] * s[:4], v[:4]
        factors.append((l, r))
        base = child(cal, a, b, h)
        gains.append(error(base, truth) - error(base + cal @ l @ r, truth))
    best = sorted(range(7), key=gains.__getitem__, reverse=True)[:2]
    selection = time.perf_counter() - start
    start = time.perf_counter()
    private = [z for h in widths for z in fit(a[:, :h], b[:h], x, y, 32, 0.003, [h])]
    tune = time.perf_counter() - start
    test, target = sample(1024)
    for m, ids in dict(
        plain=[], first=[0, 1], last=[5, 6], all=list(range(7)), private=[], mirror=best
    ).items():
        parts = (
            private if m == "private" else [a, b] + [z for j in ids for z in factors[j]]
        )
        payload = pack(m, ids, parts)
        state = load(payload)
        for i, h in enumerate(widths):
            out = forward(test, i, *state)
            assert t.equal(out, forward(test, i, m, ids, parts))
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                width=h,
                error=error(out, target),
                selected=i in ids,
                calibration_gain=gains[i],
                model=len(payload),
                sha=hashlib.sha256(payload).hexdigest(),
                updates=160 + 32 * (m == "private"),
                train_s=shared,
                selection_s=selection,
                private_tune_s=tune,
                eval_s=timed(lambda: forward(test, i, *state)),
                examples=1024,
                mac_per_example=48 * h + 192 * (i in ids),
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
