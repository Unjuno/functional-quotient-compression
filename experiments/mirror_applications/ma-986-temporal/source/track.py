import torch as t, numpy as np, sys, json, csv, time, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["absolute", "last", "linear", "neural", "mirror"]


def wrap(x):
    return (x + 32) % 64 - 32


def tracks(seed, c):
    r = np.random.default_rng(seed)
    shape = (192, 256)
    reset = r.random(shape) < 0.025
    reset[:, 0] = True
    a = r.uniform(0, 64, shape)
    v = r.normal(0, 1.2, shape)
    rho = np.exp(-1 / c)
    for i in range(1, 256):
        j = ~reset[:, i]
        v[j, i] = rho * v[j, i - 1] + np.sqrt(1 - rho**2) * v[j, i]
        a[j, i] = (a[j, i - 1] + v[j, i]) % 64
    return a, (a + r.normal(0, 0.3, shape)) % 64, reset


def history(x, r):
    h = np.zeros((*x.shape, 4), "f")
    for i in range(1, x.shape[1]):
        h[:, i, :3] = h[:, i - 1, 1:]
        h[:, i, 3] = wrap(x[:, i] - x[:, i - 1])
        h[r[:, i], i] = 0
    return h


def fit(x, y, seed):
    t.manual_seed(seed)
    net = t.nn.Sequential(t.nn.Linear(4, 16), t.nn.Tanh(), t.nn.Linear(16, 1))
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    a = t.tensor(x)
    b = t.tensor(y, dtype=t.float32)
    for _ in range(150):
        j = t.randint(len(x), (512,))
        loss = (net(a[j]).flatten() - b[j]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.concatenate([p.detach().numpy().flatten() for p in net.parameters()])


def pack(m, d, p):
    return (
        json.dumps([m, d, 64, 8, 128]).encode().ljust(128)
        + bytes(22 + 2 * d)
        + p.astype("<f4").tobytes()
    )


def decode(b):
    m, d, *_ = json.loads(b[:128])
    return m, np.frombuffer(b[150 + 2 * d :], "<f4")


def send(m, p, h, x):
    if m in ("mirror", "neural"):
        x = x + np.tanh(h @ p[:64].reshape(16, 4).T + p[64:80]) @ p[80:96] + p[96]
    if m == "linear":
        x = x + h @ p
    j = np.rint(x).astype(int) % 64
    if m in ("absolute", "neural"):
        return j, np.full_like(j, 6)
    diff = wrap(np.diff(j, axis=1, prepend=0))
    small = abs(diff) <= 3
    msg = np.where(small, diff + 3, 7 + 8 * j)
    out = np.zeros_like(j)
    for i in range(j.shape[1]):
        q = msg[:, i]
        out[:, i] = np.where(q % 8 == 7, q // 8, (out[:, i - 1] + q - 3) % 64)
    assert np.array_equal(out, j)
    return out, np.where(small, 3, 9)


def run(stage):
    rows = []
    for seed in [986] if stage == "development" else [98601, 98602, 98603]:
        for c in [16, 2]:
            a, x, r = tracks(seed, c)
            h = history(x, r)
            for d in [2, 5]:
                u = h[:128, :-d].reshape(-1, 4)
                y = wrap(a[:128, d:] - x[:128, :-d]).flatten()
                start = time.perf_counter()
                net = fit(u, y, seed)
                nt = time.perf_counter() - start
                start = time.perf_counter()
                lin = np.linalg.lstsq(u, y, rcond=None)[0]
                lt = time.perf_counter() - start
                for m in modes:
                    nn = m in ("mirror", "neural")
                    p = net if nn else lin if m == "linear" else np.array([])
                    b = pack(m, d, p)
                    args = decode(b)
                    assert np.array_equal(args[1], p.astype("f"))
                    start = time.perf_counter()
                    for _ in range(5):
                        j, bits = send(*args, h[128:], x[128:])
                    us = (time.perf_counter() - start) * 1e6 / 81920
                    q = wrap(a[128:, d:] - j[:, :-d]) / 64
                    g = (np.sinc(8 * q) / np.sinc(q)) ** 2
                    rate = np.log2(1 + 10 * g)
                    i, k = np.where(r[128:, d:-9])
                    ok = g[i[:, None], k[:, None] + np.arange(10)] >= 0.5
                    lag = np.where(ok.any(1), ok.argmax(1), 10)
                    rows.append(
                        dict(
                            seed=seed,
                            coherence=c,
                            delay=d,
                            mode=m,
                            bytes=len(b),
                            feedback=float(bits[:, :-d].mean()),
                            net=float((rate * (1 - bits[:, :-d] / 128)).mean()),
                            gross=float(rate.mean()),
                            lag=float(lag.mean()),
                            miss=float((lag == 10).mean()),
                            handovers=len(i),
                            train=len(y) if len(p) else 0,
                            test=g.size,
                            updates=150 if nn else 0,
                            mac=80 if nn else len(p),
                            fit_s=nt if nn else lt if len(p) else 0,
                            us=us,
                            sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [v[h] for h in ["bytes", "feedback", "net", "lag", "us"]]
                        for v in rows
                        if v["mode"] == m and v["coherence"] == c and v["delay"] == d
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for c, d in [(16, 2), (16, 5), (2, 2)]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
