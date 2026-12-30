import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def nearest(c, v, signed):
    a = ((c - v) ** 2).mean(-1)
    if signed:
        b = ((c + v) ** 2).mean(-1)
        return np.minimum(a, b), np.where(a <= b, 1, -1)
    return a, np.ones_like(a)


def merge(c, ids, signed, events, t):
    while len(c) > 1:
        d, s = nearest(c[:, None], c[None], signed)
        d[np.tril_indices(len(c))] = np.inf
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= 0.06:
            break
        n = np.bincount(abs(ids))[1:]
        c[i] = (n[i] * c[i] + s[i, j] * n[j] * c[j]) / (n[i] + n[j])
        mask = abs(ids) == j + 1
        ids[mask] = np.sign(ids[mask]) * s[i, j] * (i + 1)
        ids -= np.sign(ids) * (abs(ids) > j + 1)
        c = np.delete(c, j, 0)
        events.append([t, "merge", int(i), int(j), int(s[i, j])])
    return c


def pack(m, w, c, ids):
    h = json.dumps([m, len(c), 16, len(ids)]).encode().ljust(128)
    return (
        h
        + w.astype("<f4").tobytes()
        + c.astype("<f4").tobytes()
        + (b"" if m == "explicit" else ids.astype("<i2").tobytes())
    )


def decode(b, x):
    m, n, l, k = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", 256, 128).reshape(l, l)
    c = np.frombuffer(b, "<f4", n * l, 1152).reshape(n, l)
    if m != "explicit":
        ids = np.frombuffer(b, "<i2", k, 1152 + c.nbytes)
        c = c[abs(ids) - 1] * np.sign(ids[:, None])
    return np.tanh(x @ w + c[:, None])


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(0, 0.25, (16, 16)).astype("f")
    x = g.normal(size=(64, 16)).astype("f")
    a = g.normal(size=(24, 16))
    z = a[np.concatenate([g.integers(n, size=64) for n in [6, 12, 18, 24]])] * g.choice(
        [-1, 1], (256, 1)
    ) + g.normal(0, 0.08 if kind == "aligned" else 0.4, (256, 16))
    obs = (z + g.normal(0, 0.1, z.shape)).astype("f")
    target = np.tanh(x @ w + z[:, None])
    for m in ["explicit", "unsigned", "fixed16", "mirror", "nomerge"]:
        c = np.empty((0, 16), "f")
        ids = np.zeros(256, "i2")
        events = []
        waves = []
        signed = m != "unsigned"
        start = time.perf_counter()
        for t, v in enumerate(obs, 1):
            d, s = nearest(c, v, signed)
            if (
                m == "explicit"
                or len(c) == 0
                or (d.min() > 0.045 and (m != "fixed16" or len(c) < 16))
            ):
                c = np.vstack([c, v])
                ids[t - 1] = len(c)
                events.append([t, "birth", len(c) - 1])
            else:
                i = d.argmin()
                ids[t - 1] = (i + 1) * s[i]
                c[i] += (s[i] * v - c[i]) / np.sum(abs(ids[:t]) == i + 1)
            if t % 64 == 0:
                if m not in ["nomerge", "explicit"]:
                    c = merge(c, ids[:t], signed, events, t)
                b = pack(m, w, c, ids[:t])
                err = ((decode(b, x) - target[:t]) ** 2).mean((1, 2))
                waves.append(
                    [
                        len(c),
                        len(b),
                        float(np.mean(err < 0.025)),
                        float(np.mean(err[:64] < 0.025)),
                    ]
                )
        elapsed = time.perf_counter() - start
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, x)
            ts.append(time.perf_counter() - t)
        Path(f"runs/events-{seed}-{kind}-{m}.json").write_text(
            json.dumps(dict(events=events, waves=waves))
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err.mean(),
            retained=np.mean(err < 0.025),
            atoms=len(c),
            births=sum(e[1] == "birth" for e in events),
            merges=sum(e[1] == "merge" for e in events),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            audit_s=elapsed,
            mac=64 * 256,
            activations=256 * 64 * 16,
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
