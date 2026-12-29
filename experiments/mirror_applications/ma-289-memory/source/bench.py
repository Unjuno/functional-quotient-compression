import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def codes(seed):
    g = np.random.default_rng(seed)
    a = g.uniform(-np.pi, np.pi, (4, 16)).astype("f")
    return np.cos(a), np.sin(a), g.choice([-1, 1], (4, 32)).astype("f")


def view(k, m, j, write, code):
    c, s, sign = code
    if m == "block":
        return np.roll(k, 8 * j, -1)
    if m == "sign":
        return k * sign[j]
    if m == "mirror" or m == ("write" if write else "read"):
        u, v = k[..., ::2], k[..., 1::2]
        return np.stack([u * c[j] - v * s[j], u * s[j] + v * c[j]], -1).reshape(k.shape)
    return k


def read(w, k, m, code):
    return np.stack(
        [view(k, m, j, False, code) @ w[:, j % w.shape[1]] for j in range(4)], 1
    )


def episode(k, v, new, m, code):
    w = np.zeros((len(k), 4 if m == "private" else 1, 32, 8), "f")
    for values in [v, new]:
        for j in range(4):
            bank = w[:, j % w.shape[1]]
            keys = view(k[:, : values.shape[2]], m, j, True, code)
            for i in range(keys.shape[1]):
                q = keys[:, i, :, None]
                bank += q * (values[:, j, i, None, :] - q.transpose(0, 2, 1) @ bank)
    return w, read(w, k, m, code)


def dump(w, m, seed):
    return json.dumps([m, seed, w.shape, 1.0]).encode().ljust(128) + w.tobytes()


def replay(b, k):
    m, seed, shape, _ = json.loads(b[:128])
    return read(np.frombuffer(b, "<f4", offset=128).reshape(shape), k, m, codes(seed))


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 4, 32)).astype("f")
    if kind == "aligned":
        k[..., 8:] = 0
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = g.normal(size=(128, 4, 4, 8)).astype("f")
    new = g.normal(size=(128, 4, 2, 8)).astype("f")
    target = v.copy()
    target[:, :, :2] = new
    for m in ["shared", "private", "read", "write", "sign", "block", "mirror"]:
        code = codes(seed + 10000)
        w, out = episode(k, v, new, m, code)
        b = dump(w, m, seed + 10000)
        np.testing.assert_equal(out, replay(b, k))
        times = []
        for _ in range(14):
            start = time.perf_counter()
            episode(k, v, new, m, code)
            times.append(time.perf_counter() - start)

        def err(i):
            y = target[:, :, i]
            return float(((out[:, :, i] - y) ** 2).sum() / (y * y).sum())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=err(slice(None)),
            changed=err(slice(2)),
            untouched=err(slice(2, None)),
            model=len(b),
            per_episode=len(dump(w[:1], m, seed + 10000)),
            cache=sum(a.nbytes for a in code),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            writes=24,
            queries=16,
            eval_s=statistics.median(times[3:]),
            episodes=128,
            mac_per_episode=(24 * 2 + 16) * 32 * 8,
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
