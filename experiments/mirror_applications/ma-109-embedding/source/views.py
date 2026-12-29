import numpy as np, json, csv, time, hashlib, sys
from pathlib import Path
from scipy.special import log_softmax

p = json.loads(Path("PROTOCOL.json").read_text())
modes = ["tied", "input", "fold", "untied", "rotated", "mirror"]


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(4, -1, 16)


def predict(m, e, w, *args):
    if m == "untied":
        return e @ w @ args[0] / 4
    x = np.broadcast_to(e, (4, 128, 16))
    if m in ("tied", "fold"):
        return x @ w @ e.T / 4
    u = rotate(x, args[0])
    if m == "rotated":
        return u @ w @ u.transpose(0, 2, 1) / 4
    h = u @ w
    if m == "mirror":
        h = rotate(h, -args[0])
    return h @ e.T / 4


def pack(m, *a):
    return json.dumps([m, [x.shape for x in a]]).encode().ljust(128) + b"".join(
        x.astype("<f4").tobytes() for x in a
    )


def unpack(b):
    m, d = json.loads(b[:128])
    i = 128
    out = [m]
    for sh in d:
        x = np.frombuffer(b, "<f4", np.prod(sh), i).reshape(sh)
        i += x.nbytes
        out.append(x)
    assert i == len(b)
    return out


def world(seed, kind):
    g = np.random.default_rng(seed)
    e = g.normal(size=(128, 16)).astype("f")
    x = np.broadcast_to(e, (4, 128, 16))
    w = (
        g.normal(0, 0.25, (16, 16)).astype("f")
        if kind == "random"
        else np.eye(16, dtype="f")
    )
    a = g.uniform(-1, 1, (4, 1, 8)).astype("f")
    r = rotate(np.eye(16, dtype="f"), a)
    target = log_softmax(
        ((x @ r) @ w @ r.transpose(0, 2, 1) @ e.T / 4).astype(float), -1
    )
    pr = np.exp(target)
    for m in modes:
        start = time.perf_counter()
        if m == "fold":
            params = [e, r @ w @ r.transpose(0, 2, 1)]
        elif m == "untied":
            params = [x @ r, w, (x @ r).transpose(0, 2, 1).copy()]
        elif m == "tied":
            params = [e, w]
        else:
            params = [e, w, a]
        blob = pack(m, *params)
        args = unpack(blob)
        prep = time.perf_counter() - start
        out = predict(*args)
        np.testing.assert_array_equal(out, predict(m, *params))
        if m == "rotated":
            control = out
        diff = float(abs(out - control).max()) if m == "mirror" else 0
        start = time.perf_counter()
        for _ in range(40):
            predict(*args)
        wall = (time.perf_counter() - start) / 40
        log = log_softmax(out.astype(float), -1)
        kl = (pr * (target - log)).sum(-1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=-(pr * log).sum(-1).mean(),
            excess=kl.mean(),
            max_abs_vs_rotated=diff,
            model=len(blob),
            fit_s=prep,
            eval_s=wall,
            macs=2304 + dict(rotated=32, input=32, mirror=64).get(m, 0),
            updates=0,
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ("random", "identity")
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["kind"], r["mode"], r["excess"], r["model"])
