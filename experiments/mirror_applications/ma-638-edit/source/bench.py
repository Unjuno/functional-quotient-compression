import time, statistics, json, sys, csv, hashlib, io
from pathlib import Path
import numpy as np


def queries(keys, rng):
    pos = []
    posid = []
    neg = []
    for i, k in enumerate(keys):
        for _ in range(4):
            pos.append(k + rng.normal(0, 0.01, len(k)))
            posid.append(i)
    while len(neg) < 4 * len(keys):
        x = rng.uniform(-2, 2, keys.shape[1])
        if np.min(np.linalg.norm(keys - x, axis=1)) > 0.2:
            neg.append(x)
    return np.array(pos), np.array(posid), np.array(neg)


def world(seed):
    rng = np.random.default_rng(seed)
    n = 128
    kd = 8
    vd = 16
    latentdim = 4
    Q, _ = np.linalg.qr(rng.normal(size=(vd, latentdim)))
    cal = rng.normal(size=(16, latentdim)) @ Q.T
    _, _, vh = np.linalg.svd(cal, full_matrices=False)
    basis = vh[:4].T
    keys = rng.normal(size=(n, kd))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    codes = rng.normal(size=(n, latentdim))
    values = codes @ Q.T
    base = rng.normal(0, 0.1, (vd, kd)).astype(np.float32)
    rows = []
    return keys, values, base, basis, Q


def phi(k):
    return k[:, ::2] * k[:, 1::2]


def pack(p):
    f = io.BytesIO()
    np.savez_compressed(f, **p)
    return f.getvalue()


def decode(p, idx, active):
    m = p["schema"].tobytes().decode()
    j = idx[active]
    out = np.zeros((len(idx), 16))
    if m in ("explicit", "half"):
        v = p["values"][j]
    elif m == "pca":
        v = p["value_codes"][j] @ p["value_basis"].T
    else:
        k = p["keys"][j]
        v = (k if m == "linear" else phi(k)) @ p["relation"]
        if "exceptions" in p:
            loc = np.searchsorted(p["exceptions"], j)
            use = np.where(loc < len(p["exceptions"]))[0]
            use = use[p["exceptions"][loc[use]] == j[use]]
            v[use] = p["private"][loc[use]]
    out[active] = v
    return out


def lookup(p, x):
    d = np.linalg.norm(x[:, None, :] - p["keys"][None, :, :], axis=2)
    j = d.argmin(1)
    return j, d[np.arange(len(j)), j] <= p["radii"][j]


def timed(f):
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


def run(seed, kind):
    keys, values, base, basis, Q = world(seed)
    if kind == "aligned":
        val = 8 * phi(keys) @ Q.T
        val[31::16] = values[31::16]
        values = val
    for n in [16, 32, 64, 128]:
        k, v = keys[:n], values[:n]
        pos, ids, neg = queries(k, np.random.default_rng(seed + n * 17))
        x = np.concatenate([pos, neg])
        for m in ["explicit", "pca", "half", "linear", "mirror", "pure"]:
            p = dict(
                base=base,
                keys=k.astype("f"),
                radii=np.full(n, 0.08, dtype="f"),
                edit_ids=np.arange(n, dtype="u1"),
                age=np.arange(n, dtype="u2"),
                schema=np.frombuffer(m.encode(), dtype="u1"),
            )
            if m in ("explicit", "half"):
                p["values"] = v.astype("f" if m == "explicit" else "f2")
            elif m == "pca":
                p.update(
                    value_codes=(v @ basis).astype("f"), value_basis=basis.astype("f")
                )
            else:
                z = k if m == "linear" else phi(k)
                t = np.linalg.lstsq(z[:16], v[:16], rcond=None)[0]
                p["relation"] = t.astype("f")
                ix = np.where(np.linalg.norm(z @ t - v, axis=1) > 0.001)[0]
                if m != "pure" and len(ix):
                    p.update(exceptions=ix.astype("u1"), private=v[ix].astype("f"))
            raw = pack(p)
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                p = dict(f)
            j, active = lookup(p, x)
            out = decode(p, j, active)
            l = len(ids)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                snapshot=n,
                error=float(np.linalg.norm(out[:l] - v[ids]) / np.linalg.norm(v[ids])),
                hit=float(active[:l].mean()),
                wrong=int((active[:l] & (j[:l] != ids)).sum()),
                false=float(active[l:].mean()),
                model=len(raw),
                private=len(p.get("exceptions", [])),
                sha=hashlib.sha256(raw).hexdigest(),
                eval_s=timed(lambda: decode(p, j, active)),
                joint_s=timed(lambda: decode(p, *lookup(p, x))),
                ops=len(x) * n * 8
                + int(active.sum())
                * dict(explicit=16, half=16, pca=64, linear=128, mirror=68, pure=68)[m],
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
