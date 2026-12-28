from fetch import get, subjects, loadmat
import numpy as np, json, sys, time, csv, hashlib
from pathlib import Path

modes = ["mean", "nearest", "float", "half", "int8", "mirror", "oracle"]


def field(i):
    a = loadmat(get(i))
    h = np.stack([a["hrir_l"], a["hrir_r"]], 2)
    return (
        (20 * np.log10(np.maximum(abs(np.fft.rfft(h, 256)[..., 2:101:2]), 1e-7)))
        .flatten()
        .astype("<f4")
    )


def directions():
    az = np.deg2rad([-80, -65, -55, *range(-45, 46, 5), 55, 65, 80])
    el = np.deg2rad(-45 + np.arange(50) * 5.625)
    a, e = np.meshgrid(az, el, indexing="ij")
    return np.stack(
        [np.sin(a), np.cos(a) * np.cos(e), np.cos(a) * np.sin(e)], -1
    ).reshape(-1, 3)


def angle(p, y):
    a = p.reshape(1250, 100).astype(float)
    q = y.reshape(1250, 100)[::25].astype(float)
    j = ((a * a).sum(1) - 2 * q @ a.T).argmin(1)
    d = directions()
    return float(np.rad2deg(np.arccos((d[::25] * d[j]).sum(1).clip(-1, 1))).mean())


def fit(x, y):
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-8)
    z = (x - mu) / sd
    a = y.mean(0)
    b = (y - a).astype(float)
    e, u = np.linalg.eigh(b @ b.T)
    v = u[:, -8:].T @ b / np.sqrt(e[-8:, None])
    c = b @ v.T
    w = np.linalg.solve(z.T @ z + 33 * np.eye(33), z.T @ c)
    return [a, v, mu, sd, w, abs(c).max(0) / 127, z, y]


def shared(m, params):
    a, v, mu, sd, w, s, z, y = params
    p = {"mean": [a], "nearest": [mu, sd, z, y], "oracle": [a, v]}.get(
        m, [a, v, mu, sd, w] + ([s] if m in ("int8", "mirror") else [])
    )
    return json.dumps([m, [list(i.shape) for i in p]]).encode().ljust(128) + b"".join(
        i.astype("<f4").tobytes() for i in p
    )


def unpack(b):
    m, sh = json.loads(b[:128])
    i = 128
    arr = []
    for d in sh:
        x = np.frombuffer(b, "<f4", int(np.prod(d)), i).reshape(d)
        arr.append(x)
        i += x.nbytes
    assert i == len(b)
    return m, arr


def code(m, p, x, y):
    h = m.encode().ljust(16)
    if m == "mean":
        return h
    if m == "nearest":
        mu, sd, z, _ = p
        return h + bytes([int((((x - mu) / sd - z) ** 2).sum(1).argmin())])
    if m == "oracle":
        c = (y - p[0]) @ p[1].T
    else:
        c = ((x - p[2]) / p[3]) @ p[4]
    if m in ("int8", "mirror"):
        return h + np.rint(c / p[5]).clip(-127, 127).astype("i1").tobytes()
    return h + c.astype("<f2" if m == "half" else "<f4").tobytes()


def predict(b, p):
    m = b[:16].decode().strip()
    if m == "mean":
        return p[0]
    if m == "nearest":
        return p[3][b[16]]
    if m in ("int8", "mirror"):
        c = np.frombuffer(b[16:], "i1") * p[5]
    else:
        c = np.frombuffer(b[16:], "<f2" if m == "half" else "<f4").astype("f")
    return p[0] + c @ p[1]


def run(stage):
    ids, x = subjects()
    idx = range(24, 29) if stage == "development" else range(29, 35)
    train = np.stack([field(i) for i in ids[:24]])
    start = time.perf_counter()
    params = fit(x[:24], train)
    fit_s = time.perf_counter() - start
    rows = []
    for m in modes:
        b = shared(m, params)
        _, p = unpack(b)
        sha = hashlib.sha256(b).hexdigest()
        for j in idx:
            y = field(ids[j])
            start = time.perf_counter()
            c = code(m, p, x[j], y)
            enc = time.perf_counter() - start
            a = predict(c, p)
            assert np.array_equal(a, predict(bytes(bytearray(c)), p))
            start = time.perf_counter()
            for _ in range(20):
                predict(c, p)
            us = (time.perf_counter() - start) * 50000
            rows.append(
                dict(
                    listener=ids[j],
                    mode=m,
                    shared_bytes=len(b),
                    private_bytes=len(c),
                    total_bytes=len(b) + len(c),
                    lsd=float(np.sqrt(((a - y) ** 2).reshape(-1, 50).mean(1)).mean()),
                    degrees=angle(a, y),
                    train=24,
                    directions=1250,
                    updates=0,
                    fit_s=fit_s,
                    encode_s=enc,
                    us=us,
                    decode_mac=0 if m in ("mean", "nearest") else 1000000,
                    shared_sha=sha,
                    sha256=hashlib.sha256(c).hexdigest(),
                )
            )
    prov = {
        i: hashlib.sha256(get(i).read_bytes()).hexdigest()
        for i in [0] + ids[:24] + [ids[j] for j in idx]
    }
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(rows=rows, provenance=prov), indent=2)
    )
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            np.mean(
                [
                    [
                        v[h]
                        for h in [
                            "shared_bytes",
                            "private_bytes",
                            "lsd",
                            "degrees",
                            "us",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
