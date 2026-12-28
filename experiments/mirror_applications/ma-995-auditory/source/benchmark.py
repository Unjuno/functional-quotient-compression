from fetch import fetch
from data import load
import numpy as np, json, sys, time, csv, hashlib
from pathlib import Path
import direction as d

modes = [
    "mean",
    "four",
    "grid",
    "dense",
    "mirror",
    "rank32",
    "dense8",
    "mirror8",
    "rank328",
]


def pack(m, p, y, j):
    if m == "grid":
        return json.dumps([m, 32]).encode().ljust(32) + y.astype("<f4").tobytes()
    if not m.endswith("8"):
        return d.code(m, p, y, j)
    b = d.code(m[:-1], p, y, j)
    v = np.frombuffer(b[32:], "<f4")
    s = np.float32(max(abs(v).max() / 127, 1e-9))
    return (
        json.dumps([m, 32]).encode().ljust(32)
        + s.tobytes()
        + np.rint(v / s).astype("i1").tobytes()
    )


def predict(p, b):
    m, k = json.loads(b[:32])
    if m == "grid":
        j = d.anchors(p[0], 32)
        return np.frombuffer(b[32:], "<f4").reshape(32, -1)[
            (p[0] @ p[0][j].T).argmax(1)
        ]
    if m.endswith("8"):
        w = np.frombuffer(b[36:], "i1") * np.frombuffer(b[32:36], "<f4")
        b = json.dumps([m[:-1], k]).encode().ljust(32) + w.tobytes()
    return d.predict(p, b)


def angle(a, y, x):
    a = a.astype(float)
    y = y.astype(float)
    j = ((a * a).sum(1) - 2 * y @ a.T).argmin(1)
    return float(np.rad2deg(np.arccos((x * x[j]).sum(1).clip(-1, 1))).mean())


def frontier(rows):
    v = np.array(
        [
            [
                np.mean([r[h] for r in rows if r["mode"] == m])
                for h in ["lsd", "degrees", "total100", "us"]
            ]
            for m in modes
        ]
    )
    return [
        m for m, a in zip(modes, v) if not np.any(np.all(v <= a, 1) & np.any(v < a, 1))
    ]


def run(stage):
    ids = list(range(1, 31)) + list(
        range(31, 37) if stage == "development" else range(61, 67)
    )
    prov = [fetch(i) for i in ids]
    data = [load(i) for i in ids]
    x = data[0][1]
    assert all(np.allclose(x, y[1]) for y in data)
    bank = np.stack([y[0].reshape(793, 210) for y in data[:30]])
    start = time.perf_counter()
    r = (bank - bank.mean(0)).reshape(-1, 210).astype(float)
    basis = np.linalg.eigh(r.T @ r)[1].T[::-1]
    fit = time.perf_counter() - start
    j = d.anchors(x, 32)
    held = np.delete(np.arange(793), j)
    rows = []
    for m in modes:
        base = m.removesuffix("8")
        if m == "grid":
            s = json.dumps([m, [x.shape]]).encode().ljust(128) + x.tobytes()
        else:
            s = d.shared(base, x, bank, basis)
        _, p = d.unpack(s)
        sha = hashlib.sha256(s).hexdigest()
        for i, (y, _) in zip(ids[30:], data[30:]):
            y = y.reshape(793, 210)
            start = time.perf_counter()
            b = pack(m, p, y[j], j)
            enc = time.perf_counter() - start
            z = predict(p, b)
            assert np.array_equal(z, predict(p, bytes(bytearray(b))))
            start = time.perf_counter()
            for _ in range(8):
                predict(p, b)
            us = (time.perf_counter() - start) * 125000
            e = (z - y)[held].reshape(-1, 2, 105)
            rows.append(
                dict(
                    listener=i,
                    mode=m,
                    shared_bytes=len(s),
                    private_bytes=len(b),
                    total100=len(s) + 100 * len(b),
                    lsd=float(np.sqrt((e * e).mean(-1)).mean()),
                    degrees=angle(z[held], y[held], x[held]),
                    us=us,
                    encode_s=enc,
                    pca_s=fit if base in d.ranks else 0,
                    updates=0,
                    test=len(held),
                    shared_sha=sha,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    front = frontier(rows)
    print(front)
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(rows=rows, provenance=prov, frontier=front), indent=2)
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
                        for h in ["private_bytes", "total100", "lsd", "degrees", "us"]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(4)
            .tolist(),
        )


if __name__ == "__main__":
    run(sys.argv[1])
