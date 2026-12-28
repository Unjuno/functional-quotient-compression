from netCDF4 import Dataset
import numpy as np, time, json, csv, hashlib, sys
from pathlib import Path
from fetch import root, fetch

support = np.array([0, 4, 8, 203, 612])
held = np.delete(np.arange(793), support)
modes = ["nearest", "dense", "scalar", "four", "sparse", "mirror", "kernel"]


def load(i):
    with Dataset(root / f"{i}.sofa") as f:
        ir = np.asarray(f["Data.IR"][:])
        pos = np.asarray(f["SourcePosition"][:])
        assert ir.shape == (793, 2, 256) and float(f["Data.SamplingRate"][0]) == 48000
    az, el = np.deg2rad(pos[:, :2]).T
    xyz = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], 1)
    return (
        20 * np.log10(np.maximum(1e-7, abs(np.fft.rfft(ir, axis=-1)[..., 2:107])))
    ).astype("<f4"), xyz.astype("<f4")


def kernel(x, y):
    return np.exp(x @ y.T - 1)


def pack(m, bank, loc, y):
    j = np.argsort(((bank[:, support] - y) ** 2).mean((1, 2, 3)))
    h = json.dumps([m, 5, 16, 1, 0.1]).encode().ljust(32)
    if m == "four":
        return h + j[:4].astype("u1").tobytes()
    h += bytes([int(j[0])])
    if m == "nearest":
        return h
    d = y - bank[j[0], support]
    a = d.mean(0)
    if m == "scalar":
        a = a.mean(1)
    if m == "kernel":
        a = np.linalg.solve(
            kernel(loc[support], loc[support]) + 0.1 * np.eye(5), d.reshape(5, -1)
        )
    if m in ("mirror", "sparse"):
        w = abs(a.flatten())
        ix = (
            np.argsort(-w)[:16]
            if m == "mirror"
            else np.array(sorted(range(len(w)), key=lambda i: -w[i])[:16])
        )
        ix = np.sort(ix)
        h += ix.astype("u1").tobytes()
        a = a.flatten()[ix]
    return h + a.astype("<f4").tobytes()


def predict(b, bank, loc):
    m = json.loads(b[:32])[0]
    if m == "four":
        return bank[list(b[32:])].mean(0)
    p = bank[b[32]]
    if m == "nearest":
        return p
    if m in ("mirror", "sparse"):
        a = np.zeros(210, "f")
        a[list(b[33:49])] = np.frombuffer(b[49:], "<f4")
        return p + a.reshape(2, 105)
    a = np.frombuffer(b[33:], "<f4")
    if m == "kernel":
        return p + (kernel(loc, loc[support]) @ a.reshape(5, -1)).reshape(p.shape)
    return p + a.reshape(2, -1)


def run(stage):
    ids = list(range(1, 31)) + list(
        range(31, 37) if stage == "development" else range(43, 49)
    )
    provenance = [fetch(i) for i in ids]
    data = [load(i) for i in ids]
    loc = data[0][1]
    assert all(np.allclose(x[1], loc) for x in data)
    shared = (
        json.dumps([30, 793, 2, 105, support.tolist(), 48000, 256, 2, 106])
        .encode()
        .ljust(128)
        + loc.tobytes()
        + np.stack([x[0] for x in data[:30]]).tobytes()
    )
    loc = np.frombuffer(shared[128 : 128 + loc.nbytes], "<f4").reshape(793, 3)
    bank = np.frombuffer(shared, "<f4", offset=128 + loc.nbytes).reshape(
        30, 793, 2, 105
    )
    rows = []
    for i, (y, _) in zip(ids[30:], data[30:]):
        for m in modes:
            start = time.perf_counter()
            b = pack(m, bank, loc, y[support])
            fit = time.perf_counter() - start
            p = predict(b, bank, loc)
            assert np.array_equal(p, predict(bytes(bytearray(b)), bank, loc))
            if m == "mirror":
                assert np.array_equal(
                    p, predict(pack("sparse", bank, loc, y[support]), bank, loc)
                )
            start = time.perf_counter()
            for _ in range(30):
                predict(b, bank, loc)
            us = (time.perf_counter() - start) * 1e6 / 30
            d = p[held] - y[held]
            rows.append(
                dict(
                    listener=i,
                    mode=m,
                    shared_bytes=len(shared),
                    private_bytes=len(b),
                    total_bytes=len(b) + len(shared),
                    lsd=float(np.sqrt((d**2).mean(-1)).mean()),
                    ild=float(np.sqrt(((d[:, 0] - d[:, 1]) ** 2).mean())),
                    calibration=5,
                    test=len(held),
                    updates=0,
                    retrieval_values=31500,
                    fit_s=fit,
                    us_per_field=us,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(
            dict(
                rows=rows,
                provenance=provenance,
                shared_sha256=hashlib.sha256(shared).hexdigest(),
            ),
            indent=2,
        )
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
                            "ild",
                            "us_per_field",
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
