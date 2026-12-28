import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path
from mesh import mesh, tau

modes = dict(
    full=(0, 0),
    common8=(8, 0),
    common12=(12, 0),
    one=(8, 1),
    two=(8, 2),
    four=(8, 4),
    eight=(8, 8),
    local=(0, 12),
)


def pack(m, p):
    k, r = modes[m]
    h = json.dumps([m, 8, 32, 64, 12, k, r]).encode().ljust(96)
    q = (np.rint(p / tau * 4096) % 4096).astype("<u2")
    if m == "full":
        return h + q.tobytes()
    a = np.array([np.bincount(v).argmax() for v in q.T], dtype="<u2")
    j = np.argsort(-(q != a).sum(0))[:k]
    d = abs(np.angle(np.exp(1j * (p - a * tau / 4096))))
    d[:, j] = -1
    i = np.argsort(-d, axis=1)[:, :r]
    return (
        h
        + a.tobytes()
        + j.astype("u1").tobytes()
        + q[:, j].tobytes()
        + i.astype("u1").tobytes()
        + np.take_along_axis(q, i, 1).tobytes()
    )


def decode(b):
    m, _, _, _, _, k, r = json.loads(b[:96])
    if m == "full":
        return np.frombuffer(b[96:], "<u2").reshape(32, 64) * tau / 4096
    a = np.tile(np.frombuffer(b[96:224], "<u2"), (32, 1))
    j = np.frombuffer(b[224 : 224 + k], "u1")
    n = 224 + k + 64 * k
    a[:, j] = np.frombuffer(b[224 + k : n], "<u2").reshape(32, k)
    i = np.frombuffer(b[n : n + 32 * r], "u1").reshape(32, r)
    a[np.arange(32)[:, None], i] = np.frombuffer(b[n + 32 * r :], "<u2").reshape(32, r)
    return a * tau / 4096


def run(stage):
    rows = []
    for seed in [976] if stage == "development" else [97601, 97602, 97603]:
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(32, 8, 8)) + 1j * rng.normal(size=(32, 8, 8))
        g /= 4
        bound = np.linalg.norm(np.linalg.svd(g, compute_uv=False) - 1) / np.linalg.norm(
            g
        )
        for pool in [12, 56, 0]:
            p = rng.random((32, 64)) * tau
            if pool:
                mask = np.zeros_like(p, bool)
                mask[:, :8] = True
                mask[
                    np.arange(32)[:, None], 8 + rng.random((32, pool)).argsort(1)[:, :4]
                ] = True
                p = np.where(mask, p, rng.random((1, 64)) * tau)
            target = mesh(p)
            for m, (k, r) in modes.items():
                start = time.perf_counter()
                b = pack(m, p)
                fit = time.perf_counter() - start
                q = decode(b)
                assert np.array_equal(q, decode(bytes(bytearray(b))))
                union = int(np.any(q != q[:1], axis=0).sum())
                z = mesh(q)
                h = mesh(q, 0.1)
                start = time.perf_counter()
                for _ in range(10):
                    mesh(decode(b))
                us = (time.perf_counter() - start) * 1e6 / 320

                def err(v):
                    return float(np.linalg.norm(v - target) / np.linalg.norm(target))

                rows.append(
                    dict(
                        seed=seed,
                        pool=pool,
                        mode=m,
                        bytes=len(b),
                        union=union,
                        extra=max(0, union - k),
                        fraction=union / 64,
                        changed=float((np.diff(q, axis=0) != 0).sum(1).mean()),
                        error=err(z),
                        stress=err(h),
                        loss_db=float(
                            -20 * np.log10(np.linalg.norm(h) / np.linalg.norm(z))
                        ),
                        gaussian_bound=float(bound),
                        compile_s=fit,
                        us=us,
                        maps=32,
                        mzi=28,
                        updates=0,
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
                        [v[h] for h in ["bytes", "union", "error", "stress", "us"]]
                        for v in rows
                        if v["pool"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for k in [12, 56, 0]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
