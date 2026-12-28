import numpy as np, json, sys, csv, hashlib, time
from pathlib import Path
from mesh import mesh, tau

modes = ["full", "aware", "delta", "mirror"]


def pack(m, q, s):
    j = np.where((q != q[0]).any(0))[0].astype("u1")
    b = (
        json.dumps([m, 32, 64, 12, len(j)]).encode().ljust(96)
        + s.astype("u1").tobytes()
    )
    if m in ("full", "aware"):
        return b + q.tobytes()
    if m == "delta":
        return b + q[0].tobytes() + np.tile(j, 32).tobytes() + q[:, j].tobytes()
    return b + np.delete(q[0], j).tobytes() + j.tobytes() + q[:, j].tobytes()


def decode(b):
    m, n, d, _, k = json.loads(b[:96])
    s = np.frombuffer(b[96:128], "u1")

    def words(x):
        return np.frombuffer(x, "<u2")

    if m in ("full", "aware"):
        q = words(b[128:]).reshape(n, d)
    elif m == "delta":
        q = np.tile(words(b[128:256]), (n, 1))
        j = np.frombuffer(b[256 : 256 + n * k], "u1").reshape(n, k)
        q[np.arange(n)[:, None], j] = words(b[256 + n * k :]).reshape(n, k)
    else:
        q = np.empty((n, d), "<u2")
        i = 128 + 2 * (d - k)
        j = np.frombuffer(b[i : i + k], "u1")
        q[:, np.delete(np.arange(d), j)] = words(b[128:i])
        q[:, j] = words(b[i + k :]).reshape(n, k)
    return q[s]


def cost(w, d, u):
    sw = w * 1e-8 + u * 1e-6
    t = sw + d * 1e-8
    return dict(
        throughput=d / t,
        j_per_vector=(0.01 * t + 50e-12 * w) / d + 56e-12,
        dwell90=int(np.ceil(round(9 * sw / 1e-8, 8))),
    )


def main(stage):
    rows = []
    for seed in [977] if stage == "development" else [97701, 97702, 97703]:
        rng = np.random.default_rng(seed)
        for k in [8, 32]:
            p = np.tile(rng.uniform(0, tau, 64), (32, 1))
            p[:, rng.choice(64, k, replace=False)] = rng.uniform(0, tau, (32, k))
            q = (np.rint(p / tau * 4096) % 4096).astype("<u2")
            s = rng.permutation(32)
            ref = mesh(p[s])
            for m in modes:
                b = pack(m, q, s)
                a = decode(b)
                assert np.array_equal(a, q[s])
                err = float(
                    np.linalg.norm(mesh(a * tau / 4096) - ref) / np.linalg.norm(ref)
                )

                def writes(x):
                    return (
                        64
                        if m == "full"
                        else float((np.roll(x, 1, 0) != x).sum(1).mean())
                    )

                w = writes(a)
                start = time.perf_counter()
                for _ in range(500):
                    writes(decode(b))
                us = (time.perf_counter() - start) * 1e6 / 16000
                for u in [1, 100]:
                    for d in [1, 64, 1024, 65536]:
                        rows.append(
                            dict(
                                seed=seed,
                                k=k,
                                mode=m,
                                bytes=len(b),
                                writes=w,
                                settle_us=u,
                                dwell=d,
                                error=err,
                                host_us=us,
                                updates=0,
                                switches=32,
                                sha256=hashlib.sha256(b).hexdigest(),
                                **cost(w, d, u),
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
            np.mean(
                [
                    [
                        v[h]
                        for h in [
                            "bytes",
                            "writes",
                            "error",
                            "host_us",
                            "throughput",
                            "j_per_vector",
                            "dwell90",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                    and v["dwell"] == 64
                    and v["k"] == 8
                    and v["settle_us"] == 1
                ],
                0,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
