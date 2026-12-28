import numpy as np
import io, json, sys, csv, hashlib
from pathlib import Path
from time import perf_counter as clock


def generate(seed):
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    group = rng.permutation(np.repeat(np.arange(16, dtype=np.uint8), 64))
    u, v = np.linalg.qr(normal(2, 16, 64, 8))[0]
    bank = dict(
        base=normal(64, 64),
        left=u[group] @ normal(1024, 8, 2),
        right=normal(1024, 2, 8) @ v[group].transpose(0, 2, 1),
    )
    traces = {}
    for name, power in [("uniform", 0.0), ("zipf", 1.2)]:
        p = np.arange(1, 1025, dtype=float) ** (-power)
        traces[name] = (
            rng.choice(1024, (256, 16), p=p / p.sum()),
            normal(256, 16, 64, 1),
        )
    return bank, group, traces


def compress(bank, group, m):
    if m == "independent":
        return bank
    d = bank["left"] @ bank["right"]
    g = group if m != "global" else np.zeros_like(group)

    def basis(x):
        _, q = np.linalg.eigh((x @ x.transpose(0, 2, 1)).sum(axis=0))
        return q[:, ::-1][:, :8]

    u = []
    v = []
    for i in np.unique(g):
        x = d[g == i]
        u.append(basis(x))
        v.append(basis(x.transpose(0, 2, 1)).T)
    u = np.stack(u)
    v = np.stack(v)
    c = u[g].transpose(0, 2, 1) @ d @ v[g].transpose(0, 2, 1)
    a = dict(
        base=bank["base"],
        left=u,
        right=v,
        core=c.diagonal(axis1=1, axis2=2).copy() if m == "view" else c,
    )
    if m != "global":
        a["group"] = g
    return a


def reload(a, m):
    f = io.BytesIO()
    np.savez(f, method=np.array(m, dtype="S16"), **a)
    payload = f.getvalue()
    start = clock()
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        assert data["method"].item().decode() == m
        b = {k: data[k] for k in data.files if k != "method"}
    elapsed = clock() - start
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    return b, len(payload), hashlib.sha256(payload).hexdigest(), elapsed


def forward(b, m, ids, x):
    j = ids if m == "independent" else 0 if m == "global" else b["group"][ids]
    z = b["right"][j] @ x
    if m == "view":
        z = b["core"][ids, :, None] * z
    elif m != "independent":
        z = b["core"][ids] @ z
    return b["base"] @ x + b["left"][j] @ z


def run(seed):
    bank, g, traces = generate(seed)
    rows = []
    for m in ["independent", "global", "cluster", "view"]:
        start = clock()
        a = compress(bank, g, m)
        build = clock() - start
        b, size, h, load = reload(a, m)
        for name, (ids, x) in traces.items():
            out = []
            elapsed = []
            for i, z in zip(ids, x):
                start = clock()
                y = forward(b, m, i, z)
                elapsed.append(clock() - start)
                out.append(y)
            times = np.array(elapsed[16:])
            index = ids[16:]
            xx = x[16:]
            residual = bank["left"][index] @ (bank["right"][index] @ xx)
            error = np.stack(out[16:]) - (bank["base"] @ xx + residual)
            rows.append(
                dict(
                    seed=seed,
                    method=m,
                    trace=name,
                    bytes=size,
                    rmse=float(np.linalg.norm(error) / np.linalg.norm(residual)),
                    p95_us=np.percentile(times, 95) * 1e6,
                    seconds=times.sum(),
                    examples=times.size * 16,
                    eps=times.size * 16 / times.sum(),
                    unique=np.unique(index).size,
                    mac=4096
                    + {
                        "independent": 256,
                        "global": 1088,
                        "cluster": 1088,
                        "view": 1024,
                    }[m],
                    extra_mul=8 if m == "view" else 0,
                    updates=0,
                    build_s=build,
                    load_s=load,
                    sha256=h,
                )
            )
            np.save(Path("runs") / f"{seed}-{m}-{name}.npy", times)
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = [
        r
        for seed in json.loads(Path("PROTOCOL.json").read_text())[mode][
            "worlds_or_seeds"
        ]
        for r in run(seed)
    ]
    with open("RESULTS_CORE.csv" if mode == "fresh" else "runs/dev.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
