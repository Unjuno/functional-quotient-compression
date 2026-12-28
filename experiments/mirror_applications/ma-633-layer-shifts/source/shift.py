import numpy as np
import csv, json, time, sys, hashlib, io
from pathlib import Path
from parent import PAIRS, run

H = np.arange(0, 16, 5)
T = np.delete(np.arange(16), H)
MODES = "direct joint6 joint12 separate shifted mean sparse mirror".split()


def world(seed):
    r = np.random.default_rng(seed + 100000)
    for rank, w, y in run(seed):
        base = np.concatenate([w[None], r.normal(0, 0.1, (3, 32, 32))]).astype("f4")
        s = np.r_[0, r.integers(32, size=3)]
        a = np.stack([np.roll(y, i, 1) for i in s])
        z = r.normal(size=a.shape)
        z *= np.linalg.norm(a, axis=2, keepdims=True) / np.linalg.norm(
            z, axis=2, keepdims=True
        )
        for drift in [0, 0.15]:
            yield rank, drift, base, a + drift * z


def roll(a, s):
    return np.stack([np.roll(x, int(i), 1) for x, i in zip(a, s)])


def register(y):
    s = np.array(
        [
            np.argmin(
                [np.linalg.norm(np.roll(x[T], -i, 1) - y[0, T]) for i in range(32)]
            )
            for x in y
        ]
    )
    return s, roll(y, -s)


def basis(a, k):
    return np.linalg.svd(a, full_matrices=False)[2][..., :k, :]


def fit(m, y):
    if m == "direct":
        return dict(v=y)
    if m == "mean":
        return dict(v=y.mean(0))
    if m.startswith("joint"):
        b = basis(y[:, T].reshape(-1, 32), int(m[5:]))
        return dict(b=b, c=y @ b.T)
    if m == "separate":
        b = basis(y[:, T], 6)
        return dict(b=b, c=y @ b.transpose(0, 2, 1))
    s, a = register(y)
    v = a.mean(0)
    d = dict(s=s.astype("u1"))
    if m == "mirror":
        b = basis(v[T], 6)
        return dict(**d, b=b, c=v @ b.T)
    if m == "sparse":
        e = a - v
        i = np.argsort(-abs(e), axis=2)[:, :, :2].astype("u1")
        d.update(i=i, e=np.take_along_axis(e, i, 2))
    return dict(**d, v=v)


def encode(m, w, d):
    data = dict(
        schema=np.array([1, MODES.index(m)], "u1"),
        edit_ids=np.array(PAIRS, "u1"),
        **{k: v.astype("f4") if v.dtype.kind == "f" else v for k, v in d.items()},
    )

    def pack(**a):
        f = io.BytesIO()
        np.savez_compressed(f, **a)
        return f.getvalue()

    return pack(base=w, **data), len(pack(**data))


def load(p):
    with np.load(io.BytesIO(p)) as z:
        return dict(z)


def render(d):
    a = d["v"] if "v" in d else d["c"] @ d["b"]
    if a.ndim == 2:
        a = np.tile(a, (4, 1, 1))
    if "i" in d:
        np.put_along_axis(a, d["i"], np.take_along_axis(a, d["i"], 2) + d["e"], 2)
    return roll(a, d["s"]) if "s" in d else a


def metrics(a, y):
    norm = np.linalg.norm(y[:, H], axis=-1)
    err = np.linalg.norm(a[:, H] - y[:, H], axis=-1) / norm
    leak = max(
        np.linalg.norm(np.delete(np.outer(x, np.eye(16)[i]), i, 1)) / np.linalg.norm(v)
        for i in H
        for x, v in zip(a[:, i], y[:, i])
    )
    return err.mean(), leak


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [633] if dev else [63301, 63302, 63303]:
        for rank, drift, w, y in world(seed):
            for m in MODES:
                start = time.perf_counter()
                d = fit(m, y)
                fit_s = time.perf_counter() - start
                p, n = encode(m, w, d)
                a = load(p)
                z = render(a)
                np.testing.assert_array_equal(z, render(load(p)))
                start = time.perf_counter()
                for _ in range(50):
                    render(a)
                us = (time.perf_counter() - start) * 1e6 / 50
                err, leak = metrics(z, y)
                rows.append(
                    dict(
                        seed=seed,
                        rank=rank,
                        drift=drift,
                        mode=m,
                        bytes=len(p),
                        edit_bytes=n,
                        fit_s=fit_s,
                        us_bank=us,
                        train=12,
                        held=4,
                        updates=0,
                        mac_bank=dict(
                            joint6=12288, joint12=24576, separate=12288, mirror=3072
                        ).get(m, 0),
                        rolls=4 if "s" in d else 0,
                        error=err,
                        leak=leak,
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            *[
                np.mean(
                    [
                        [r[k] for k in ("bytes", "edit_bytes", "us_bank", "error")]
                        for r in rows
                        if r["rank"] == 4 and r["mode"] == m and r["drift"] == d
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for d in [0, 0.15]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
