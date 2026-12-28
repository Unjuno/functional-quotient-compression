import csv, sys, io, time, hashlib, json
from pathlib import Path
import numpy as np
from parent import run, PAIRS

H = np.arange(0, 16, 5)
T = np.delete(np.arange(16), H)
MODES = "direct rank2 rank6 ls ls2 relation2 robust mirror2 mirror8".split()


def world(seed):
    rng = np.random.default_rng(seed + 9000)
    for rank, w, y in run(seed):
        spike = np.zeros_like(y)
        for x in spike:
            x[rng.choice(32, 2, replace=False)] = rng.choice([-0.25, 0.25], 2)
        scrambled = np.vstack(
            [np.roll(a, rng.integers(4), 0) for a in y.reshape(4, 4, 32)]
        )
        for reuse, v in [("high", y), ("low", scrambled)]:
            yield rank, reuse, w, v + spike


def render(d):
    if "v" in d:
        return d["v"]
    if "b" in d:
        return d["c"] @ d["b"]
    i, j = d["edit_ids"].T
    a = d["col"][j]
    if "row" in d:
        a += d["row"][i]
    if "idx" in d:
        a[np.arange(16)[:, None], d["idx"]] += d["err"]
    return a


def fit(m, y):
    ids = np.array(PAIRS, "u1")
    d = dict(edit_ids=ids, schema=np.array([1, MODES.index(m)], "u1"))
    if m == "direct":
        return dict(**d, v=y)
    if m.startswith("rank"):
        b = np.linalg.svd(y[T], full_matrices=False)[2][: int(m[-1])]
        return dict(**d, b=b, c=y @ b.T)
    i, j = ids.T
    if m.startswith("ls"):
        a = np.c_[np.eye(4)[i], np.eye(4)[j]]
        v = np.linalg.lstsq(a[T], y[T], rcond=None)[0]
        d.update(row=v[:4], col=v[4:])
    else:
        col = np.zeros((4, 32))
        for _ in range(1 if m == "relation2" else 12):
            if m != "relation2":
                row = np.stack(
                    [np.median((y - col[j])[(i == k) & (i != j)], 0) for k in range(4)]
                )
                d["row"] = row
            col = np.stack(
                [
                    np.median(
                        (y - d.get("row", np.zeros((4, 32)))[i])[(j == k) & (i != j)], 0
                    )
                    for k in range(4)
                ]
            )
        d["col"] = col
    if m[-1].isdigit():
        e = y - render(d)
        idx = np.argsort(-abs(e), axis=1)[:, : int(m[-1])].astype("u1")
        d.update(idx=idx, err=np.take_along_axis(e, idx, 1))
    return d


def pack(d):
    b = io.BytesIO()
    np.savez_compressed(
        b, **{k: v.astype("f4") if v.dtype.kind == "f" else v for k, v in d.items()}
    )
    return b.getvalue()


def load(p):
    with np.load(io.BytesIO(p)) as z:
        return dict(z)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [634] if dev else [63401, 63402, 63403]:
        for r, reuse, w, y in world(seed):
            for m in MODES:
                t = time.perf_counter()
                d = fit(m, y)
                fit_s = time.perf_counter() - t
                p = pack(dict(base=w, **d))
                a = load(p)
                z = render(a)
                np.testing.assert_array_equal(z, render(load(p)))
                t = time.perf_counter()
                for _ in range(100):
                    render(a)
                us = (time.perf_counter() - t) * 1e4
                leak = max(
                    np.linalg.norm(np.delete(np.outer(z[i], np.eye(16)[i]), i, 1))
                    / np.linalg.norm(y[i])
                    for i in H
                )
                rel = np.linalg.norm(y - z, axis=1) / np.linalg.norm(y, axis=1)
                rows.append(
                    dict(
                        seed=seed,
                        rank=r,
                        reuse=reuse,
                        mode=m,
                        bytes=len(p),
                        edit_B=len(pack(d)),
                        fit_s=fit_s,
                        us_bank=us,
                        train=12,
                        test=4,
                        updates=0,
                        mac=dict(rank2=1024, rank6=3072).get(m, 0),
                        adds=512 * int("row" in d) + a.get("idx", np.array([])).size,
                        error=rel[H].mean(),
                        seen=rel[T].mean(),
                        locality=leak,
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
                        [r[k] for k in ("bytes", "us_bank", "error")]
                        for r in rows
                        if r["rank"] == rank and r["mode"] == m and r["reuse"] == reuse
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for rank, reuse in [(0, "high"), (0, "low"), (4, "high")]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
