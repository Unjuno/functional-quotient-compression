import numpy as np, scann, sys, csv, json, tempfile, time, hashlib
from pathlib import Path

clock = time.perf_counter


def factors(x):
    # Fit off-diagonal two-way model with minimum norm gauge.
    i, j = np.where(~np.eye(4, dtype=bool))
    a = np.c_[np.eye(4)[i], np.eye(4)[j]]
    return np.linalg.lstsq(a, x[i, j], rcond=None)[0].astype("f")


def fit(x, m, w):
    if m == "plain":
        return np.zeros((0, 32), "f")
    if m == "oracle":
        return w
    if m == "role":
        return x.sum(1) / 3
    if m == "independent":
        y = x.copy()
        y[range(4), range(4)] = x.sum((0, 1)) / 12
        return y
    if m == "add":
        return factors(x)
    p = factors(np.log(x.clip(0.01)))
    return p if m == "mirror" else np.exp(p)


def transform(q, m, x, i, j):
    if m == "plain":
        return q
    if m == "role":
        return q * x[i]
    if m in ("independent", "oracle"):
        return q * x[i, j]
    a, b = x[i], x[4 + j]
    if m == "add":
        return q * (a + b)
    if m == "product":
        return q * (a * b)
    return q * np.exp(a + b)


def score(ids, truth):
    d = 1 / np.log2(np.arange(2, 12))
    return (np.isin(ids, truth) * d).sum() / d.sum()


def world(seed):
    rng = np.random.default_rng(seed)

    def n(*s):
        return rng.standard_normal(s).astype("f")

    w = np.exp(0.35 * n(4, 1, 32) + 0.35 * n(1, 4, 32) + 0.2 * n(4, 4, 32))
    x = np.zeros_like(w)
    for i, j in zip(*np.where(~np.eye(4, dtype=bool))):
        a = n(64, 32) * n(64, 32)
        x[i, j] = np.linalg.lstsq(a, a @ w[i, j] + 0.1 * n(64), rcond=None)[0]
    docs = n(4, 2048, 32)
    qs = n(4, 64, 32)
    idx = []
    start = clock()
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        np.save(root / "ids.npy", np.arange(8192, dtype="i").reshape(4, -1))
        for i, db in enumerate(docs):
            p = root / str(i)
            p.mkdir()
            s = (
                scann.scann_ops_pybind.builder(db, 10, "dot_product")
                .score_brute_force()
                .build()
            )
            s.serialize(str(p), relative_path=True)
            z = scann.scann_ops_pybind.load_searcher(str(p))
            assert np.array_equal(z.search(qs[i, 0])[0], s.search(qs[i, 0])[0])
            idx.append(z)
        size = 0
        for p in sorted(root.rglob("*")):
            if p.is_file():
                h.update(p.read_bytes())
                size += p.stat().st_size
    build = clock() - start
    truths = [
        np.argsort(-((q * w[i, i]) @ docs[i].T), axis=1)[:, :10]
        for i, q in enumerate(qs)
    ]
    for m in ["plain", "role", "add", "independent", "product", "mirror", "oracle"]:
        p = fit(x, m, w)
        blob = json.dumps([m, p.shape]).encode().ljust(64) + p.tobytes()
        mode, shape = json.loads(blob[:64])
        y = np.frombuffer(blob, "f", offset=64).reshape(shape)
        assert np.array_equal(p, y)
        times = []
        scores = []
        for i in range(4):
            for q, t in zip(qs[i], truths[i]):
                start = clock()
                ids = idx[i].search(transform(q, mode, y, i, i))[0]
                times.append(clock() - start)
                scores.append(score(ids, t))
        yield dict(
            seed=seed,
            mode=m,
            ndcg=float(np.mean(scores)),
            bytes=size + len(blob),
            code=len(blob),
            index=size,
            p99_us=np.percentile(times, 99) * 1e6,
            wall_s=sum(times),
            build_s=build,
            queries=256,
            calibration=768,
            updates=0,
            macs_per_query=2048 * 32,
            index_sha=h.hexdigest(),
            code_sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in ([1043] if stage == "development" else [104301, 104302, 104303])
        for r in world(seed)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for m in dict.fromkeys(r["mode"] for r in rows):
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("ndcg", "bytes", "p99_us", "wall_s")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )
