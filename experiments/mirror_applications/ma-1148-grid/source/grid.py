from room import load, metrics, db, codec, np, csv, Path, sys, json, clock, mean


def dataset(name, seed):
    a = load(name)[0]
    y = np.stack([load(name, i)[1] for i in range(8)], axis=1).reshape(-1, 8192)
    ids = np.indices((len(a), 8)).reshape(2, -1).T
    rng = np.random.default_rng(seed)
    held = np.isin(ids[:, 0], rng.choice(len(a), 3, replace=False)) & np.isin(
        ids[:, 1], rng.choice(8, 3, replace=False)
    )
    return a, ids[~held], y[~held], ids[held], y[held]


def matrix(m, a, ids):
    i, j = ids.T
    if m == "room":
        return np.ones((len(i), 1))
    if m == "ridge":
        x = i / (len(a) - 1) * 2 - 1
        z = j / 3.5 - 1
        return np.stack([x * 0 + 1, x, z, x * z, x * x, z * z], 1)
    return np.column_stack([np.ones(len(i)), np.eye(len(a))[i, 1:], np.eye(8)[j, 1:]])


def features(x):
    s = db(x)[:, :4096].reshape(-1, 64, 64).mean(2)
    e = 10 * np.log10(np.maximum((x.reshape(-1, 64, 128) ** 2).mean(2), 1e-12))
    return np.column_stack([s, e])


def fit(m, data):
    state = []
    for a, ids, x, *_ in data:
        if m == "nearest":
            state.extend([a, ids.astype("u1"), x])
            continue
        X = matrix(m, a, ids)
        y = features(x)
        if m == "spectral":
            y = y[:, :64]
        weights = (
            np.linalg.solve(X.T @ X + 0.01 * np.eye(6), X.T @ y)
            if m == "ridge"
            else np.linalg.lstsq(X, y, rcond=None)[0]
        )
        state.extend([a, np.angle(np.fft.rfft(x[0])), weights])
    if m == "rank4":
        v = np.linalg.svd(np.vstack(state[2::3]), full_matrices=False)[2][:4]
        state[2::3] = [w @ v.T for w in state[2::3]]
        state.append(v)
    return state


def predict(m, s, r, q):
    a, p, w = s[3 * r : 3 * r + 3]
    if m == "nearest":
        dist = abs(q[:, None, 0].astype(float) - p[:, 0]) + 100 * (
            q[:, None, 1] != p[:, 1]
        )
        return w[dist.argmin(1)]
    z = matrix(m, a, q) @ w
    if m == "rank4":
        z = z @ s[-1]
    mag = np.pad(np.repeat(z[:, :64], 64, 1), ((0, 0), (0, 1)), mode="edge")
    x = np.fft.irfft(10 ** (mag / 20) * np.exp(1j * p))
    if m == "spectral":
        return x
    b = x.reshape(-1, 64, 128)
    return (
        b
        * 10 ** (z[:, 64:, None] / 20)
        / np.maximum(np.sqrt((b * b).mean(2, keepdims=True)), 1e-12)
    ).reshape(x.shape)


def pack(m, s):
    import hashlib

    h = json.dumps(
        [m, 8, 16000, [(a.dtype.str, a.shape) for a in s]], separators=(",", ":")
    ).encode()
    assert len(h) <= 256
    b = h.ljust(256) + b"".join(a.tobytes() for a in s)
    op, _, _, spec = json.loads(b[:256])
    out = []
    i = 256
    for d, shape in spec:
        a = np.frombuffer(b, d, np.prod(shape), i).reshape(shape)
        i += a.nbytes
        out.append(a)
    assert i == len(b) and all(np.array_equal(a, c) for a, c in zip(s, out))
    return op, out, len(b), hashlib.sha256(b).hexdigest()


def run(seed, names):
    data = [dataset(n, seed + i) for i, n in enumerate(names)]
    for m in ["room", "ridge", "spectral", "view", "rank4", "nearest"]:
        start = clock()
        state = [v.astype("<f4") if v.dtype.kind == "f" else v for v in fit(m, data)]
        build = clock() - start
        op, s, size, h = pack(m, state)
        for i, (a, ids, x, q, y) in enumerate(data):
            start = clock()
            for _ in range(15):
                pred = predict(op, s, i, q)
            wall = (clock() - start) / 15 / len(q)
            yield dict(
                seed=seed,
                room=names[i],
                method=m,
                **metrics(pred, y),
                bytes=size,
                room_bytes=sum(v.nbytes for v in s[i * 3 : i * 3 + 3]),
                build_s=build,
                render_s=wall,
                ifft=int(m != "nearest"),
                updates=0,
                train=len(x),
                test=len(q),
                sha256=h,
            )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = [
        r
        for seed in json.loads(Path("PROTOCOL.json").read_text())[mode][
            "worlds_or_seeds"
        ]
        for r in run(seed, ["e2b", "jr2"] if mode == "fresh" else ["e2a", "ofc"])
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        print(
            m,
            *[
                round(mean(r[k] for r in rows if r["method"] == m), 6)
                for k in ["lsd", "rt60", "decay", "phase", "bytes", "render_s"]
            ],
        )
