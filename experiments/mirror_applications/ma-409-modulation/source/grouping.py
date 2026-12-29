import itertools
from bench import (
    np,
    pack,
    load,
    forward,
    rotate,
    fit,
    time,
    hashlib,
    json,
    Path,
    statistics,
)


def search(k, r):
    y = k.reshape(8, 24, 4, 2)
    costs = []
    angles = []
    for a in y:
        u, v = a.T[0].T, a.T[1].T
        c = (a * y).sum((1, 3))
        s = (u * y[..., 1] - v * y[..., 0]).sum(1)
        z = np.arctan2(s, c)
        angles.append(z)
        costs.append(((rotate(np.broadcast_to(a, y.shape), z) - k) ** 2).sum((1, 2)))
    costs = np.array(costs)
    pair = list(
        min(
            itertools.combinations(range(8), 2),
            key=lambda p: costs[list(p)].min(0).sum(),
        )
    )
    ids = costs[pair].argmin(0).astype("u1")
    z = np.array(angles)[pair][ids, np.arange(8)]
    return pack("search", 8, [r, k[pair], z]) + ids.tobytes()


def predict(x, b):
    _, _, (r, a, z) = load(b[:-8])
    ids = np.frombuffer(b[-8:], "u1")
    return forward(x, "full", 2, [r, rotate(a[ids], z)])


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    r = rand(8, 8) * 0.5
    k = rand(8, 24, 8) / 24**0.5
    rotated = rotate(
        k[np.arange(6) % 2], rng.uniform(-2, 2, (6, 4)).astype("f")
    ) + 0.01 * rand(6, 24, 8)
    if kind != "independent":
        k[2:] = rotated
    k = rng.permutation(k)
    perms = [rng.permutation(8) for _ in k]
    if kind == "channels":
        k = np.stack([a[:, p] for a, p in zip(k, perms)])
    x = rand(512, 12, 8)
    y = forward(x, "full", 2, [r, k])

    def err(z):
        return float(((z - y) ** 2).sum() / (y * y).sum())

    start = time.perf_counter()
    b = search(k, r)
    fit_s = time.perf_counter() - start
    assert len(b) == 2056
    times = []
    for _ in range(39):
        start = time.perf_counter()
        z = predict(x, b)
        times.append(time.perf_counter() - start)
    return dict(
        seed=seed,
        kind=kind,
        fixed=err(forward(x, "mirror", 2, [r, *fit("mirror", k)])),
        search=err(z),
        model=len(b),
        sha=hashlib.sha256(b).hexdigest(),
        fit_s=fit_s,
        eval_s=statistics.median(times[8:]),
    )


if __name__ == "__main__":
    rows = []
    for kind in ["aligned", "channels", "independent"]:
        group = [run(s, kind) for s in range(409101, 409104)]
        rows.extend(group)
        print(
            kind,
            *[
                statistics.mean(r[k] for r in group)
                for k in ["fixed", "search", "eval_s"]
            ],
        )
    Path("GROUPING_A1.json").write_text(json.dumps(rows, indent=2))
